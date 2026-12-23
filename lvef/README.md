# LVEF secondary analysis (frozen CXR encoders vs echocardiographic LVEF)

This folder contains the code and aggregate results for the secondary analysis reported in `../LVEF-FINDINGS.md` and in the manuscript Results subsection "Frozen Encoders Identified a Reduced Left Ventricular Ejection Fraction".

## What it tests

Whether frozen radiograph embeddings (NIH/ImageNet DenseNet121, DeiT-Tiny, Vim-Tiny) identify a same-admission echocardiographic left ventricular ejection fraction (LVEF) of 40% or less beyond AP/PA projection alone, using Symile-MIMIC 1.0.0 splits and MIMIC-IV-Echo 1.0.1 structured measurements. Second endpoint: LVEF 50% or less.

> **Review status (2026-12-23): on-file, CI validity under review (provisional).** The two aggregate JSONs currently in `results/` were produced by the 2026-12-21 script, which fitted `StandardScaler` on the full training split before CV and used a presence-only (`w > 0`) bootstrap that dropped cluster multiplicities. They do **not** currently support the claim that all four encoders' 95% CIs exclude zero. Use the v2 `eval_lvef.py` below to recompute them from the cached embeddings.

## Inputs (credentialed; not in this repository)

- `/mnt/i/physionet.org/files/symile-mimic/1.0.0/` (split CSVs, `symile_mimic_data.csv`, `data_npy/`)
- `/mnt/i/physionet.org/files/mimic-iv-echo/1.0.1/structured-measurement.csv.gz`
- Frozen encoder weights are local caches used by the earlier benchmark (NIH DenseNet121 state dict, TorchVision ImageNet DenseNet121, DeiT-Tiny checkpoint, Vim-Tiny checkpoint with its Mamba/Causal-Conv1d dependencies). Paths are in `extract_full.py` / `extract_vim.py`.
- All patient-level intermediates (LVEF cache, labels, embeddings, predictions) stay in a private run directory (mode 700), never in the repository; only the aggregate JSON files under `results/` are shared.

## Order of execution (as run)

1. `python3 build_lvef_cache.py` — stream `structured-measurement.csv.gz`, keep LVEF rows for Symile subjects -> private cache CSV. (Output directory is created under `~/.private/cxr-ward-risk/`; edit the path constants at the top to reuse.)
2. `python3 build_lvef_labels.py` — match each admission to the nearest numeric `Left Ventricle - Ejection Fraction` record within `[admittime, dischtime]`; writes `labels_lvef.npz` and prints coverage counts (train 4,434 / val 335 / test 190; LVEF<=40 positives 1,089 / 70 / 47). Update `ECHO_CACHE`, `OUT` to the run directory.
3. `LVEF_OUT=<run dir> python3 extract_full.py` — CUDA; extracts NIH, ImageNet, DeiT embeddings for train 10,000 / val 750 / test 464 rows from `data_npy`; about 7 min on an RTX 4060 Ti.
4. `LVEF_OUT=<run dir> <py310 python> extract_vim.py` — Vim-Tiny embeddings (needs the Mamba/Causal-Conv1d build compiled for Python 3.10; `sys.path` is set at the top of the script to the local benchmark archive).
5. `python3 qa_lvef.py` — shape/finiteness checks and comparison against the cached ward embeddings (differences are numerical-level).
6. **v2 evaluation (CPU-only, uses cached embeddings; no GPU re-extraction needed):** from the repository root run:
   ```sh
   python3 -B lvef/eval_lvef.py lvef_in 40 --out-dir /path/to/private-lvef-run --bootstrap 2000
   python3 -B lvef/eval_lvef.py lvef_in 50 --out-dir /path/to/private-lvef-run --bootstrap 2000
   ```
   (`--out-dir` is required and points to the private run directory containing `labels_lvef.npz` and `emb_{nih,imagenet,deit,vim}_{train,val,test}.npz`. `--out-json` overrides the destination; by default step 6 writes `lvef_in_le40.aggregate.json` and `lvef_in_le50.aggregate.json` inside `--out-dir`, matching the filenames in `lvef/results/`.)

   What v2 does (seed 42, `C` grid `{1e-4, 1e-3, 1e-2, 1e-1, 1}`): 5-fold `StratifiedGroupKFold` on training `subject_id` selects `C` by mean AP; `StandardScaler` is fit **inside each fold's fitting rows only** (embeddings only; the 0/1 AP indicator stays unscaled, matching the original LVEF feature layout). Final models are fit on the full training split (scaler fit on training only), `view_only` uses fixed `C=1.0` as historically, and `val`/`test` are scored once. The paired comparison vs `view` uses **2,000 patient-cluster bootstrap draws with replacement**: each drawn cluster contributes rows weighted by its multiplicity via `sample_weight` (equivalent to explicit row replication; verified draw-by-draw in unit tests), skipping draws without both classes. Synthetic tests (no private data): `python3 -B -m unittest discover -s lvef -p 'test_*.py'`.

Note: the scripts preserve the paths and constants of the local run; adjust the private output directory constants (`OUT`, `LVEF_OUT`, `ECHO_CACHE`) before re-running elsewhere.

## Shared outputs (currently provisional: on-file, CI validity under review)

- `results/lvef_in_le40.aggregate.json` — primary endpoint (test 190 admissions / 189 patients, 47 positives; **provisional — on-file, CI validity under review**; copied from the legacy script, pending v2 rerun).
- `results/lvef_in_le50.aggregate.json` — sensitivity endpoint (test 190 admissions / 69 positives, prevalence 0.3632; **provisional — on-file, CI validity under review**, also affected by the same legacy bootstrap/scaler implementation).

### LVEF provenance (labels, splits, features and protocol)

- **Labels**: MIMIC-IV-Echo 1.0.1 `structured-measurement.csv.gz`, `measurement_description == "Left Ventricle - Ejection Fraction"`, numeric `result` in `(0, 100]` with valid `measurement_datetime` (`build_lvef_labels.py`). Matched per admission within `[admittime, dischtime]` for the same `subject_id`, choosing the record nearest in time to the CXR `cxr_StudyDateTime` (ties broken by smaller LVEF value). Label source is the structured echo table, not an image-derived or text-derived label; concurrent (`in_admission`) endpoint, median offset −1.5 h (5th–95th percentile −45 to +152 h).
- **Splits and rows** (`lvef_in` non-missing after matching; original Symile patient-disjoint splits):
  - Train: 4,434 admissions (4,051 patients); LVEF ≤ 40% positives 1,089 (24.6%), LVEF ≤ 50% positives 1,624 (36.63%).
  - Validation: 335 admissions (333 patients); LVEF ≤ 40% positives 70 (20.9%), LVEF ≤ 50% positives 110 (32.84%).
  - Test: 190 admissions (189 patients) out of the 464 matched retrieval-positive test admissions (clinical echo ordering, not random); LVEF ≤ 40% positives 47 (24.7%, file `prevalence` rounded to 4 decimals = 0.2474), LVEF ≤ 50% positives 69 (36.32%).
  - Binary label: `y = 1` if `LVEF <= threshold` (`<= 40` or `<= 50`), else `0`. Missing/unmatched admissions are excluded (never imputed as normal LVEF).
- **Images and features**: Symile-MIMIC `data_npy` `320×320` tensors cropped to `[48:272, 48:272]` (224×224). Before LVEF filtering, embeddings were extracted for all split rows (`train` 10,000, `val` 750, `test` 464 retrieval-positive `label==1 & label_hadm_id==hadm_id` rows; `full` in `extract_full.py` refers to all split rows, not full-image resizing). Four frozen encoders and weights: NIH DenseNet121 (`nih-state.pt`, TorchXRayVision NIH-only weights, single channel mapped to `[-1024,1024]`, 1024-d global mean pool before extra ReLU), ImageNet DenseNet121 (TorchVision `IMAGENET1K_V1`, normalized 3-channel input, 1024-d), DeiT-Tiny (`deit-tiny.verified.bin` via HF `ViTConfig(192,768,3)`, input `(x*STD+MEAN)*2-1` to `[-1,1]`, CLS token 192-d), Vim-Tiny (`load_vim()`, Vim commit `dd0358a`, 192-d). Embeddings are aligned to `labels_lvef.npz` rows by `hadm_id` at load time.
- **Protocol difference vs `course/reproduce.py`**: both use L2 logistic regression (`lbfgs`, `max_iter=2000`, seed 42) and 5-fold patient-grouped CV by mean AP. Two intentional historical differences remain in v2: (1) in `eval_lvef.py` the AP/PA indicator is unscaled (`view == "AP"` 0/1) and only embeddings are standardized, whereas `reproduce.py` scales `[view, emb]` together; (2) `view_only` uses fixed `C=1.0` here, whereas `reproduce.py` also tunes `view_only` C. Only the fold-internal scaler fitting and cluster-multiplicity bootstrap were changed between v1 and v2.

### After the v2 rerun (how to update the repository)

1. Run the two commands above with `--bootstrap 2000` (and check console `bootstrap_valid` out of 2000 draws). Copy the two resulting `lvef_in_le40.aggregate.json` and `lvef_in_le50.aggregate.json` into `lvef/results/` (aggregate JSON only; mode is set to 0600 by the script — check they contain only aggregate metrics/counts).
2. Update `readability/source_numbers.json` LVEF endpoint values (`baseline`, `arms` levels/deltas/CIs, `prevalence`, `selected C` if quoted elsewhere) from the new JSONs.
3. Apply the pre-registered **decision rule** (no goalpost moving):
   - **All four encoders' ΔAP and ΔAUROC 95% CIs still exclude zero** → keep LVEF as the third rung; remove `review_status` and `review_note` from both LVEF entries in `source_numbers.json` (`make_figure_a1.py` then restores solid markers/solid CIs automatically).
   - **DeiT / Vim (or any encoder) CI crosses zero** (or bootstrap valid draws are anomalously low) → demote LVEF to exploratory/underpowered: change `lvef_le40`'s `tier` in `source_numbers.json` to `"sensitivity"` (and clear or update `review_status` to a non-`on_file_ci_validity_under_review` label once numbers are final) so it leaves the primary A1 ladder into the sensitivity table / appendix; **contract the main story to two layers (current findings vs future events)**. Update `test_readability.py` primary-count assertions accordingly.
4. Re-run in order and commit only aggregate/code/doc changes:
   ```sh
   python3 -B readability/derive_metrics.py
   python3 -B readability/audit_a4.py   # includes provisional-flag vs JSON-version sync check; must PASS
   python3 -B readability/make_figure_a1.py
   python3 -B -m unittest discover -s readability -p 'test_*.py'
   python3 -B -m unittest discover -s lvef -p 'test_*.py'
   ```
5. Update `manuscript.tex` (abstract, Methods/Results `tab:lvef`, discussion, conclusions), `LVEF-FINDINGS.md` and `REPORT.md` Appendix C so every sentence matches the v2 numbers and the chosen tier (remove the old "every 95% CI excluded zero" claim unless the decision rule confirms it).

## Boundaries

Single-centre, retrospective, exploratory; echocardiography is ordered clinically (190 of the 464 test admissions), and the measurement is concurrent with the radiograph (median -1.5 h). The comparator is projection only; a laboratories+ECG-only baseline could not be evaluated reliably because only 66 test admissions had laboratories, ECG, and a same-admission LVEF label. The test images were used previously for other endpoints, but the LVEF labels were not. See `../LVEF-FINDINGS.md` for the full report.
