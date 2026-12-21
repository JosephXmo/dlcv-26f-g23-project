# LVEF secondary analysis (frozen CXR encoders vs echocardiographic LVEF)

This folder contains the code and aggregate results for the secondary analysis reported in `../LVEF-FINDINGS.md` and in the manuscript Results subsection "Frozen Encoders Identified a Reduced Left Ventricular Ejection Fraction".

## What it tests

Whether frozen radiograph embeddings (NIH/ImageNet DenseNet121, DeiT-Tiny, Vim-Tiny) identify a same-admission echocardiographic left ventricular ejection fraction (LVEF) of 40% or less beyond AP/PA projection alone, using Symile-MIMIC 1.0.0 splits and MIMIC-IV-Echo 1.0.1 structured measurements. Second endpoint: LVEF 50% or less.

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
6. `python3 eval_lvef.py lvef_in 40` and `python3 eval_lvef.py lvef_in 50` — 5-fold patient-grouped CV tuning of C within training (mean AP), validation check, single test evaluation, 2,000 patient bootstrap paired differences vs projection-only; writes `lvef-lvef_in-le40.aggregate.json` / `...le50.aggregate.json` in the run directory.

Note: the scripts preserve the paths and constants of the local run; adjust the private output directory constants (`OUT`, `LVEF_OUT`, `ECHO_CACHE`) before re-running elsewhere.

## Shared outputs

- `results/lvef_in_le40.aggregate.json` — primary endpoint (test 190 admissions, 47 positives; all four encoders exceed projection-only with 95% CIs excluding zero).
- `results/lvef_in_le50.aggregate.json` — sensitivity endpoint (test 69 positives; smaller/attenuated effects).

## Boundaries

Single-centre, retrospective, exploratory; echocardiography is ordered clinically (190 of the 464 test admissions), and the measurement is concurrent with the radiograph (median -1.5 h). The comparator is projection only; a laboratories+ECG-only baseline could not be evaluated reliably because only 66 test admissions had laboratories, ECG, and a same-admission LVEF label. The test images were used previously for other endpoints, but the LVEF labels were not. See `../LVEF-FINDINGS.md` for the full report.
