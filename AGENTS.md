# AGENTS.md — notes for AI agents working in this repository

Group 23 course project (COMP 4223, Deep Learning for Computer Vision).
**Read `COLLAB.md` first**: it is the current discussion document (maintained by
Xiang Li, [@wdsxx-0610](https://github.com/wdsxx-0610)) proposing to shift the
downstream task from 48-hour ward prognosis to **frozen-encoder chest-radiograph
finding analysis** (pulmonary edema, pleural effusion, and 6–8 CheXpert findings).

## Non-negotiable rules

1. **Never commit patient-level data** — no per-row tables, IDs, embeddings,
   predictions, real radiographs or weights. `runs/`, `outputs/` and `data/`
   are git-ignored; only code, docs, synthetic fixtures and aggregate JSON may
   be committed. Check `git status` before every commit.
2. **Numbers on file are not numbers you verified.** Values in `REPORT.md`,
   `manuscript.tex` and `lvef/results/*.json` are historical results. Never
   invent, round-trip or "fix" a number; every new number needs a command,
   seed (42), C grid and row/class counts, and must be labelled as a fresh rerun
   or as an on-file result.
3. **Keep the frozen-encoder protocol of `course/reproduce.py`**: average
   precision (not trapezoidal PR AUC), explicit 0/1 report labels only
   (`-1` uncertain and blank are never negatives), `view_only` as the control,
   L2 logistic regression, C chosen from `{1e-4, 1e-3, 1e-2, 1e-1, 1}` by
   5-fold patient-grouped CV inside the training split (`StratifiedGroupKFold`,
   shuffle, seed 42), single test evaluation, 2,000 paired patient-cluster
   bootstrap draws.
4. **Branches**: base your work on `docs/cxr-ward-risk-report`; open PRs
   against that branch (not `main`). Do not force-push or rewrite others'
   commits.
5. **Update `COLLAB.md`**: change task status in the status board (§8) and
   append one row to the collaboration log (§9). Append-only — never delete
   someone else's row or rewrite §1–§4 without an issue first.

## Where things are

| Path | What |
|---|---|
| `COLLAB.md` | Proposal, task cards T0–T7, open questions Q1–Q6, status board, log |
| `course/reproduce.py` | From-cache evaluation for `benchmark` and `ward`; `--smoke` uses synthetic data (do not modify protocol) |
| `course/reproduce_extensions.py` | Additional pure-CPU from-cache secondary analyses on `findings.npz` (zero new labels / zero GPU): `label_audit`, `encoder_pairwise`, `view_strata`, `uncertainty_sensitivity`, `learning_curve`, plus synthetic `smoke`. Aggregate-only JSON (`--out-json` writes chmod 0600); results are exploratory on previously inspected splits |
| `course/extended-methods.tex`, `extended-results.tex` | Protocol details and metric caveats |
| `REPORT.md`, `manuscript.tex` | Reported numbers and wording |
| `lvef/` | Four frozen encoders extraction (author-local path constants) + LVEF v2 evaluation `eval_lvef.py` (pass `--out-dir` explicitly; never hard-code private paths in new code). Current LVEF JSONs are provisional (`on-file, CI validity under review`) until rerun |
| `readability/` | A1–A4 zero-new-data analyses: readability ladder figure, MDE, headroom, canonical numbers and numeric audit (`README.md`); run `derive_metrics.py` and `audit_a4.py` after any number change. `plot_report_figures.py` draws deterministic aggregate-only figures (canonical report figure from `source_numbers.json`; optional `encoder_pairwise` / `view_strata` figures from real aggregate JSON, refusing synthetic smoke unless `--allow-synthetic` is used for tests) |
| `cxr_warning/` | Prototype cohort/feature/training pipeline |
| `tests/`, `course/test_reproduce.py` | Synthetic unit tests |

## Quick checks

```sh
uv sync --locked --extra repro
uv run --locked --extra repro python -B course/reproduce.py smoke
uv run --locked --extra repro python -B -m unittest discover -s course -p 'test_*.py'
uv run --locked --extra repro python -B -m unittest discover -s tests
python3 -B -m unittest discover -s lvef -p 'test_*.py'
python3 -B -m unittest discover -s readability -p 'test_*.py'
python3 -B readability/derive_metrics.py && python3 -B readability/audit_a4.py
python3 -B course/reproduce_extensions.py smoke --draws 64
python3 -B readability/plot_report_figures.py   # regenerates tracked report figure PDF/PNG/CSV
# Packaging: run `python3 course/extra_data.py` once locally (writes gitignored outputs/course-extra-data/summary.json),
# copy course/team.example.tex to gitignored course/team.tex and fill confirmed names, then `python3 course/package.py --final`.
# --final rejects unconfirmed team.tex placeholders and requires Individual Contributions on page 5 and References on page 6.
# Slides (`course/slides.tex`, 7 pages in three open-to-claim Parts 1/2/3: slides 1-2, 3-4, 5-7; separate PDF) compile separately with latexmk and match course/PRESENTATION.md timings.
# Without torch/wfdb locally, course + readability + lvef suites run directly with system python3 + scikit-learn.
```

Real-data caches (`findings.npz`, `ward.npz`, Symile-MIMIC `data_npy`, encoder
weights) stay in private local directories and are passed as explicit CLI
arguments; never hard-code private paths in committed files.
