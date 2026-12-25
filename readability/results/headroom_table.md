# A3 — Prevalence and ceiling corrections

> **[derived]** from `readability/source_numbers.json` (on-file aggregate numbers only).
>
> `AP lift = AP / prevalence`: a constant score has AP = prevalence, so lift = 1.0 is chance. AP depends on prevalence; AP lift and ΔAP relative to the same test rows are more comparable across endpoints than raw AP.
>
> `Headroom closed = paired Δ / (1 − baseline metric)`: the share of the distance from the baseline to the metric ceiling (1.0) that the arm moves. Negative values mean the arm moved away from the ceiling.

## AP: lift over random and AP headroom closed

| Endpoint | Arm | Prevalence | Baseline AP | Arm AP | AP lift | ΔAP | 1 − baseline AP | Headroom closed |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Pulmonary edema | NIH DenseNet121 | 0.482 | 0.528 | 0.856 | 1.775× | +0.328 | 0.472 | +69.5% |
| Pulmonary edema | ImageNet DenseNet121 | 0.482 | 0.528 | 0.886 | 1.837× | +0.358 | 0.472 | +75.8% |
| Pulmonary edema | DeiT-Tiny | 0.482 | 0.528 | 0.862 | 1.787× | +0.334 | 0.472 | +70.8% |
| Pulmonary edema | Vim-Tiny | 0.482 | 0.528 | 0.794 | 1.646× | +0.266 | 0.472 | +56.4% |
| Pleural effusion | NIH DenseNet121 | 0.648 | 0.669 | 0.883 | 1.362× | +0.215 | 0.331 | +65.0% |
| Pleural effusion | ImageNet DenseNet121 | 0.648 | 0.669 | 0.916 | 1.413× | +0.247 | 0.331 | +74.6% |
| Pleural effusion | DeiT-Tiny | 0.648 | 0.669 | 0.880 | 1.357× | +0.212 | 0.331 | +64.0% |
| Pleural effusion | Vim-Tiny | 0.648 | 0.669 | 0.881 | 1.359× | +0.212 | 0.331 | +64.0% |
| LVEF ≤ 40%† (on-file, CI validity under review) | NIH DenseNet121 | 0.247 | 0.2640 | 0.3749 | 1.515× | +0.11087 | 0.7360 | +15.1% |
| LVEF ≤ 40%† (on-file, CI validity under review) | ImageNet DenseNet121 | 0.247 | 0.2640 | 0.3894 | 1.574× | +0.12537 | 0.7360 | +17.0% |
| LVEF ≤ 40%† (on-file, CI validity under review) | DeiT-Tiny | 0.247 | 0.2640 | 0.3513 | 1.420× | +0.08727 | 0.7360 | +11.9% |
| LVEF ≤ 40%† (on-file, CI validity under review) | Vim-Tiny | 0.247 | 0.2640 | 0.3568 | 1.442× | +0.09281 | 0.7360 | +12.6% |
| 48-h ward deterioration | Two NIH finding scores | 0.131 | 0.244 | 0.239 | 1.820× | −0.005 | 0.756 | −0.7% |
| HF 30-day readmission | NIH global embedding (added) | 0.153 | 0.281 | 0.170 | 1.112× | −0.110 | 0.719 | −15.3% |
| HF 30-day readmission | Two finding scores | 0.153 | 0.281 | 0.283 | 1.850× | +0.002 | 0.719 | +0.3% |

### Sensitivity endpoints

The balanced pneumothorax pilot has prevalence fixed at 0.50 by design; its AP lift is not comparable with natural-prevalence findings.

| Endpoint | Arm | Prevalence | Baseline AP | Arm AP | AP lift | ΔAP | 1 − baseline AP | Headroom closed |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| LVEF ≤ 50% (sensitivity)† (on-file, CI validity under review) | NIH DenseNet121 | 0.363 | 0.3844 | 0.4250 | 1.170× | +0.04059 | 0.6156 | +6.6% |
| LVEF ≤ 50% (sensitivity)† (on-file, CI validity under review) | ImageNet DenseNet121 | 0.363 | 0.3844 | 0.4717 | 1.299× | +0.08731 | 0.6156 | +14.2% |
| LVEF ≤ 50% (sensitivity)† (on-file, CI validity under review) | DeiT-Tiny | 0.363 | 0.3844 | 0.4164 | 1.146× | +0.03198 | 0.6156 | +5.2% |
| LVEF ≤ 50% (sensitivity)† (on-file, CI validity under review) | Vim-Tiny | 0.363 | 0.3844 | 0.4529 | 1.247× | +0.06846 | 0.6156 | +11.1% |
| Pneumothorax (balanced pilot) | NIH DenseNet121 | 0.500 | 0.518 | 0.574 | 1.148× | +0.056 | 0.482 | +11.6% |

## AUROC: distance from chance and AUROC headroom closed

| Endpoint | Arm | Baseline AUROC | Arm AUROC | ΔAUROC | 1 − baseline AUROC | Headroom closed |
|---|---|---:|---:|---:|---:|---:|
| Pulmonary edema | NIH DenseNet121 | 0.583 | 0.861 | +0.278 | 0.417 | +66.7% |
| Pulmonary edema | ImageNet DenseNet121 | 0.583 | 0.880 | +0.297 | 0.417 | +71.2% |
| Pulmonary edema | DeiT-Tiny | 0.583 | 0.859 | +0.276 | 0.417 | +66.2% |
| Pulmonary edema | Vim-Tiny | 0.583 | 0.808 | +0.225 | 0.417 | +54.0% |
| Pleural effusion | NIH DenseNet121 | 0.543 | 0.814 | +0.270 | 0.457 | +59.1% |
| Pleural effusion | ImageNet DenseNet121 | 0.543 | 0.851 | +0.308 | 0.457 | +67.4% |
| Pleural effusion | DeiT-Tiny | 0.543 | 0.791 | +0.248 | 0.457 | +54.3% |
| Pleural effusion | Vim-Tiny | 0.543 | 0.789 | +0.246 | 0.457 | +53.8% |
| LVEF ≤ 40%† (on-file, CI validity under review) | NIH DenseNet121 | 0.5418 | 0.7066 | +0.16478 | 0.4582 | +36.0% |
| LVEF ≤ 40%† (on-file, CI validity under review) | ImageNet DenseNet121 | 0.5418 | 0.6697 | +0.12788 | 0.4582 | +27.9% |
| LVEF ≤ 40%† (on-file, CI validity under review) | DeiT-Tiny | 0.5418 | 0.6224 | +0.08057 | 0.4582 | +17.6% |
| LVEF ≤ 40%† (on-file, CI validity under review) | Vim-Tiny | 0.5418 | 0.6230 | +0.08116 | 0.4582 | +17.7% |
| 48-h ward deterioration | Two NIH finding scores | 0.679 | 0.678 | −0.001 | 0.321 | −0.3% |
| HF 30-day readmission | NIH global embedding (added) | 0.630 | 0.495 | −0.136 | 0.370 | −36.8% |
| HF 30-day readmission | Two finding scores | 0.630 | 0.636 | +0.005 | 0.370 | +1.4% |

### Sensitivity endpoints

| Endpoint | Arm | Baseline AUROC | Arm AUROC | ΔAUROC | 1 − baseline AUROC | Headroom closed |
|---|---|---:|---:|---:|---:|---:|
| LVEF ≤ 50% (sensitivity)† (on-file, CI validity under review) | NIH DenseNet121 | 0.5434 | 0.5823 | +0.03899 | 0.4566 | +8.5% |
| LVEF ≤ 50% (sensitivity)† (on-file, CI validity under review) | ImageNet DenseNet121 | 0.5434 | 0.6258 | +0.08246 | 0.4566 | +18.1% |
| LVEF ≤ 50% (sensitivity)† (on-file, CI validity under review) | DeiT-Tiny | 0.5434 | 0.5625 | +0.01910 | 0.4566 | +4.2% |
| LVEF ≤ 50% (sensitivity)† (on-file, CI validity under review) | Vim-Tiny | 0.5434 | 0.6016 | +0.05827 | 0.4566 | +12.8% |
| Pneumothorax (balanced pilot) | NIH DenseNet121 | 0.529 | 0.574 | +0.045 | 0.471 | +9.6% |

## How to read this without over-claiming

- **AP lift is not a difficulty score across endpoints.** Edema and effusion have high prevalence (0.482 and 0.648), so even a modest AP improvement sits on a high floor. The LVEF endpoint has prevalence 0.247 and on file reaches AP lift 1.42–1.57× (provisional: **on-file, CI validity under review**). The 48-h and HF endpoints have only 26 and 13 events; their prevalence is close to the constant-score AP, and their intervals are wide.
- **Headroom closed puts deltas on a common 0–1 scale, but the baselines differ.** The top three endpoints use AP/PA projection alone as the baseline; the bottom two use a structured clinical baseline (laboratories + projection for 48 h; age, sex, length of stay, prior admissions, admission type/source, discharge destination and projection for HF readmission). A smaller headroom-closed fraction in the ward/HF rows partly reflects a stronger baseline, not only weaker image information.
- **The HF global embedding is descriptive only.** Its AUROC interval is −0.272 to +0.00002 (this interval crosses zero: the lower bound is negative and the upper bound is a small positive value; extra precision in eTable 4 only keeps the upper bound from rounding to 0.000), so it neither confirms a negative effect nor excludes zero.
- **MDE and headroom are [derived] quantities.** They inherit every caveat of the on-file numbers: test sets were reused across endpoints, intervals are not simultaneous, and no multiplicity adjustment was applied. A ratio near 1.0 is not a significance test.

---

Generated by `readability/derive_metrics.py` from `readability/source_numbers.json`.
