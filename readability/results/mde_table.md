# A2 — Minimum detectable effects implied by on-file 95% CIs

> **[derived]** from `readability/source_numbers.json` (on-file aggregate numbers only; no new data, model fits, or bootstrap runs).
>
> `SE_implied = (CI_high − CI_low) / (2 × 1.959964)`; `MDE_80 = (1.959964 + 0.841621) × SE_implied ≈ 1.43 × half-width`.
>
> `abs(Δ)/MDE_80` answers: how large is the observed paired difference relative to the smallest effect this test sample could detect with 80% power at two-sided α = 0.05? It is not a p-value and does not adjust for multiplicity.

## Primary endpoints

| Endpoint | Arm | Metric | Observed Δ [95% CI] | SE (implied) | MDE_80 | abs(Δ)/MDE_80 | CI excludes 0? |
|---|---|---|---|---:|---:|---:|---|
| Pulmonary edema | NIH DenseNet121 | ΔAP | +0.328 [+0.255, +0.408] | 0.0390 | 0.1093 | 3.00× | yes |
| Pulmonary edema | NIH DenseNet121 | ΔAUROC | +0.278 [+0.209, +0.343] | 0.0342 | 0.0958 | 2.90× | yes |
| Pulmonary edema | ImageNet DenseNet121 | ΔAP | +0.358 [+0.282, +0.435] | 0.0390 | 0.1093 | 3.27× | yes |
| Pulmonary edema | ImageNet DenseNet121 | ΔAUROC | +0.297 [+0.234, +0.362] | 0.0327 | 0.0915 | 3.25× | yes |
| Pulmonary edema | DeiT-Tiny | ΔAP | +0.334 [+0.257, +0.413] | 0.0398 | 0.1115 | 3.00× | yes |
| Pulmonary edema | DeiT-Tiny | ΔAUROC | +0.276 [+0.212, +0.337] | 0.0319 | 0.0893 | 3.09× | yes |
| Pulmonary edema | Vim-Tiny | ΔAP | +0.266 [+0.181, +0.351] | 0.0434 | 0.1215 | 2.19× | yes |
| Pulmonary edema | Vim-Tiny | ΔAUROC | +0.225 [+0.149, +0.297] | 0.0378 | 0.1058 | 2.13× | yes |
| Pleural effusion | NIH DenseNet121 | ΔAP | +0.215 [+0.161, +0.266] | 0.0268 | 0.0750 | 2.86× | yes |
| Pleural effusion | NIH DenseNet121 | ΔAUROC | +0.270 [+0.201, +0.334] | 0.0339 | 0.0951 | 2.84× | yes |
| Pleural effusion | ImageNet DenseNet121 | ΔAP | +0.247 [+0.193, +0.304] | 0.0283 | 0.0793 | 3.11× | yes |
| Pleural effusion | ImageNet DenseNet121 | ΔAUROC | +0.308 [+0.242, +0.367] | 0.0319 | 0.0893 | 3.45× | yes |
| Pleural effusion | DeiT-Tiny | ΔAP | +0.212 [+0.159, +0.264] | 0.0268 | 0.0750 | 2.83× | yes |
| Pleural effusion | DeiT-Tiny | ΔAUROC | +0.248 [+0.182, +0.313] | 0.0334 | 0.0936 | 2.65× | yes |
| Pleural effusion | Vim-Tiny | ΔAP | +0.212 [+0.162, +0.263] | 0.0258 | 0.0722 | 2.94× | yes |
| Pleural effusion | Vim-Tiny | ΔAUROC | +0.246 [+0.178, +0.310] | 0.0337 | 0.0943 | 2.61× | yes |
| LVEF ≤ 40%† | NIH DenseNet121 | ΔAP | +0.11087 [+0.06603, +0.18826] | 0.0312 | 0.0874 | 1.27× | yes, on-file, CI validity under review† |
| LVEF ≤ 40%† | NIH DenseNet121 | ΔAUROC | +0.16478 [+0.10419, +0.22563] | 0.0310 | 0.0868 | 1.90× | yes, on-file, CI validity under review† |
| LVEF ≤ 40%† | ImageNet DenseNet121 | ΔAP | +0.12537 [+0.05973, +0.22716] | 0.0427 | 0.1197 | 1.05× | yes, on-file, CI validity under review† |
| LVEF ≤ 40%† | ImageNet DenseNet121 | ΔAUROC | +0.12788 [+0.05731, +0.19795] | 0.0359 | 0.1005 | 1.27× | yes, on-file, CI validity under review† |
| LVEF ≤ 40%† | DeiT-Tiny | ΔAP | +0.08727 [+0.02673, +0.18958] | 0.0415 | 0.1164 | 0.75× | yes, on-file, CI validity under review† |
| LVEF ≤ 40%† | DeiT-Tiny | ΔAUROC | +0.08057 [+0.00439, +0.15893] | 0.0394 | 0.1105 | 0.73× | yes, on-file, CI validity under review† |
| LVEF ≤ 40%† | Vim-Tiny | ΔAP | +0.09281 [+0.02836, +0.18341] | 0.0396 | 0.1108 | 0.84× | yes, on-file, CI validity under review† |
| LVEF ≤ 40%† | Vim-Tiny | ΔAUROC | +0.08116 [+0.00453, +0.15838] | 0.0392 | 0.1100 | 0.74× | yes, on-file, CI validity under review† |
| 48-h ward deterioration | Two NIH finding scores | ΔAP | −0.005 [−0.075, +0.056] | 0.0334 | 0.0936 | 0.05× | no |
| 48-h ward deterioration | Two NIH finding scores | ΔAUROC | −0.001 [−0.074, +0.074] | 0.0378 | 0.1058 | 0.01× | no |
| HF 30-day readmission | NIH global embedding (added) | ΔAP | −0.110 [−0.310, +0.003] | 0.0798 | 0.2237 | 0.49× | no |
| HF 30-day readmission | NIH global embedding (added) | ΔAUROC | −0.136 [−0.272, +0.00002] | 0.0694 | 0.1944 | 0.70× | no |
| HF 30-day readmission | Two finding scores | ΔAP | +0.002 [−0.006, +0.011] | 0.0043 | 0.0121 | 0.16× | no |
| HF 30-day readmission | Two finding scores | ΔAUROC | +0.005 [−0.003, +0.014] | 0.0043 | 0.0121 | 0.41× | no |

## Sensitivity endpoints

These are not part of the five-endpoint readability ladder in A1. The pneumothorax row is a balanced case-control pilot and its AP is not comparable with natural-prevalence findings.

| Endpoint | Arm | Metric | Observed Δ [95% CI] | SE (implied) | MDE_80 | abs(Δ)/MDE_80 | CI excludes 0? |
|---|---|---|---|---:|---:|---:|---|
| LVEF ≤ 50% (sensitivity)† | NIH DenseNet121 | ΔAP | +0.04059 [−0.00688, +0.11828] | 0.0319 | 0.0895 | 0.45× | yes, on-file, CI validity under review† |
| LVEF ≤ 50% (sensitivity)† | NIH DenseNet121 | ΔAUROC | +0.03899 [−0.02503, +0.10273] | 0.0326 | 0.0913 | 0.43× | yes, on-file, CI validity under review† |
| LVEF ≤ 50% (sensitivity)† | ImageNet DenseNet121 | ΔAP | +0.08731 [+0.02547, +0.16754] | 0.0362 | 0.1015 | 0.86× | yes, on-file, CI validity under review† |
| LVEF ≤ 50% (sensitivity)† | ImageNet DenseNet121 | ΔAUROC | +0.08246 [+0.01624, +0.14776] | 0.0336 | 0.0940 | 0.88× | yes, on-file, CI validity under review† |
| LVEF ≤ 50% (sensitivity)† | DeiT-Tiny | ΔAP | +0.03198 [−0.01804, +0.11083] | 0.0329 | 0.0921 | 0.35× | yes, on-file, CI validity under review† |
| LVEF ≤ 50% (sensitivity)† | DeiT-Tiny | ΔAUROC | +0.01910 [−0.05199, +0.08960] | 0.0361 | 0.1012 | 0.19× | yes, on-file, CI validity under review† |
| LVEF ≤ 50% (sensitivity)† | Vim-Tiny | ΔAP | +0.06846 [+0.00992, +0.14964] | 0.0356 | 0.0999 | 0.69× | yes, on-file, CI validity under review† |
| LVEF ≤ 50% (sensitivity)† | Vim-Tiny | ΔAUROC | +0.05827 [−0.00880, +0.13023] | 0.0355 | 0.0994 | 0.59× | yes, on-file, CI validity under review† |
| Pneumothorax (balanced pilot) | NIH DenseNet121 | ΔAP | +0.056 [−0.080, +0.237] | 0.0809 | 0.2266 | 0.25× | no |
| Pneumothorax (balanced pilot) | NIH DenseNet121 | ΔAUROC | +0.045 [−0.161, +0.242] | 0.1028 | 0.2880 | 0.16× | no |

## 48-h ward test: what would it take to detect a smaller effect?

The primary 48-h ward comparison has 198 test admissions and 26 events. Its observed ΔAP is −0.005 with an implied MDE_80 of 0.094. Scaling events by `(MDE / target)^2` and keeping the event fraction at 26/198 gives:

| Metric | Target Δ | Event multiplier | Events required | Admissions required (approx.) |
|---|---:|---:|---:|---:|
| ΔAP | 0.05 | 3.51× | 92 | 695 |
| ΔAP | 0.03 | 9.74× | 254 | 1,929 |
| ΔAUROC | 0.05 | 4.48× | 117 | 887 |
| ΔAUROC | 0.03 | 12.43× | 324 | 2,462 |

**Reading the table.** All 16 paired intervals of the two finding endpoints (edema and effusion) exclude zero. LVEF ≤ 40% is **provisional** (**on-file, CI validity under review**) and is excluded from confirmed CI counts. For edema and effusion, abs(Δ)/MDE_80 ranges 2.13–3.45×, so the observed effects are roughly 2–3.5× the smallest effect these test sets could detect. For LVEF ≤ 40%, on-file abs(Δ)/MDE_80 ranges 0.73–1.90× and the on-file intervals exclude zero, but several point estimates sit close to the detection threshold and the intervals must be recomputed with fold-internal scaling and multiplicity-weighted cluster bootstrap before they are cited as evidence. In the 48-h ward comparison, abs(Δ)/MDE_80 is only 0.05× for AP and 0.01× for AUROC: the intervals are consistent with a true AP gain as large as +0.056 and a loss as large as −0.075, and the test is underpowered for the small effects a two-score addition might plausibly produce. In HF 30-day readmission, the two-score MDE_80 is 0.012, whereas the global-embedding MDE_80 is 0.194–0.224: the score comparison is precise enough to exclude anything but tiny effects, while the global-embedding comparison is not.

**Assumptions and limits.** The inversion treats each percentile bootstrap interval as a symmetric normal interval; skew, small event counts, and patient clustering can make MDE_80 approximate. The extrapolation additionally assumes that event fraction, model calibration, and cluster structure stay fixed as the cohort grows. It is a sample-size heuristic, not a prospective power analysis.

---

Generated by `readability/derive_metrics.py` from `readability/source_numbers.json`.
