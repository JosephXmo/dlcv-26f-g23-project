# Group 23 — Chest X-ray findings versus ward prognosis (three-part script)

**Structure:** the 7-slide deck is divided into **three self-contained parts**. **Target total length: 4:20 (260 s)** across **Part 1 (85 s) + Part 2 (90 s) + Part 3 (85 s)**, played in order with no overlap and no hand-back to an earlier part. This presentation uses only completed results; no pending rerun numbers are included.

## Claim table — one member claims one part

Part assignments are intentionally **left open**. Any team member may claim any one part below (claim in the group chat, then write the claimed name into the third column here and into `course/team.tex` before generating the final report package).

| Part | Slides | Time window in full talk | Duration | Claimed by (fill name after claiming) |
| --- | --- | --- | ---: | --- |
| Part 1 — Question and AP/PA motivation | 1–2 | 0:00–1:25 | 85 s (1:25) | To be claimed |
| Part 2 — Protocol and encoder benchmark | 3–4 | 1:25–2:55 | 90 s (1:30) | To be claimed |
| Part 3 — Ward boundary, extra data, and takeaways | 5–7 | 2:55–4:20 | 85 s (1:25) | To be claimed |

**How to record:** each member records **only the slides of their claimed Part** in their own natural voice, reading the quoted lines below verbatim (italic lines are stage directions and are **not** spoken). Part 2 and Part 3 already open with a short bridging sentence, so the three clips can be concatenated cleanly in the order **Part 1 → Part 2 → Part 3** (or presented back to back live). Rehearse your own Part to land within about ±4 seconds of its target duration.

## Part 1 — Question and AP/PA motivation | 0:00–1:25 (85 s)

### Slide 1 | 0:00–0:38 (38 s)

*Slide 1 shows the two questions side by side and the three-part roadmap along the bottom.*

> A chest X-ray can show fluid in or around the lungs. But if a model can read those findings from an image, does it also predict which patients will deteriorate next? We are Group Twenty-three. We tested these as two separate scientific questions: whether frozen image features can recover findings documented in radiology reports, and whether image scores from those features actually improve prediction of intensive care transfer or in-hospital death on a general hospital ward.

### Slide 2 | 0:38–1:25 (47 s)

*Slide 2 explains why AP/PA projection is a shortcut control; Edelson et al. and Shamout et al. are cited on the slide.*

> Bedside early warning scores track physiological measurements over time, while prior chest X-ray work has predicted deterioration in patients with COVID-19 in the emergency department. We instead start the clock at a selected ward chest X-ray linked to routine clinical data. Its projection, A P or P A, is known without running any image model and can reflect how sick or mobile a patient is. We therefore compare every image model against projection alone, rather than treating every signal correlated with the image as direct pixel evidence.

## Part 2 — Protocol and encoder benchmark | 1:25–2:55 (90 s)

### Slide 3 | 1:25–2:08 (43 s)

*Slide 3 shows the frozen feature pipeline and the two test paths (ward: 3,950 train / 310 validation / 198 test).*

> Here is how we tested those two questions. We used linked Symile MIMIC chest X-rays and kept patients in one split only. Four frozen encoders supply features without fine-tuning: two DenseNet one hundred twenty-one checkpoints trained on NIH chest X-rays or ImageNet, plus DeiT Tiny and Vim Tiny. Logistic regression probes use only explicit positive and negative report labels. For the ward test, we select general ward admissions and predict first intensive care transfer or in-hospital death within forty-eight hours of imaging.

### Slide 4 | 2:08–2:55 (47 s)

*Slide 4 shows the four-encoder table; point to the AP/PA-only baseline row first, then the delta column.*

> On the left, projection alone reaches zero point five two eight average precision for edema and zero point six six nine for pleural effusion. Adding any of the four encoders raises average precision substantially: edema rises from zero point seven nine four to zero point eight eight six, and effusion from zero point eight eight zero to zero point nine one six. All eight paired ninety-five percent intervals against projection exclude zero. They compare each encoder with projection, however, not with one another, and higher effusion AP partly reflects its sixty-five percent prevalence.

## Part 3 — Ward boundary, extra data, and takeaways | 2:55–4:20 (85 s)

### Slide 5 | 2:55–3:30 (35 s)

*Slide 5 shows 0.244 to 0.239 AP and the interval plot; point to the dashed zero line.*

> Now turning to prognosis, we add just two numbers to laboratories and projection: NIH edema and effusion scores, never report labels. On one hundred ninety-eight test admissions with twenty-six events, average precision moves from zero point two four four to zero point two three nine. The paired change is minus zero point zero zero five, with interval minus zero point zero seven five to plus zero point zero five six, allowing gain or loss.

### Slide 6 | 3:30–3:58 (28 s)

*Slide 6 summarizes crossing-zero controls, test reuse, missing bedside comparators, and the 55-image Open-i pipeline check at the bottom.*

> Full embeddings and alternative models also gave intervals crossing zero. The ward test has only twenty-six events on a reused split, and contemporaneous vital signs were unavailable for a bedside early warning comparator. Separately, we processed fifty-five public Open-i radiographs with frozen ResNet features to verify image pipeline stability under darkening, a smoke check rather than clinical validation.

### Slide 7 | 3:58–4:20 (22 s)

*Slide 7 shows the two takeaways; hold the final slide through the closing sentence.*

> All four frozen encoders recovered report findings beyond projection, but two finding scores did not clearly improve forty-eight hour ward prediction. Being able to read an image is not the same as predicting what happens next. A fresh, larger cohort with bedside measurements is needed.

## Recording, assembly, and export checklist

- Every member records **their own claimed Part** in **their own voice**. Do not use generated, cloned, or impersonated speech or video, and do not have someone else read a member's part.
- If recording separately, export three clean clips with the matching slides shown for that Part only (Part 1: Slides 1–2; Part 2: Slides 3–4; Part 3: Slides 5–7), using consistent screen resolution and similar microphone levels. Concatenate in strict order **Part 1 → Part 2 → Part 3** with brief natural pauses at the joins.
- Course limits: ideal length **4–4.5 minutes**, hard maximum **5:00**. Target final measured duration **4:15–4:25** (with our script targets, 4:20). Play the final merged MP4 from start to finish to verify duration, that all three members' voices appear, clean transitions at 1:25 and 2:55, and all **7 slides** in order.
- Show aggregate results only: never show patient records, restricted MIMIC radiographs, private file paths, or credentials.
- Export **slides PDF separately** from the report-and-code ZIP and video MP4 (H.264/AAC, 1080p if available). Confirm naming and size limits on iSpace before submission.

## Non-spoken speaker notes (do not read aloud)

- **If asked why LVEF is not in the talk:** LVEF ≤40% had promising v1 on-file point estimates, but two evaluation flaws were found in the legacy script (scaler fitted before CV splitting and presence-only cluster bootstrap). Corrected v2 code is in the repository, but no v2 private-cache rerun results are on file; on-file CIs remain provisional (`on-file, CI validity under review`). Since this presentation uses only confirmed analyses, the main story is restricted to current report-finding decoding versus future 48-hour ward events.
- **If asked whether ImageNet pretraining beats NIH pretraining:** Table on Slide 4 gives paired intervals **against AP/PA alone**, not between encoders. ImageNet has the highest point estimates (edema 0.886, effusion 0.916), and the pipelines also differ in preprocessing and input normalization, so we do not claim a significant winner among encoders.
- **If asked what the ward CI means:** ΔAP is −0.005 with 95% CI [−0.075, +0.056]. The interval includes zero and is wide relative to the observed change; it neither proves equivalence/harm nor rules out a modest effect on a larger cohort. The test set had only 26 events and had been inspected previously.
- **Open-i provenance (verified):** 55 public NLM Open-i Indiana frontal radiographs processed with frozen TorchVision ResNet-18 (ImageNet-1K) 512-dimensional embeddings; median cosine similarity 0.997 for original vs. 10% darkened copies (55 pairs) vs. 0.875 for distinct originals (1,485 pairs), independently rerun on this machine into `outputs/course-extra-data/summary.json` and matching `course/additional-data.tex`. Pipeline smoke check only, not external clinical validation.

**Source cues:** Course brief *DLCV Project Overview*, pp. 12–16 (report ideally 5 pages excluding references; video 4–4.5 min, not over 5 min; each student must speak in their own voice; extra image data processed). Canonical probe numbers: `readability/results/canonical_numbers.md` (edema AP 0.528 baseline; four encoders 0.794–0.886; effusion AP 0.669 baseline; four encoders 0.880–0.916). Ward result: AP 0.244 → 0.239, paired difference −0.005 [−0.075, +0.056]. Slide 2 references: [Edelson et al., *JAMA Network Open* (2024)](https://doi.org/10.1001/jamanetworkopen.2024.38986); [Shamout et al., *npj Digital Medicine* (2021)](https://doi.org/10.1038/s41746-021-00453-0).
