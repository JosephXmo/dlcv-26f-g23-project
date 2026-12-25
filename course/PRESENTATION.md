# Group 23 — Chest X-ray findings versus ward prognosis

**Target: 4:20 total (260 s) across three continuous, non-overlapping speaker segments (85 s + 90 s + 85 s).** Rehearse the quoted English lines verbatim first. Unquoted italic cues describe what is on screen and are not spoken.

## Speaker assignments (equal one-third overall contribution)

Consistent with `team.tex`, all three members participate across the full project workflow with approximately equal shares of total work. For the recorded video, each person presents **one continuous block** with no hand-back to an earlier speaker.

| Speaker | Presenter | Segment time | Duration | Slides |
| --- | --- | --- | ---: | --- |
| Speaker 1 | Xiang Li | 0:00–1:25 | 85 s (1:25) | 1–2 |
| Speaker 2 | Jukie ZHANG | 1:25–2:55 | 90 s (1:30) | 3–4 |
| Speaker 3 | Third teammate (name to be confirmed in `team.tex`) | 2:55–4:20 | 85 s (1:25) | 5–7 |

Before recording, replace the Speaker 3 placeholder here and in `course/team.tex` with the confirmed full name. If the three members agree to swap speaking blocks, update the presenter column and `team.tex` segment lines together so they match.

## Segment 1 — Speaker 1 (Xiang Li): Question, shortcut control, and tasks | 0:00–1:25 (85 s)

### Slide 1 | 0:00–0:38 (38 s)

*Slide 1 shows the two questions side by side: decode a report finding versus predict a future ward event.*

> A chest X-ray can show fluid in or around the lungs. But if a model can read those findings from an image, does it also predict which patients will deteriorate next? We are Group Twenty-three. We tested these as two separate scientific questions: whether frozen image features can recover findings documented in radiology reports, and whether image scores from those features actually improve prediction of intensive care transfer or in-hospital death on a general hospital ward.

### Slide 2 | 0:38–1:25 (47 s)

*Slide 2 shows AP/PA shortcut motivation; Edelson et al. and Shamout et al. are cited on the slide.*

> Bedside early warning scores track physiological measurements over time, while prior chest X-ray work has predicted deterioration in patients with COVID-19 in the emergency department. We instead start the clock at a selected ward chest X-ray linked to routine clinical data. Its projection, A P or P A, is known without running any image model and can reflect how sick or mobile a patient is. We therefore compare every image model against projection alone, rather than treating every signal correlated with the image as direct pixel evidence.

## Segment 2 — Speaker 2 (Jukie ZHANG): Protocol and encoder benchmark | 1:25–2:55 (90 s)

### Slide 3 | 1:25–2:08 (43 s)

*Slide 3 shows the frozen feature pipeline and the two cohort/test paths (3,950 train / 310 validation / 198 test ward admissions).*

> We used linked Symile MIMIC chest X-rays and kept patients in one split only. Four frozen encoders supply features without any fine-tuning: two DenseNet one hundred twenty-one checkpoints trained on NIH chest X-rays or ImageNet, plus DeiT Tiny and Vim Tiny. Logistic regression probes use only explicit positive and negative report labels for edema and effusion. For the ward test, we select general ward admissions and predict first intensive care transfer or in-hospital death within forty-eight hours of imaging.

### Slide 4 | 2:08–2:55 (47 s)

*Slide 4 shows the four-encoder table with projection baselines; point to AP/PA-only first, then the delta column.*

> On the left, projection alone reaches zero point five two eight average precision for edema and zero point six six nine for pleural effusion. Adding any of the four encoders raises average precision substantially: edema rises from zero point seven nine four to zero point eight eight six, and effusion from zero point eight eight zero to zero point nine one six. All eight paired ninety-five percent intervals against projection exclude zero. They compare each encoder with projection, however, not with one another, and higher effusion AP partly reflects its sixty-five percent prevalence.

## Segment 3 — Speaker 3 (Third teammate (name to be confirmed in `team.tex`)): Ward boundary, extra data, and takeaways | 2:55–4:20 (85 s)

### Slide 5 | 2:55–3:30 (35 s)

*Slide 5 shows 0.244 to 0.239 AP and the interval plot; point to the dashed zero line.*

> Now we add just two numbers to laboratories and projection: NIH edema and effusion scores, never report labels. On one hundred ninety-eight test admissions with twenty-six events, average precision moves from zero point two four four to zero point two three nine. The paired change is minus zero point zero zero five, with interval minus zero point zero seven five to plus zero point zero five six, allowing gain or loss.

### Slide 6 | 3:30–3:58 (28 s)

*Slide 6 summarizes crossing-zero controls, test reuse, missing bedside comparators, and the 55-image Open-i pipeline check at the bottom.*

> Full embeddings and alternative models also gave intervals crossing zero. The ward test has only twenty-six events on a reused split, and contemporaneous vital signs were unavailable for a bedside early warning comparator. Separately, we processed fifty-five public Open-i radiographs with frozen ResNet features to verify image pipeline stability under darkening, a smoke check rather than clinical validation.

### Slide 7 | 3:58–4:20 (22 s)

*Slide 7 shows the two takeaways; hold the final slide through the closing sentence.*

> All four frozen encoders recovered report findings beyond projection, but two finding scores did not clearly improve forty-eight hour ward prediction. Being able to read an image is not the same as predicting what happens next. A fresh, larger cohort with bedside measurements is needed.

## Recording and export checklist

- Every member records their own segment in their own natural voice. Do not use generated, cloned, or impersonated speech or video, and do not have another person speak a member's part.
- Rehearse all three blocks back to back with slide transitions included. Target 4:15–4:25 overall; the course ideal is 4–4.5 minutes and the hard limit is **5:00**.
- Record locally with legible slides and consistent microphone levels. Disable notifications and close unrelated windows. Show aggregate results only; never display patient records, restricted MIMIC radiographs, private file paths, or credentials.
- Export slides to PDF and the recording to MP4 (H.264/AAC, 1080p if available). Submit **slides PDF separately** from the report-and-code bundle. Play the MP4 from start to finish and verify measured duration (4:15–4:25 target, strictly below 5:00), that all three voices appear with clean handoffs at 1:25 and 2:55, and that all 7 slides appear in order.

**Source cues (not spoken):** Course brief *DLCV Project Overview*, pp. 12–16 (report ideally 5 pages excluding references; video 4–4.5 min, not over 5 min; each student must present; extra image data requirement). Canonical probe numbers: `readability/results/canonical_numbers.md` (edema AP 0.528 baseline; four encoders 0.794–0.886; effusion AP 0.669 baseline; four encoders 0.880–0.916). Ward result: AP 0.244 → 0.239, paired difference −0.005 [−0.075, +0.056]. Open-i check (independently rerun locally and matching `outputs/course-extra-data/summary.json` and `course/additional-data.tex`): 55 public NLM Open-i Indiana frontal radiographs, frozen TorchVision ResNet-18 ImageNet-1K 512-dimensional embeddings, median cosine similarity 0.997 (original vs. 10% darkened, 55 pairs) vs. 0.875 (distinct originals, 1,485 pairs); pipeline smoke check only, not external clinical validation. Slide 2 references: [Edelson et al., *JAMA Network Open* (2024)](https://doi.org/10.1001/jamanetworkopen.2024.38986); [Shamout et al., *npj Digital Medicine* (2021)](https://doi.org/10.1038/s41746-021-00453-0).
