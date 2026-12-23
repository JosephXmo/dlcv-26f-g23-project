# Group 23 — Chest X-ray findings versus ward prognosis

**Target: 4:15 total, including slide changes and handoffs.** Rehearse the quoted lines verbatim first. Use the unquoted cues to guide the visuals, not as extra narration.

## 1. Question | 0:00–0:29

*Show two questions side by side: recover a report finding versus predict a later ward event.*

> A chest X-ray can show fluid in or around the lungs. But if a model can pick up those findings, does that actually help predict who will deteriorate? We're Group Twenty-three. We tested those questions separately: first, whether frozen image features recover findings documented in reports, and second, whether two finding scores improve a ward risk model.

## 2. Related work and AP/PA | 0:29–1:01

*Show the two projections and cite Edelson et al. and Shamout et al. in the footer.*

> Ward early warning scores often track vital signs over time. Prior chest X-ray work has also predicted deterioration in emergency patients with COVID. We instead start the clock at a selected ward X-ray. The projection, A P or P A, can reflect how a patient was able to be imaged. So we compare against projection alone rather than treating every signal associated with the image as evidence from its pixels.

## 3. Methodology and cohorts | 1:01–1:40

*Show two cohort paths: report-label probes and ward prognosis. Label the latter with 3,950 training, 310 validation, and 198 test admissions.*

> We used linked Symile MIMIC data and kept patients separate across splits. For the image benchmark, we froze four encoders and trained simple logistic models. We counted only explicit positive and negative report labels for edema and effusion, leaving uncertain or blank labels out. For prognosis, we selected admissions on a general ward at imaging and looked for a first intensive care transfer or in-hospital death within forty-eight hours of that X-ray.

## 4. Encoder benchmark | 1:40–2:18

*Show two panels with labeled projection-only baselines. Point to each baseline before its four encoder results.*

> The four encoders were two DenseNet checkpoints, trained on NIH chest X-rays or ImageNet, plus DeiT Tiny and Vim Tiny. Adding any encoder to projection improved average precision, our measure of the precision and recall tradeoff. For edema, it rose from about point five three to between point seven nine and point eight nine. For effusion, it rose from point six seven to about point eight eight through point nine two.

## 5. Two-score ward result | 2:18–3:09

*Show labs + AP/PA versus labs + AP/PA + two NIH scores. Highlight 198 admissions, 26 events; AP 0.244 → 0.239; paired ΔAP −0.005 (95% CI −0.075 to +0.056). Point to zero on the interval plot.*

> Now we add just two numbers to labs and projection: the edema and effusion scores from NIH features, not the report labels or full embeddings. On the same one hundred ninety-eight test admissions, with twenty-six events, average precision went from point two four four to point two three nine. The paired change was minus point zero zero five, with a ninety-five percent confidence interval from minus point zero seven five to plus point zero five six. That leaves room for a gain or a loss, but no clear improvement.

## 6. Sensitivity and limitations | 3:09–3:49

*Show the fusion uncertainty and overlapping score distributions, or use the external-data slot described below.*

> Full embedding models also gave uncertain estimates. Finding scores overlapped across baseline risk groups; that doesn't tell us who benefits from adding an image. The ward test set had been used before, and we lacked the vital signs and other bedside inputs to reproduce a clinical early warning score. A fresh cohort with more events and bedside measurements taken near imaging would make for a stronger test.

**Optional external-data slot (replace the last spoken sentence; keep it under 20 words):** Only after a separate, permitted image set has actually been processed, state its verified source, what was run, and one verified aggregate result. Keep it separate from the ward comparison; an external image-only check does not validate ward prognosis. No processed result confirmed here. The slot is optional in the talk; processing additional image data is a course requirement.

## 7. Takeaways | 3:49–4:15

*Show the two questions again with one answer under each. Hold the final slide through the closing beat.*

> The four encoders recovered report findings better than projection alone. But when we added two of those finding scores to labs and projection, the ward model didn't clearly improve. The distinction matters: being able to read a finding from an image is not the same as improving prediction of what happens next.

## Speaker assignments by confirmed roster size

These are speaking roles, not claims about project contributions. Assign each role to a different enrolled student and use only confirmed names. The transitions are already in the narration; swap speakers at the indicated slide boundaries.

| Roster | Role | Slides and time |
| --- | --- | --- |
| 3 | A — question, context, and closing | 1–2 (0:00–1:01), then 7 (3:49–4:15); 1:27 total |
| 3 | B — methods and image benchmark | 3–4 (1:01–2:18); 1:17 |
| 3 | C — ward result and limitations | 5–6 (2:18–3:49); 1:31 |
| 4 | A — question and context | 1–2 (0:00–1:01); 1:01 |
| 4 | B — methods and image benchmark | 3–4 (1:01–2:18); 1:17 |
| 4 | C — ward result | 5 (2:18–3:09); 0:51 |
| 4 | D — limitations and closing | 6–7 (3:09–4:15); 1:06 |

## Recording and export checklist

- Confirm the roster and speaking assignments. Have every student record their own segment in their own voice. No generated, cloned, or impersonated voice or video.
- Rehearse the whole deck with a stopwatch, including handoffs and pauses on the results. Aim for 4:00–4:30; the final video must not exceed 5:00.
- Record locally with legible slides and consistent microphone levels. Disable notifications and close unrelated windows. Show aggregate results only; do not show patient records, restricted images, or credentials.
- Export slides to PDF and the recording to MP4 (H.264/AAC, 1080p if available), subject to course format instructions. Play the exported video end to end: verify duration, every student's speech, clean transitions, and readable axes and numbers. Check that the slide export has all seven slides in order.

**Source cues (not spoken):** Course brief *DLCV Project Overview (1).pdf*, pp. 12–16; project `manuscript.tex`, Methods and Results. Slide 2: [Edelson et al., *Early Warning Scores With and Without Artificial Intelligence*](https://doi.org/10.1001/jamanetworkopen.2024.38986); [Shamout et al., *An artificial intelligence system for predicting the deterioration of COVID-19 patients in the emergency department*](https://doi.org/10.1038/s41746-021-00453-0).
