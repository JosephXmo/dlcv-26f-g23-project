# Chest Radiograph Representations and 48-Hour Risk of Intensive Care Transfer or Death on General Wards

*Original Investigation — working draft*

## Key Points

**Question** Do frozen chest radiograph representations improve prediction of intensive care unit transfer or in-hospital death within 48 hours of imaging beyond laboratory results, electrocardiogram summaries, and radiographic projection?

**Findings** In this retrospective analysis of 4,458 admissions, frozen chest radiograph embeddings improved classification of report-derived edema and pleural effusion labels compared with projection alone. In the ward test set (198 admissions, 26 events), the image-only model had an average precision of 0.234 vs 0.131 for a constant prediction. Adding the same embeddings to the structured model changed average precision by −0.004 (95% CI, −0.128 to 0.146).

**Meaning** Frozen embeddings contained information about current radiographic findings and future ward events, but this study did not establish a prognostic benefit from adding them to the structured comparator.

## Abstract

**Importance** A chest radiograph representation can capture findings visible at acquisition without necessarily improving prediction of what happens next.

**Objective** To assess the standalone and incremental prognostic performance of frozen chest radiograph representations at the time of imaging on general wards and to assess their ability to classify selected report-derived findings.

**Design, Setting, and Participants** Retrospective analysis of Symile-MIMIC general ward admissions with a frontal radiograph obtained more than 24 and no more than 72 hours after admission and no intensive care unit (ICU) stay by imaging. The original patient-disjoint splits were retained.

**Exposures** Frozen DenseNet121 embeddings from an ImageNet pipeline and an NIH chest radiograph pipeline. Models were evaluated with or without laboratory results, electrocardiogram (ECG) waveform summaries, and anteroposterior or posteroanterior projection.

**Main Outcomes and Measures** First ICU transfer or in-hospital death after imaging and within 48 hours, with observation ending at discharge. Performance was measured by average precision (AP) and area under the receiver operating characteristic curve (AUROC), with paired patient-bootstrap confidence intervals for differences. Separate image-level tasks used explicit positive and negative report-derived labels.

**Results** The training, validation, and test sets included 3,950, 310, and 198 admissions, respectively. In the test set (26 events [13.1%]), NIH embeddings alone yielded AP of 0.234 and AUROC of 0.659 vs 0.131 and 0.500 for a constant predictor. AP was 0.234 for the structured model, 0.211 with added ImageNet embeddings, and 0.230 with added NIH embeddings; AUROC was 0.662, 0.653, and 0.672, respectively. Adding NIH embeddings changed AP by −0.004 (95% CI, −0.128 to 0.146) and AUROC by 0.009 (95% CI, −0.097 to 0.122). In image-level analyses, adding NIH embeddings to projection increased AP from 0.528 to 0.856 for edema and from 0.669 to 0.884 for pleural effusion.

**Conclusions and Relevance** Frozen chest radiograph embeddings captured signal for selected report-derived findings and discriminated ward events better than a constant predictor. This exploratory analysis did not establish incremental prognostic value over the available structured inputs; the intervals were wide and the test set was reused.

## Introduction

Clinical deterioration on general wards can prompt transfer to an ICU. Early warning scores usually use measurements that can be updated throughout an admission, whereas an image-based prediction is anchored to when a radiograph is obtained.[1] Chest radiographs have been studied as prognostic inputs in emergency department patients with COVID-19,[2] but this setting differs from a general ward both in why imaging is obtained and in what outcomes are being predicted.

For computer vision, two questions must be separated. Can a frozen image representation recover findings documented on the radiograph? Does the same representation add information about future events beyond the variables already recorded? To address these questions, we compared fixed DenseNet121 feature extraction pipelines, tested pixels against a projection-only comparator, and evaluated matched models with and without image features on the same admissions. We also tested whether reducing the image to scores for edema and pleural effusion improved risk prediction.

## Methods

### Cohort and Outcome

This retrospective secondary analysis used Symile-MIMIC v1.0.0,[3] which links a selected frontal radiograph, ECG, and laboratory data for multimodal learning. We used the supplied image selection and the original patient-disjoint splits, not the published Symile objective or weights. The selected image was obtained more than 24 and no more than 72 hours after admission; this was neither a census of ward radiographs nor a cohort indexed to the first emergency department radiograph. For the retrieval test split, only the matched image-admission pair per query was retained. Retrieval labels were not used as clinical outcomes.

The unit of analysis was an admission, indexed at acquisition of the selected anteroposterior (AP) or posteroanterior (PA) radiograph. MIMIC-IV v3.1 admissions and transfers were used to verify admission identity and ward and ICU timing; admission, discharge, and death dates and times were taken from the Symile master table.[4] We excluded unmatched admissions, images outside the admission, inconsistent death records or death by imaging, ICU entry at or before imaging, and records without a uniquely identifiable general ward at imaging.

The outcome was first ICU transfer or in-hospital death occurring strictly after imaging and no later than the earlier of 48 hours or discharge. ICU transfers were not adjudicated as planned or unplanned. Admissions without an observed event and with insufficient follow-up to determine the outcome were excluded rather than treated as negative.

### Structured Predictors

We used 50 laboratory item–unit combinations selected from training data. For each combination, we used the earliest eligible finite value in the 24 hours before or after admission, requiring measurement time to precede or equal recording time and recording time to precede or equal imaging. Results without an admission identifier were eligible only if they belonged to the same patient and were measured before admission in that window. ECG features were seven waveform summary statistics per lead from 12 leads. The MIMIC-IV-ECG inventory was used to verify patient, recording, and acquisition time; the ECG had to fall within a uniquely identified admission and be acquired no later than imaging.[5] There was no independent timestamp for when ECG results became available. Missing modalities did not result in exclusion. The structured comparator also included AP or PA projection. Concurrent ward vital signs, oxygen use, or mental status needed to reproduce NEWS, NEWS2, MEWS, or qSOFA were not available for a faithful comparison.

### Image Representations and Comparators

Both pipelines used the same image tensors and 224 × 224 center crop. Frozen DenseNet121 encoders produced a 1,024-dimensional vector by global average pooling of the final convolutional feature map, without an additional rectified linear activation, a classification head, or fine-tuning.[6] The ImageNet pipeline used the normalized 3-channel tensor with TorchVision ImageNet weights.[7] The NIH pipeline reversed the supplied channel normalization, verified that all channels represented the same grayscale image, and mapped the single channel from [0, 1] to [−1024, 1024] for the TorchXRayVision `densenet121-res224-nih` encoder.[8] We did not use combined weights trained on MIMIC-CXR. Because preprocessing and weights differed, this comparison estimates the difference between the two pipelines, not the isolated effect of the pretraining dataset.

The main model comparison used the same L2-regularized logistic regression pipeline with labs, ECG, and projection, with or without either image embedding. Additional analyses used a constant score equal to training prevalence, image features alone, projection alone, and matched comparisons using smaller structured baselines. We also compared shallow histogram gradient boosting models with labs and projection, with or without NIH embeddings. The trees had maximum depth 2, learning rate 0.05, at least 30 observations per leaf, and at most 63 bins; the number of iterations (50 or 100) and L2 penalty (1 or 10) were tuned without early stopping.

### Image-Level Findings and Image-Derived Scores

In separate classification analyses, we compared projection alone with projection plus the frozen NIH representation for edema, pleural effusion, and pneumothorax. The image-level samples used the original splits, were deduplicated by examination, and retained only matched retrieval pairs where applicable. We included only explicit positive and negative CheXpert report-derived labels from MIMIC-CXR-JPG; uncertain and blank labels were not considered negative.[9] In a small pneumothorax analysis, we sampled an equal number of explicit negative and positive images within each split. The AP from this balanced sample does not estimate performance at natural prevalence.

For the ward risk analysis, separate regularized logistic classifiers (C = 0.01) produced scores for edema and pleural effusion from the NIH embeddings. Scores for fitting the risk model were generated out of fold by patient, including within tuning folds; validation and test scores came from image classifiers fitted on training patients only. Report labels were never direct inputs to the risk model. The comparison was labs plus projection with vs without the two image scores.

### Statistical Analysis

Models used the same patient-grouped 5-fold splits (seed 42) within training. Preprocessing was fitted only on the fitting partition; numeric features were standardized and missing values were mean-imputed with missingness indicators for individual laboratory inputs and for the ECG as a whole, when included. For each logistic risk model, C was selected by mean training cross-validation AP from 0.0001, 0.001, 0.01, 0.1, and 1. Final models were fitted on the training split and the separate validation split was used for checks. The original test split had been evaluated previously; these comparisons are exploratory, not independent validation.

AP summarizes precision over increments in recall and is not the trapezoidal area under the precision-recall curve. For a constant predictor, test AP is the event fraction.[10] We also report AUROC and, for the three main matched models, Brier scores. Two-sided percentile 95% CIs for within-cohort model differences were obtained from 2,000 bootstrap resamples by patient, with models compared on the same resamples. No multiplicity adjustment was applied. Differences were computed before rounding.

## Results

### Cohort and Data Availability

After removing unmatched retrieval candidates, 10,000 training, 750 validation, and 464 test admissions were screened. Of these, 3,985, 313, and 199, respectively, met the eligibility criteria; 35, 3, and 1 were then excluded for unknown outcome status. The final splits comprised 3,950, 310, and 198 admissions from 3,564, 309, and 198 patients. There were 324 (8.2%), 22 (7.1%), and 26 (13.1%) events, respectively. At least one eligible laboratory result was available for 3,916, 306, and 197 admissions, respectively; a time-matched ECG was available for 921, 78, and 51.

### Standalone and Incremental Ward Prognosis

NIH embeddings alone had higher test AP and AUROC than a constant predictor (Table 1). Projection alone had AP of 0.176 and AUROC of 0.644. Adding NIH embeddings to projection changed AP by 0.058 (95% CI, −0.009 to 0.215) and AUROC by 0.016 (95% CI, −0.080 to 0.107). Thus, the comparison against a constant predictor does not establish what the pixels add beyond projection.

In the matched comparison with labs, ECG, and projection, neither image pipeline showed a clear gain over the structured model. The NIH pipeline had higher point estimates than the ImageNet pipeline on the test set (AP difference, 0.019 [95% CI, −0.066 to 0.150]; AUROC difference, 0.018 [95% CI, −0.061 to 0.092]), but both metrics ranked the pipelines in the opposite order on the validation set. Test Brier scores were 0.112 for the structured model, 0.114 with ImageNet embeddings, and 0.113 with NIH embeddings.

**Table 1. Test Performance for 48-Hour ICU Transfer or In-Hospital Death**

| Model | AP | AUROC | Comparison for difference | AP difference (95% CI) | AUROC difference (95% CI) |
|---|---:|---:|---|---|---|
| Constant score | 0.131 | 0.500 | — | — | — |
| NIH embeddings only | 0.234 | 0.659 | Constant score | 0.102 (0.028 to 0.261) | 0.159 (0.047 to 0.260) |
| Projection only | 0.176 | 0.644 | — | — | — |
| Labs + ECG + projection | 0.234 | 0.662 | — | — | — |
| Labs + ECG + projection + ImageNet embeddings | 0.211 | 0.653 | Labs + ECG + projection | −0.023 (−0.123 to 0.048) | −0.009 (−0.115 to 0.101) |
| Labs + ECG + projection + NIH embeddings | 0.230 | 0.672 | Labs + ECG + projection | −0.004 (−0.128 to 0.146) | 0.009 (−0.097 to 0.122) |

All rows use the same 198 test admissions (26 events). AP indicates average precision; AUROC, area under the receiver operating characteristic curve; ECG, electrocardiogram; ICU, intensive care unit; and NIH, National Institutes of Health.

In sensitivity analyses, adding NIH embeddings to labs alone increased logistic regression AP from 0.185 to 0.245 and AUROC from 0.584 to 0.672; both difference intervals included zero. When projection was already included with labs, the corresponding logistic regression estimates did not improve (AP, 0.244 to 0.240; AUROC, 0.679 to 0.676). In shallow gradient boosting with labs and projection, AP increased from 0.178 to 0.274 and AUROC from 0.587 to 0.651 (AP difference, 0.095 [95% CI, −0.057 to 0.255]; AUROC difference, 0.064 [95% CI, −0.053 to 0.176]). This compares two tree models, not the fused tree with a structured logistic model.

### Classification of Radiographic Findings

The NIH embeddings improved classification of report-derived edema and pleural effusion labels relative to projection alone (Table 2). The smaller pneumothorax comparison was inconclusive. When the out-of-fold edema and effusion scores were added to the ward model with labs and projection, AP changed from 0.244 to 0.239 (difference, −0.005 [95% CI, −0.075 to 0.056]) and AUROC from 0.679 to 0.678 (difference, −0.001 [95% CI, −0.074 to 0.074]).

**Table 2. Test Performance for Classification of Report-Derived Findings**

| Finding (positive/negative images) | AP: projection / + NIH | AUROC: projection / + NIH | AP difference (95% CI) | AUROC difference (95% CI) |
|---|---|---|---|---|
| Edema (82/88) | 0.528 / 0.856 | 0.583 / 0.861 | 0.328 (0.255 to 0.407) | 0.278 (0.209 to 0.342) |
| Pleural effusion (166/90) | 0.669 / 0.884 | 0.543 / 0.814 | 0.215 (0.162 to 0.267) | 0.271 (0.201 to 0.334) |
| Pneumothorax (17/17; balanced sample) | 0.518 / 0.574 | 0.529 / 0.574 | 0.056 (−0.080 to 0.237) | 0.045 (−0.161 to 0.242) |

The samples differ by finding and are not the 198-admission prognosis test set. Differences compare projection plus NIH embeddings with projection alone on the same images for each finding.

A separate exploratory pilot evaluated 30-day acute readmission after discharge among admissions with heart failure. Its endpoint, prediction time, and eligible cohort differed from those of the ward analysis; results are reported in the eAppendix and are not a validation of the ward model.

## Discussion

The same frozen representation gave different answers to two questions. It substantially improved classification of edema and pleural effusion report labels over projection alone, and it discriminated future ward events better than a constant predictor. However, adding it to available structured variables did not establish a prognostic gain. Recovering information about what was present on the image was not sufficient to improve prediction of what occurred during the next 48 hours.

Projection alone discriminated the composite outcome to a degree similar to that of the image-only model by AUROC. Projection may reflect imaging circumstances or patient status, and image features may encode some of the same information; the analysis does not identify which cues the encoder used or whether they were causally related to the outcome. The direction and size of the incremental estimates depended on the baseline and model. The findings do not establish equivalence, nor do they rule out useful image information with different representations, timing, or clinical comparators.

The imaging-indexed comparison in this study differs from the repeated measurements used by ward early warning systems and from disease-specific emergency department imaging studies.[1,2] Their performance estimates are not direct benchmarks. A more informative next evaluation would pair chest images with contemporaneous ward vital signs and oxygen data, compare models with and without pixels on the same patients, and use an independent test cohort with enough events to estimate a clinically relevant difference.

### Limitations

The selected Symile radiographs represent a subset of admissions imaged within a restricted time window; the results do not generalize directly to all ward admissions or to ED triage. Some ICU transfers may have been planned, and discharge ends ascertainment of the in-hospital outcome. The structured inputs were sparse for ECG, labs did not necessarily describe the state immediately before imaging, and we could not test a faithful bedside early warning comparator. The image-level reference standards were report-derived, not independently adjudicated, and performance on those labels does not establish radiologist-level diagnosis or explain the model's risk predictions. The head-to-head encoder comparison does not isolate pretraining effects. The test set was reused and included 26 events; intervals were wide, analyses were not multiplicity adjusted, and no external or prospective performance or clinical utility was assessed.

## Conclusions

Frozen chest radiograph embeddings improved recognition of selected report-derived findings and contained standalone prognostic signal for 48-hour ICU transfer or death. Their incremental value over available structured variables at the time of imaging was not established.

## References

1. Edelson DP, Churpek MM, Carey KA, et al. Early warning scores with and without artificial intelligence. *JAMA Netw Open*. 2024;7(10):e2438986. doi:10.1001/jamanetworkopen.2024.38986
2. Shamout FE, Shen Y, Wu N, et al. An artificial intelligence system for predicting the deterioration of COVID-19 patients in the emergency department. *NPJ Digit Med*. 2021;4:80. doi:10.1038/s41746-021-00453-0
3. Saporta A, Puli AM, Goldstein M, Ranganath R. Symile-MIMIC: a multimodal clinical dataset of chest X-rays, electrocardiograms, and blood labs from MIMIC-IV. Version 1.0.0. PhysioNet; 2025. doi:10.13026/3vvj-s428
4. Johnson A, Bulgarelli L, Pollard T, et al. MIMIC-IV. Version 3.1. PhysioNet; 2024. doi:10.13026/kpb9-mt58
5. Gow B, Pollard T, Nathanson LA, et al. MIMIC-IV-ECG: Diagnostic Electrocardiogram Matched Subset. Version 1.0. PhysioNet; 2023. doi:10.13026/4nqg-sb35
6. Huang G, Liu Z, Van Der Maaten L, Weinberger KQ. Densely connected convolutional networks. In: *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition*; 2017.
7. TorchVision. DenseNet121 model documentation: `DenseNet121_Weights.IMAGENET1K_V1`. https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.densenet121.html
8. TorchXRayVision. DenseNet121 model definitions and NIH-specific `densenet121-res224-nih` checkpoint. https://github.com/mlmed/torchxrayvision/blob/master/torchxrayvision/models.py
9. Johnson A, Lungren M, Peng Y, et al. MIMIC-CXR-JPG: chest radiographs with structured labels. Version 2.0.0. PhysioNet; 2019. doi:10.13026/8360-t248
10. Saito T, Rehmsmeier M. The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLoS One*. 2015;10(3):e0118432. doi:10.1371/journal.pone.0118432

## eAppendix. Exploratory 30-Day Acute Readmission Pilot in Heart Failure Admissions

### Methods

This analysis used discharge as the prediction time. The outcome was a locally documented emergency or urgent readmission within 30 days, not necessarily for heart failure. Admissions with unknown follow-up, ambiguous return status, or competing death were not counted as event-free controls. Negative outcomes required documentation beyond 30 days. The analysis does not capture readmissions to other hospitals. The original patient-disjoint splits comprised 2,240 training admissions (1,831 patients; 617 events), 114 validation admissions (111 patients; 28 events), and 85 test admissions (84 patients; 13 events).

The structured model included age, sex, length of stay, prior admissions over 30 and 365 days, admission type and source, discharge destination, and AP/PA projection; it did not include discharge laboratories or vital signs. The models used L2-regularized logistic regression. Comparisons used either the whole frozen NIH image embedding or one or both image-derived scores for edema and cardiomegaly. The image-only model used embeddings without explicit projection metadata. The finding classifiers used explicit report-derived positive and negative labels and generated out-of-fold training scores by patient; validation and test scores came from classifiers fitted only on training patients. Regularization for the score-augmented risk models and the image classifiers was fixed at C = 1. The test set had been evaluated previously.

### Results

**eTable 1. Test Performance for Locally Observed Acute Readmission Within 30 Days**

| Model | AP | AUROC |
|---|---:|---:|
| Constant score | 0.153 | 0.500 |
| Structured | 0.281 | 0.630 |
| NIH embeddings only | 0.180 | 0.418 |
| Structured + NIH embeddings | 0.170 | 0.495 |
| Structured + edema score | 0.283 | 0.631 |
| Structured + cardiomegaly score | 0.279 | 0.629 |
| Structured + both scores | 0.283 | 0.636 |

Relative to the structured model, the image-only model changed AP by −0.101 (95% CI, −0.361 to 0.103) and AUROC by −0.213 (95% CI, −0.416 to −0.026). These intervals compare against the structured model, not against a constant predictor. Adding whole embeddings changed AP by −0.110 (95% CI, −0.310 to 0.003) and AUROC by −0.136 (95% CI, −0.272 to 0.00002; upper bound positive before rounding). Adding both finding scores changed AP by 0.002 (95% CI, −0.006 to 0.011) and AUROC by 0.005 (95% CI, −0.003 to 0.014). In validation, AP and AUROC were 0.279 and 0.553 with both scores vs 0.278 and 0.556 with structure alone. The test sample with explicit cardiomegaly labels had only 2 negative and 40 positive labels, limiting evaluation of that scoring model.

### Feasibility of a Discharge-Aligned Comparison

Only 13 of the 85 test admissions had an original study within 48 hours before discharge, including 1 readmission event. A separate inventory selected the radiology report nearest to discharge within the same admission among reports inferred from their text to describe a frontal study. At 48 hours, original vs report-based counts were 333 vs 490 training admissions (74 vs 155 events), 18 vs 21 validation admissions (3 vs 4 events), and 13 vs 12 test admissions (1 vs 1 event). These inventories are not nested: report-based selection is not proof of matched image pixels or projection, and the newly selected studies lacked verified local pixels and matched finding labels. No model was trained on this inventory.

A separate audit found complete recording of creatinine, blood urea nitrogen, sodium, potassium, and bicarbonate in the 48 hours before discharge for 95.5%, 93.9%, and 91.8% of training, validation, and test admissions, respectively. Complete coverage of those labs and all five available ICU or emergency department vital sign proxies was 12.1%, 7.0%, and 10.6%, respectively, with no test events in the complete subset. These proxies are not general-ward vitals; measurement time did not independently establish availability in the emergency department data. Laboratory coverage supports a future lab-based comparator but does not estimate its performance: no discharge lab model was fitted. The pilot does not resolve whether residual congestion on a verified near-discharge radiograph predicts acute readmission.
