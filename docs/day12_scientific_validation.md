# Sleepwise AI | Day 12 scientific validation audit

**Engineering checks passed. The historical models remain sensitive to input quality.** Keep the uncalibrated tuned L1 Logistic Regression (LR) as the prespecified primary research reference and tuned Gradient Boosting (GB) as challenger. Retain the 0.5 decision rule. No models, features, cutoffs or imputation policies were optimized using these results.

## What was verified

The supplied terminal transcript records 24 passing tests in 39.22 seconds on macOS with Python 3.14.0, five completed folds, successful historical report verification, a push of commit 43fdd84 to day12-model-robustness and a clean working tree. The staged file list excluded private reports.

The seven aggregate exports and six figures describe the F_near_inputs reduced cohort of 109 profiles, 36 positives and 51 inferred groups. Dataset, outer-fold and inner-fold digests in metadata agree with the Day 11 record. The ten model-fold rows report zero training-validation group overlap, zero exact input exposure and zero maximum clean probability differences against Days 9, 10 and 11. The validation sizes were 22, 22, 22, 22 and 21. The LR candidate sequence was lr_06 then four lr_04 fits. GB used gb_13, gb_13, gb_09, gb_12 and gb_15.

I recomputed the 36 scenario means, repeat counts and Brier-change sample standard deviations from 268 repeat records. Flip rates equal new errors plus corrections, and net error changes agree with sensitivity and specificity for all repeats. Profile and equal-group loss differences reconcile with clean scores. All 108 bootstrap point estimates reconcile with the summaries, including paired differences. No exact training matches were reported under any scenario. Near matches induced by perturbation were not measured.

This review used aggregate outputs and the terminal record. It did not rerun the models on the source CSV, inspect private records or independently regenerate bootstrap percentiles. The tests establish consistency of the reported experiment. No clinical robustness acceptance threshold was prespecified.

## Main failure mode

Replacing every sleep duration with the corresponding training median reduced detection of the 36 positive labels from 35 to 21 for LR and from 33 to 5 for GB. The confusion counts below follow from the reported class totals, sensitivity and specificity. They refer to low reported sleep quality.

| Scenario | LR TP / FN / FP / TN | GB TP / FN / FP / TN |
|---|---|---|
| clean | 35 / 1 / 3 / 70 | 33 / 3 / 3 / 70 |
| missing Sleep Duration | 21 / 15 / 1 / 72 | 5 / 31 / 0 / 73 |
| missing Stress Level | 24 / 12 / 3 / 70 | 22 / 14 / 1 / 72 |
| bias Sleep Duration +0.25 | 31 / 5 / 3 / 70 | 24 / 12 / 0 / 73 |
| bias Stress Level -1 | 25 / 11 / 1 / 72 | 27 / 9 / 1 / 72 |

The sleep outage changed 16 LR classifications (14 new errors, 2 corrections) and 31 GB classifications (28 new errors, 3 corrections). GB reached 100% specificity while missing 31 of 36 positives. This illustrates why high specificity alone is an inadequate description of robustness.

## Complete scenario results

ΔBrier is stressed loss minus each model's own clean loss. Positive changes indicate deterioration. Flip percentages describe changed decisions relative to the clean output. Random scenarios average 30 paired repetitions. Each other scenario is one deterministic pass. LR and GB share perturbed inputs.

| Scenario | LR ΔBrier | GB ΔBrier | LR flip | GB flip | LR sensitivity | GB sensitivity | Novelty flags |
|---|---:|---:|---:|---:|---:|---:|---:|
| clean | +0.00000 | +0.00000 | 0.00% | 0.00% | 97.22% | 91.67% | 21.10% |
| bias Heart Rate +3 | -0.00129 | -0.00338 | 0.00% | 0.92% | 97.22% | 94.44% | 22.02% |
| bias Heart Rate -3 | +0.00149 | +0.00423 | 0.00% | 1.83% | 97.22% | 86.11% | 21.10% |
| bias Physical Activity Level +5 | -0.00014 | -0.00007 | 0.00% | 0.00% | 97.22% | 91.67% | 18.35% |
| bias Physical Activity Level -5 | +0.00014 | -0.00091 | 0.00% | 0.00% | 97.22% | 91.67% | 22.94% |
| bias Sleep Duration +0.25 | +0.00911 | +0.00982 | 3.67% | 11.01% | 86.11% | 66.67% | 21.10% |
| bias Sleep Duration -0.25 | +0.00181 | +0.02267 | 0.92% | 6.42% | 97.22% | 94.44% | 22.94% |
| bias Stress Level +1 | +0.01484 | +0.01955 | 3.67% | 0.92% | 100.00% | 91.67% | 22.02% |
| bias Stress Level -1 | +0.01659 | +0.03875 | 11.01% | 7.34% | 69.44% | 75.00% | 24.77% |
| bias Systolic BP +5 | +0.00000 | -0.00025 | 0.00% | 0.00% | 97.22% | 91.67% | 26.61% |
| bias Systolic BP -5 | +0.00000 | +0.00001 | 0.00% | 0.00% | 97.22% | 91.67% | 16.51% |
| mcar 10% | +0.01231 | +0.01783 | 2.91% | 3.76% | 89.81% | 82.50% | 17.13% |
| mcar 30% | +0.04730 | +0.06234 | 9.57% | 11.80% | 72.87% | 62.22% | 11.25% |
| missing Sleep Duration | +0.07782 | +0.12222 | 14.68% | 28.44% | 58.33% | 13.89% | 12.84% |
| missing Stress Level | +0.04285 | +0.07263 | 13.76% | 11.93% | 66.67% | 61.11% | 20.18% |
| noise 1x | +0.02218 | +0.03135 | 5.99% | 8.78% | 87.59% | 81.67% | 23.15% |
| noise 2x | +0.08344 | +0.07167 | 13.94% | 14.71% | 77.50% | 73.15% | 31.56% |
| unseen occupation | +0.00005 | +0.00002 | 0.00% | 0.00% | 97.22% | 91.67% | 100.00% |

Clean Brier was 0.03660 for LR and 0.04158 for GB. Equal-group clean Brier was 0.05503 and 0.05330 respectively. At 2× noise, LR had the larger profile-weighted loss increase (+0.08344 vs +0.07167) even though it flipped fewer decisions. A probability can move substantially while remaining on the same side of 0.5.

For GB with a systematic +15 minute sleep reporting error, profile-weighted ΔBrier was +0.0098 while equal-group ΔBrier was −0.0023. Both descriptions matter because large groups contribute more to the profile-weighted estimate. GB sensitivity fell from 91.67% to 66.67%. For LR, understating stress by one point reduced sensitivity from 97.22% to 69.44%. The historical outcomes were held fixed throughout. These experiments model recording errors and cannot estimate the effect of changes in sleep behavior.

## Novelty and missingness

The training-derived distance cutoff is combined with a flag for any unseen category. On clean inputs 23/109 profiles were flagged, including nine with unseen categories. A 95th-percentile training cutoff does not imply a 5% held-out flag rate. With every sleep duration imputed, flags fell to 14/109, even as predictions worsened. At 30% random cell masking the average flag rate fell to 11.25%. Median and mode substitution can make a record look more typical. The aggregates cannot identify which errors the screen caught.

Conversely, replacing occupation with an unknown category flagged every profile and caused no classification flips in either family. A novelty flag describes input familiarity. Missing-field detection should be evaluated separately before imputation.

## Finite grid and case mix

The nine combinations of sleep offsets (−0.5, 0, +0.5 hour) and stress offsets (−1, 0, +1 point) crossed the decision boundary for 34/109 LR profiles (31.19%) and 33/109 GB profiles (30.28%) at least once. Mean maximum absolute probability changes were 0.2817 and 0.2623. Largest observed changes were 0.9321 and 0.9548. These are possible changes on the specified grid. The percentages do not predict how often real-world readings will flip. The overlap of vulnerable profiles cannot be inferred from the two counts.

| Profile weighting | LR Brier | GB Brier | LR sensitivity | GB sensitivity |
|---|---:|---:|---:|---:|
| age ge40 double | 0.04642 | 0.04957 | 96.23% | 88.68% |
| age lt40 double | 0.02659 | 0.03345 | 98.18% | 94.55% |
| observed | 0.03660 | 0.04158 | 97.22% | 91.67% |

Doubling the weights for age ≥40 raised Brier loss for both models. This reuses historical predictions and changes population weights only. It cannot establish external performance or an age-related causal effect.

## Uncertainty and interpretation

The table shows GB minus LR changes in Brier loss. Positive values mean greater degradation for GB. Each estimate has a pointwise 95% percentile interval from 1,000 paired group resamples. Repeat-level losses were averaged per profile before group resampling. These estimates condition on fixed fitted models and the simulated inputs.

| Scenario | Profile-weighted difference [95% interval] | Equal-group difference [95% interval] |
|---|---:|---:|
| noise 1x | +0.009174 [+0.000013, +0.020371] | +0.006769 [-0.005985, +0.020829] |
| noise 2x | -0.011769 [-0.029726, +0.005655] | -0.005037 [-0.023614, +0.012461] |
| mcar 10% | +0.005515 [-0.001562, +0.013775] | +0.005169 [-0.000195, +0.011588] |
| mcar 30% | +0.015039 [-0.005823, +0.040471] | +0.013556 [-0.000067, +0.028376] |
| missing Sleep Duration | +0.044396 [-0.045593, +0.160324] | +0.012386 [-0.032636, +0.060226] |
| missing Stress Level | +0.029779 [-0.010091, +0.068969] | +0.040350 [+0.002062, +0.080381] |

Of the 34 nonbaseline paired comparisons across both weightings, two intervals excluded zero. These were 1× noise per profile and missing stress with equal-group weighting. Neither result held under both weighting conventions. Intervals were unadjusted for multiple comparisons. In particular the missing-sleep difference remains uncertain even though both models deteriorated. No general robustness winner is established.

## Research follow-up

Evaluate an explicit pre-imputation completeness check for sleep duration and stress. In a future protocol, compare requesting the missing measurement or withholding a prediction with the existing fallback. Prespecify coverage, false negatives, false positives and loss among scored profiles. Document who is left without a score. Validate on fresh data before making deployment claims. Preserve the present results and frozen historical cohort for reproducibility.

