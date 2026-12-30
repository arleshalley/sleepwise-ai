# Sleepwise AI | Day 11 scientific validation audit

**Decision.** Retain the prespecified uncalibrated tuned L1 Logistic Regression (LR) as the primary research reference and tuned Gradient Boosting (GB) as challenger. Keep the threshold at p ≥ 0.5. The evidence supports reproducibility on the historical cohort. Model superiority, causal effects and external clinical validity remain unestablished.

## Evidence and scope

The supplied macOS terminal transcript reports Python 3.14.0, 23 passing tests in 13.89 seconds, successful validation, commit 3d6e3be pushed to day11-model-explainability and a clean working tree. The audit reviewed that transcript and seven Day 11 CSVs covering performance, splits, parity, coefficient stability, SHAP, permutation and paired bootstrap. It also cross-checked the saved Day 9 outer assignments and tuned out-of-fold (OOF) predictions and Day 10 raw_05 summary. No additional fitting or tuning was performed.

The Day 9 prediction rows match the archived fold, group, class and Day 11 candidate ID for every profile in each family. Recalculation from those predictions reproduced profile-weighted Brier, group-weighted Brier and AUC. Day 10 raw_05 point metrics and confusion counts agree with Day 11. The Day 11 parity export reports zero maximum probability difference against both prior runs in all ten model-fold combinations.

| Fold | Validation profiles | Groups | LR | GB |
|---|---:|---:|---|---|
| 1 | 22 | 8 | lr_06 | gb_13 |
| 2 | 22 | 8 | lr_04 | gb_13 |
| 3 | 22 | 12 | lr_04 | gb_09 |
| 4 | 22 | 11 | lr_04 | gb_12 |
| 5 | 21 | 12 | lr_04 | gb_15 |

F_near_inputs / reduced retained 109 deduplicated profiles, 36 positive labels and 51 inferred groups. All five split audits reported zero training-validation group overlap, zero exact input exposure and zero SHAP background overlap with validation groups. Each background used 12 distinct training groups. The terminal recorded maximum local SHAP reconstruction error of 2.49 × 10⁻¹⁴, within the 10⁻⁸ check. Additivity checks the arithmetic of explanations. It cannot establish causality or rule out target proxies.

## Performance and paired errors

| Measure | LR | GB |
|---|---:|---:|
| ROC AUC | 0.98383 | 0.99049 |
| Brier per profile | 0.03660 | 0.04158 |
| Brier with equal group weights | 0.05503 | 0.05330 |
| Sensitivity | 97.22% | 91.67% |
| Specificity | 95.89% | 95.89% |
| F1 | 0.94595 | 0.91667 |
| Balanced accuracy | 0.96556 | 0.93779 |
| TP / TN / FP / FN | 35 / 70 / 3 / 1 | 33 / 70 / 3 / 3 |
| Groups with any error | 3 / 51 | 6 / 51 |

Profile-weighted Brier gives every profile equal weight. Equal-group Brier averages the 51 within-group mean losses. GB minus LR changes from +0.00499 to −0.00172 under equal group weights. The evaluation unit changes the ordering. The supplied bootstrap addresses the profile-weighted statistic only.

Pairing the archived Day 9 raw predictions by profile at 0.5 gives 102 correct for both, three wrong for both (two false positives and one false negative), one error unique to LR (false positive), and three unique to GB (one false positive and two false negatives). These counts sum to 109. Two LR false positives belonged to the same group. The only LR false negative was also missed by GB. Seven distinct profiles were misclassified by at least one model. This overlap was reconstructed from the matching historical predictions. No individual records are included here.

## Paired uncertainty

The supplied 1,000 paired group draws were all accepted. Each draw holds fitted predictions fixed. Differences are GB minus LR.

| Measure | Difference | 95% percentile interval |
|---|---:|---:|
| Brier per profile | +0.00499 | −0.01303 to +0.02039 |
| ROC AUC | +0.00666 | −0.00253 to +0.03013 |
| F1 | −0.02928 | −0.10001 to +0.02541 |
| Balanced accuracy | −0.02778 | −0.07524 to +0.01064 |

All four intervals span zero. They leave the direction of the difference uncertain and do not establish equivalence. They exclude uncertainty from repeating tuning, fitting and sampling a new population.

## Feature attribution

Sleep Duration and Stress Level occupied ranks 1 and 2 in every fold for both models. These values are mean absolute SHAP contributions in positive-class log odds. Each model uses its own score scale and a fold-specific training background.

| Input | LR per profile | LR equal group | GB per profile | GB equal group |
|---|---:|---:|---:|---:|
| Sleep Duration | 2.735 | 2.672 | 1.354 | 1.434 |
| Stress Level | 3.027 | 2.636 | 1.177 | 1.342 |
| Age | 0.696 | 0.605 | 0.255 | 0.217 |

Dividing the sum of the two leading mean absolute contributions by the sum across all nine features gives 84.75% for LR and 81.65% for GB. These shares describe attribution magnitude. They cannot be read as variance explained, probability points or the proportion of clinical outcomes caused by these predictors.

For LR, stress ranked first by pooled profile magnitude. Sleep duration ranked first with equal-group weights, by median fold rank and by permutation loss. The robust conclusion is concentration on the pair. Differences in aggregation, background and loss function affect the order. The close relation between self-reported sleep measures and the target warrants a separate review of measurement timing and possible shortcuts. Importance alone cannot establish leakage.

## L1 contrasts

| Contrast | Direction across folds | Median model odds ratio | Observed fold range |
|---|---|---:|---:|
| Sleep Duration +1 hour | Negative in 5/5 | 0.0186 | 0.00246–0.0460 |
| Stress Level +1 point | Positive in 5/5 | 4.737 | 3.121–40.421 |
| Age +10 years | Negative in 4, zero in 1 | 0.375 | 0.325–1.000 |

Directions were stable for the leading two features, with considerable variation in magnitude. These are conditional contrasts from penalized models with overlapping training folds. The ranges are descriptive. Do not turn them into treatment effects or individual risk advice. Systolic BP and all reported BMI contrasts were zero in all folds. Some occupation contrasts varied dramatically, including a maximum odds ratio above 470 for Doctor versus Accountant with a median near 1.05. Such contrasts offer little support for profession-specific conclusions.

## Matched-size permutation

Thirty repeats exchanged whole feature blocks among groups of equal size within each held-out fold. Only 43/109 profiles (39.45%) were eligible. The remaining 66 contributed zero change. Across repeats, sleep duration actually changed for 37.58% of all profiles and stress for 36.24%.

| Feature | LR ΔBrier all | LR eligible | GB ΔBrier all | GB eligible |
|---|---:|---:|---:|---:|
| Sleep Duration | +0.04475 | +0.11343 | +0.04372 | +0.11083 |
| Stress Level | +0.03715 | +0.09418 | +0.03236 | +0.08202 |

The same eligible profiles contribute to both denominators, so these columns are rescalings of the same perturbations. Eligibility depends on group size and fold composition. Generalizing the eligible-only effect to the entire cohort would require additional assumptions. Small or negative changes for other inputs do not justify feature deletion from this retrospective review.

## Limits and follow-up

The supplied aggregate reports and terminal support a pass for the documented engineering checks. No fresh run on the original raw dataset was performed during this audit. Individual SHAP calculations, subgroup suppression and the complete set of plots were not independently inspected. Repeated use of this cohort limits confirmatory claims. The research label reflects reported low sleep quality. Clinical diagnosis, fairness, transportability and patient benefit remain unverified.

Keep individual explanations and underlying records private. If reviewing errors locally, begin with the shared false negative and the two shared false positives, then examine the four disagreements. Check measurement timing and label consistency without altering the evaluated folds, exclusions, threshold or candidate choices. Record new hypotheses separately for independent evaluation.
