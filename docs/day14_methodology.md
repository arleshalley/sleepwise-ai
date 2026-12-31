# Day 14 | Subgroup performance, fairness and selective prediction

## Research question

Which recorded subgroups receive fewer decisions or have more errors when we apply the frozen Day 13 policies? The primary comparison is the change in the share of all positive profiles detected when moving from full coverage to entropy screening. Inspect each baseline and entropy estimate jointly. Agreement, bootstrap stability and their combined rule are secondary diagnostics. The primary reference remains tuned L1 logistic regression. Tuned gradient boosting is the challenger.

The analysis is retrospective. Design choices below were made after reviewing the Day 13 aggregate findings. No subgroup outcomes are used to fit a model, pick a threshold, alter a fold or choose a policy.

## Frozen inputs

The audit reads the processed data and the local Day 8–13 report chain. It calls Day 12's verified loader and Day 13's verification routines. It checks the historical dataset, outer assignment and Day 9 inner assignment digests, F_near_inputs, reduced features, 109 retained profiles, 51 inferred groups and 36 low-sleep-quality labels. Each family must match the sorted profile IDs, labels, groups, fold IDs, candidate IDs and prior predicted probabilities. Historical probabilities use absolute tolerance 1e-6 with exact decision parity at 0.5. Day 13 entropy limits are checked against training-side Day 10 raw middle-fold probabilities. Day 13 bootstrap intervals are reused without repeating the original refits.

Profiles are the units of the point estimates. Inferred near-duplicate groups are the units resampled for uncertainty. A profile need not represent a distinct patient. The outcome is a label derived from the recorded sleep quality score. These data cannot establish clinical diagnoses, demographic representativeness or the consequences of subsequent review.

## Partitions and policies

- Gender, BMI Category and Occupation use the exact recorded labels. Do not infer identity or silently collapse labels. Inspect possible synonyms such as Normal and Normal Weight before interpretation.
- Age uses under 40 versus 40 and over, following the Day 12 case-mix experiment. This is a descriptive split without a clinical cutoff interpretation.
- Gender by age uses observed combinations only. Absent combinations have no evidence. The five dimensions overlap. Sum counts within one dimension at a time.
- All issues a prediction for every clean profile. Entropy retains scores at or below the fold-specific training cutoff, including ties. Agreement requires matching decisions. Bootstrap stability requires that the central bootstrap range stays on one side of 0.5. Combined requires all three checks.

## Estimands

For profile i let y be its binary label, p its uncalibrated probability, h = 1[p ≥ 0.5] and a its indicator of receiving a decision. All counts refer to the stated subgroup. TP, FP, TN and FN count issued decisions only. D+ and D− count deferred positives and negatives. Let P = TP + FN + D+, N = TN + FP + D−, n = P + N and A = TP + FP + TN + FN.

| Output metric | Formula | Question |
|---|---|---|
| coverage | A / n | Who receives a decision? |
| positive_coverage | (TP + FN) / P | How many positive profiles receive one? |
| negative_coverage | (TN + FP) / N | How many negative profiles receive one? |
| detection | TP / P | What fraction of all positive profiles gets a positive decision? |
| sensitivity | TP / (TP + FN) | How many accepted positives are detected? |
| specificity | TN / (TN + FP) | How many accepted negatives are classified correctly? |
| fpr | FP / (FP + TN) | How often are accepted negatives flagged? |
| fnr | FN / (TP + FN) | How often are accepted positives missed? |
| risk | (FP + FN) / A | What fraction of issued decisions is wrong? |
| selection | (TP + FP) / n | What fraction of all profiles gets a positive decision? |
| brier | Σ a(p − y)² / A | How large is the mean squared probability error among accepted profiles? |

When both factors exist, detection = positive coverage × accepted sensitivity. Deferral rate equals 1 − coverage. Undefined denominators produce missing values. Detection is zero when positives exist but all are deferred. Sensitivity is then undefined.

### A clinical analogy

Suppose 12 records carry a positive label. A screening service classifies six correctly, misses one and defers five for review. Sensitivity among accepted positives is 6/7 or 85.7%. The service has directly detected 6/12 or 50%. The five unresolved records still require follow-up. There are no review outcomes in this dataset.

### Fairness contrasts

For metric M and level L, the signed contrast is M(L) − M(every other level of that dimension). A detection gap of −0.15 means 15 percentage points fewer positives detected. For risk, a positive gap means more errors. Brier differences stay in squared probability units. Binary partition contrasts mirror one another. For multicategory dimensions each level has a different pooled comparator.

With full issuance, sensitivity differences describe equal opportunity gaps. Consider FPR differences alongside them when examining equalized odds. With deferral, conditional sensitivity compares selected populations. Always examine detection, positive coverage and denominators as well. Selection-rate differences can reflect differences in label prevalence. A gap alone cannot establish a causal effect or unlawful discrimination.

For a given level the model contrast is M(GB) − M(LR). Both models see the same initial profiles. Selective policies may accept different subsets, so conditional metrics may have different denominators.

## Uncertainty and support

Draw 2,000 bootstrap samples using seed 14014. For G original groups each draw samples G groups with replacement. Let w be the draw multiplicity of a profile's group. For any ratio of sums, the draw is Σ wᵢ numeratorᵢ / Σ wᵢ denominatorᵢ. The same weights apply to both models, every policy and both sides of each contrast. A group spanning an age boundary keeps a shared multiplicity across both sides. Subtract within a draw before taking percentiles.

The central 2.5th and 97.5th percentiles describe variability conditional on the saved out-of-fold predictions. They omit uncertainty from training, model selection, dependence due to overlapping training sets and possible errors in inferred grouping. They are pointwise exploratory intervals. No simultaneous coverage, significance tests or fairness certification are claimed.

The following reporting choices are pragmatic safeguards for this exercise. They do not guarantee adequate power.

| Status | Interpretation |
|---|---|
| undefined | At least one required denominator is zero |
| sparse | Either side has fewer than 10 contributing profiles or 5 distinct contributing groups |
| few_valid | Fewer than 95% of draws have defined estimates |
| constant | The valid bootstrap distribution has negligible spread, including zero observed errors |
| reported | Both percentile limits are shown |

Status rules apply in table order. Finite point estimates remain in private reports even when intervals are withheld. An open circle denotes an estimate without an interval. Treat a sparse or constant result as limited evidence. A gap close to zero on this small cohort cannot establish equivalence.

## Reading the files

- overall.csv reproduces the ten policy totals and supplies a baseline check.
- counts.csv gives the outcome decomposition for each model, policy and subgroup.
- estimates.csv is a long table. Filter comparison to rate, level_minus_rest or gb_minus_lr. Each row gives the estimate, metric-specific denominator, contributing group count, comparator support, valid draws, status and any interval limits. Reference support is zero for a standalone rate.
- metadata.json records inputs, software, seed and checksums. The checksums detect accidental changes relative to the saved metadata.
- figures contains six PNGs. Start with positive outcomes, then compare baseline sensitivity, positive coverage, detection gaps, occupation coverage and intersections.

All reports stay local. Small counts and rare occupations may expose information even without row identifiers. Publish only reviewed summaries with adequate disclosure controls.

## References

- Hardt, Price and Srebro (2016). [Equality of Opportunity in Supervised Learning](https://arxiv.org/abs/1610.02413).
- Jones et al. (2021). [Selective Classification Can Magnify Disparities Across Groups](https://arxiv.org/abs/2010.14134).
