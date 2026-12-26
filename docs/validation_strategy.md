# SLEEPWISE AI — Validation Strategy

## Objective

Establish a reproducible evaluation framework that investigates the influence of duplicate observations, near-duplicate profiles, feature redundancy, and model-selection bias on predictive performance.

## Dataset Characteristics

- Original modeling observations: 374
- Unique full predictor profiles: 109
- Redundant observations: 265
- Feature-level redundancy: 70.86%
- Unique higher-quality profiles: 73
- Unique lower-quality profiles: 36

## Experimental Protocols

### Experiment A — Naive Validation

Five-fold stratified cross-validation using the original 374 observations.

This protocol is included as a methodological comparison and may produce optimistic performance estimates due to duplicate-related overlap.

### Experiment B — Deduplicated Validation

Five-fold stratified cross-validation using 109 unique full predictor profiles.

This is the primary exploratory benchmark.

### Experiment C — Exact Group-Aware Validation

Stratified Group K-Fold cross-validation using the original dataset.

Identical full predictor profiles must remain in the same partition.

### Experiment D — Near-Duplicate Group-Aware Validation

Stratified Group K-Fold cross-validation using the deduplicated dataset.

Groups are constructed through tolerance-based numerical similarity, exact categorical matching, and connected-component analysis.

Grouping thresholds are experimental and are not clinically validated equivalence criteria.

## Leakage Diagnostics

Each experimental protocol is evaluated across five feature configurations.

The following diagnostics are recorded:

- Shared predictor profiles.
- Exposed validation observations.
- Validation exposure percentage.
- Class distribution.
- Group separation.
- Fold reproducibility.

Identical reduced predictor vectors may represent legitimate shared characteristics and do not independently establish leakage.

## Model Selection

Nested cross-validation is planned for model and hyperparameter selection.

The provisional configuration uses five outer folds and three inner folds, subject to group feasibility.

Preprocessing is fitted exclusively within training partitions.

## Evaluation Metrics

- ROC-AUC
- Balanced accuracy
- Precision
- Recall
- F1-score
- Brier score
- Confusion matrix

Performance variability across folds will also be reported.

## Limitations

The dataset has already informed exploratory analysis and feature-set design.

Therefore, internal cross-validation cannot be considered independent confirmatory validation.

Near-duplicate grouping may not fully capture synthetic generation templates or other forms of statistical dependence.

External validation using an independently collected and clinically appropriate dataset is required before any clinical application.

SLEEPWISE AI is an educational machine-learning research demonstration, not a validated clinical diagnostic system.

## Empirical Validation Audit Results

### Dataset Redundancy

The original dataset contains 374 observations, of which only 109 represent unique full predictor profiles.

Tolerance-based near-duplicate analysis identified 51 connected groups at the predefined threshold of 1.0.

At this threshold:

- 74 profiles belong to multi-profile groups.
- 35 profiles are singletons.
- The largest connected group contains 10 profiles.
- No mixed-target groups were identified.
- 34 groups contain higher-quality profiles.
- 17 groups contain lower-quality profiles.

These findings suggest substantial structural redundancy but do not establish the dataset's generation mechanism.

### Validation Exposure Results

| Feature Set | Naive | Deduplicated | Exact Grouped | Near Grouped |
|---|---:|---:|---:|---:|
| Full | 90.107% | 0% | 0% | 0% |
| Reduced | 90.107% | 0% | 0% | 0% |
| No Occupation | 90.374% | 5.505% | 1.872% | 1.835% |
| No Sleep/Stress | 92.246% | 47.706% | 63.636% | 0% |
| Minimal | 97.059% | 76.147% | 83.422% | 54.128% |

Conventional stratified cross-validation resulted in 337 of 374 validation observations sharing identical full predictor profiles with training observations.

This indicates a substantial risk of optimistic evaluation but does not quantify actual predictive performance inflation.

### Updated Evaluation Hierarchy

- Experiment A: Methodological comparison for potential evaluation optimism.
- Experiment B: Conventional deduplicated benchmark.
- Experiment C: Assessment of repeated-profile weighting.
- Experiment D: Primary near-duplicate robustness benchmark.
- Experiment E: Planned feature-specific grouping sensitivity analysis.

The predefined near-duplicate threshold of 1.0 is retained.

All four existing experimental protocols successfully generated five outer validation folds containing both target classes.

Inner grouped cross-validation feasibility remains to be verified.

### Software Verification

All 24 automated tests passed.

The development environment uses Python 3.14.0, Pandas 3.1.2, NumPy 2.5.5, and Scikit-learn 1.10.0.

### Research Limitations

Near-duplicate groups are experimental similarity groups, not verified participant identities or independent sampling units.

Identical reduced predictor vectors do not necessarily establish data leakage.

The dataset's provenance, representativeness, and clinical validity remain insufficiently established.

All subsequent predictive performance estimates must be interpreted as internal exploratory benchmarks rather than evidence of clinical diagnostic validity.