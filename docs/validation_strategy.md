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