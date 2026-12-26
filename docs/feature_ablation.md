# SLEEPWISE AI — Feature Ablation and Shortcut Learning Investigation

## 1. Objective

Investigate the contribution of individual predictors, coefficient stability, residual predictor overlap, model parsimony, and potential shortcut learning in an adult sleep-quality classification benchmark.

## 2. Motivation

The Day 6 minimal Logistic Regression baseline achieved:

- Pooled ROC-AUC: 0.9895
- Accuracy: 0.9633
- Recall: 0.9722
- F1-score: 0.9459
- Average Precision: 0.9754
- Brier score: 0.0317

Despite full-space near-duplicate grouped validation, 54.13% of the minimal model's validation profiles shared identical selected-feature combinations with training profiles.

This motivates additional investigation before final model selection.

## 3. Feature Configurations

Seven configurations are evaluated:

1. Full — 11 predictors.
2. Reduced — 9 predictors.
3. No Occupation — 8 predictors.
4. No Sleep/Stress — 9 predictors.
5. Minimal — Sleep Duration and Stress Level.
6. Sleep Only.
7. Stress Only.

All configurations use Logistic Regression with fixed regularization.

No hyperparameter optimization is performed.

## 4. Validation Protocols

### Protocol D — Reference Near-Grouped Validation

Uses the existing 51 full-feature near-duplicate groups and common five-fold partitions.

This protocol supports controlled feature-ablation comparisons.

### Protocol E — Exact Selected-Feature Grouping

Preserves existing reference groups and merges profiles with identical selected-feature vectors.

This protocol investigates performance on unseen exact input combinations.

### Protocol F — Near Selected-Feature Grouping

Preserves existing reference groups and merges profiles satisfying the predefined numerical similarity tolerances and categorical matching requirements in the selected predictor space.

This protocol investigates performance on unseen input neighborhoods.

The predefined tolerance multiplier of 1.0 is retained.

## 5. Grouping Feasibility

Grouping methods do not use target labels to establish group membership.

Target labels are used subsequently to assess whether five-fold stratified group-aware validation is feasible.

An experiment is recorded as infeasible if:

- Fewer than five groups exist.
- Fewer than five groups contain either target class.
- Valid group-separated folds containing both classes cannot be generated.

Infeasible configurations are reported explicitly and are not assigned fabricated performance values.

Grouping thresholds are not relaxed based on observed model performance.

## 6. Coefficient Stability

Numerical and categorical coefficients are extracted from models independently fitted on each reference training fold.

Numerical coefficients are also converted to original measurement units using fold-specific standardization parameters.

The following statistics are reported:

- Coefficient mean.
- Coefficient standard deviation.
- Minimum and maximum coefficients.
- Sign consistency.
- Number of folds in which the feature is represented.

Categorical coefficients are interpreted cautiously because the encoding retains all represented categories and the model uses regularization.

The reported associations are not causal effects or clinically validated epidemiological estimates.

## 7. Shortcut Learning Investigation

Potential shortcut relationships are investigated using:

- Single-feature and minimal-feature classification.
- Removal of dominant behavioral predictors.
- Removal of occupational information.
- Identical-input label consistency.
- Feature-specific group-aware validation.
- Shallow Decision Tree rule extraction.
- Descriptive Logistic Regression decision surfaces.

In-sample label consistency is distinguished from held-out predictive performance.

Descriptive models fitted on the complete dataset are not presented as independently evaluated models.

These analyses cannot establish the original data-generation mechanism.

## 8. Error Analysis

Out-of-fold errors are examined using:

- False-positive and false-negative counts.
- Model-specific error rates.
- Pairwise error comparisons.
- Exposed versus unexposed predictor combinations.
- Selected characteristics of misclassified profiles.

Row-level predictions and profile details remain local.

## 9. Mathematical Inference Parity

The minimal Logistic Regression equation is converted from standardized predictors to original measurement units.

Automated tests compare the direct mathematical equation with Scikit-learn logits and predicted probabilities.

This establishes a foundation for future cross-platform inference verification.

## 10. Results

Pending completion of local experiments and empirical review.

All attempted validation configurations, including infeasible configurations, will be documented.

No unverified performance values are assumed.

## 11. Limitations

- Small benchmark dataset.
- Uncertain dataset provenance and clinical validity.
- Substantial exact and near-duplicate structure.
- Potentially synthetic label associations.
- Experimental similarity tolerances.
- Dependence between validation folds.
- Potential model-selection bias following exploratory comparisons.
- Lack of independent clinical validation.

Performance comparisons across different feature-specific grouping protocols are descriptive because partition structures may differ between configurations.

SLEEPWISE AI remains an educational healthcare AI research prototype, not a clinically validated diagnostic system.