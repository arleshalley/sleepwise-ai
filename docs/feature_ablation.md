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

## Feature Ablation, Coefficient Stability and Shortcut Investigation

### Objective

Investigate whether predictive performance is distributed across multiple lifestyle and physiological variables or concentrated in a small subset of dominant predictors. Evaluate coefficient stability, input-profile exposure, and generalization under progressively stricter grouping constraints.

### Experimental Design

Seven logistic regression feature configurations were investigated using 109 deduplicated profiles.

Three validation protocols were implemented:

- Protocol D: common reference near-duplicate grouped validation.
- Protocol E: reference groups merged according to identical selected model inputs.
- Protocol F: reference groups merged according to near-identical selected model inputs.

Sixteen of 21 planned experiment configurations were successfully evaluated. Five configurations were flagged as infeasible under the requested validation conditions. Infeasible experiments were not assigned artificial performance scores.

### Primary Results

The two-feature minimal logistic regression model, using sleep duration and stress level, achieved the strongest pooled discrimination on the common reference folds:

- ROC-AUC: 0.9895
- Accuracy: 0.9633
- Recall: 0.9722
- Specificity: 0.9589
- F1 score: 0.9459
- Brier score: 0.0317

Removing both sleep duration and stress level from the full feature configuration reduced ROC-AUC from 0.9707 to 0.7040.

Under exact-input grouped validation, the minimal model retained strong discrimination, achieving ROC-AUC of 0.9960 with zero exact-input overlap between training and validation partitions.

Near-input grouped validation was infeasible for the minimal configuration because similarity chaining produced a single connected component.

### Coefficient Stability

The minimal model demonstrated consistent coefficient directions across all five reference validation folds.

- Sleep duration: mean standardized coefficient −2.1755, SD 0.1030.
- Stress level: mean standardized coefficient +1.9332, SD 0.1598.
- Both predictors demonstrated 100% sign consistency.

These coefficients describe model associations and should not be interpreted as causal or clinical effect estimates.

### Shortcut Investigation

The minimal feature configuration contained 51 distinct input combinations, including three combinations associated with conflicting target labels.

An in-sample majority-label lookup achieved 97.25% accuracy using only sleep duration and stress level.

This unusually strong two-feature relationship, together with substantial redundancy in the original dataset, raises concerns about shortcut learning, dataset construction, and external generalizability.

However, these findings do not establish the dataset's generation mechanism or confirm synthetic provenance.

### Engineering Verification

All 66 automated tests passed, including tests covering:

- Duplicate-aware validation.
- Feature-specific grouping.
- Connected-component chaining.
- Grouping feasibility.
- Target-independent grouping.
- Preprocessing isolation.
- Out-of-fold prediction integrity.
- Evaluation metrics.
- Coefficient stability.
- Logistic regression equation reconstruction.

Six research visualizations and associated numerical reports were generated.

### Conclusion

The minimal logistic regression model is retained as the provisional benchmark for subsequent model development.

The dataset demonstrates a strong, low-dimensional predictive structure that warrants caution when interpreting near-perfect classification results.

SLEEPWISE AI remains an educational machine learning and wellness research prototype. The current dataset does not establish clinical validity, real-world effectiveness, or diagnostic capability. Independent evaluation using appropriately sourced real-world data is required before considering medical applications.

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