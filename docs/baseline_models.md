# SLEEPWISE AI — Baseline Machine Learning Experiments

## 1. Objective

Establish reproducible machine-learning benchmarks for binary classification of reported adult sleep quality.

The primary methodological objective is to investigate how predictive performance changes across conventional, deduplicated, exact group-aware, and near-duplicate group-aware validation protocols.

## 2. Target Definition

The binary target is `Low_Sleep_Quality`.

- Class 0: Reported sleep quality score of 7 or higher.
- Class 1: Reported sleep quality score of 6 or lower.

This threshold is an operational research definition and is not a clinically validated diagnostic cutoff.

## 3. Baseline Model Configurations

| Model | Algorithm | Feature Set |
|---|---|---|
| M0 | Dummy Classifier | Prior probability |
| M1 | Logistic Regression | Sleep Duration |
| M2 | Logistic Regression | Stress Level |
| M3 | Logistic Regression | Minimal |
| M4 | Logistic Regression | Full |
| M5 | Logistic Regression | Reduced |
| M6 | Decision Tree | Full |

Logistic Regression uses the LBFGS solver, default L2 regularization, C = 1.0, and a maximum of 2,000 iterations.

The Decision Tree uses Gini impurity, a maximum depth of three, and a minimum of five observations per leaf.

No hyperparameter optimization is performed during the baseline phase.

## 4. Validation Protocols

- Experiment A: Naive stratified cross-validation on 374 observations.
- Experiment B: Stratified cross-validation on 109 unique profiles.
- Experiment C: Exact group-aware cross-validation on 374 observations.
- Experiment D: Near-duplicate group-aware cross-validation on 109 unique profiles.

Each protocol uses five outer validation folds and random seed 42.

Fold assignments are shared across model configurations within each protocol.

Experiment D is emphasized as the primary robustness benchmark.

## 5. Leakage Prevention

All estimators are instantiated as Scikit-learn pipelines.

Imputation, numerical scaling, categorical encoding, and estimator fitting occur exclusively within training partitions.

Group identifiers and target-derived columns are excluded from predictors.

The evaluation engine verifies row separation, group separation, probability validity, and complete out-of-fold prediction coverage.

Exact predictor overlap is measured separately for each model configuration.

Reduced-feature overlap may represent legitimate shared predictor values and does not independently establish leakage.

## 6. Evaluation Metrics

The following metrics are calculated:

- Accuracy
- Balanced accuracy
- Precision
- Recall
- Specificity
- F1-score
- ROC-AUC
- Average Precision
- Brier score
- Log Loss

The classification threshold is fixed at 0.5.

ROC-AUC is the primary discrimination metric.

Both fold-level mean and standard deviation and pooled out-of-fold metrics are reported.

Fold standard deviations are descriptive variability measures, not independent-sample confidence intervals.

Average Precision is reported explicitly rather than being treated as identical to trapezoidal PR-AUC.

## 7. Experimental Design

The planned baseline evaluation consists of:

- Seven model configurations.
- Four validation protocols.
- Twenty-eight model-protocol combinations.
- Five validation folds per combination.
- One hundred forty model fits.
- Six thousand seven hundred sixty-two out-of-fold predictions.

## 8. Performance Comparisons

The primary comparisons are:

- Experiment A versus Experiment C: effect of preventing exact full-profile overlap while retaining the original records.
- Experiment B versus Experiment D: sensitivity to near-duplicate grouping on the same unique-profile dataset.
- Experiment A versus Experiment D: descriptive comparison between conventional and more conservative validation designs.

Performance differences cannot automatically be attributed exclusively to data leakage because some protocols differ in observation weighting and dataset composition.

## 9. Generated Artifacts

Aggregate performance reports are stored in `reports/baselines/`.

Generated figures include:

1. ROC-AUC comparison across validation protocols.
2. Pooled ROC curves.
3. Pooled precision-recall curves.
4. Reduced Logistic Regression confusion matrix.
5. Brier score comparison.
6. Validation performance differences.

Row-level out-of-fold predictions are retained locally.

## 10. Reproduction

Run the following commands from the project root:

```bash
python scripts/train_baselines.py
python scripts/visualize_baselines.py
python -m pytest -v
```

## 11. Results

### 11.1. Near-Duplicate Grouped Validation

The following pooled out-of-fold results were obtained under Experiment D, using 109 unique predictor profiles.

| Model | ROC-AUC | Average Precision |
|---|---:|---:|
| Dummy Classifier | 0.481 | 0.322 |
| Sleep-only Logistic Regression | 0.978 | 0.958 |
| Stress-only Logistic Regression | 0.969 | 0.942 |
| Minimal Logistic Regression | 0.990 | 0.975 |
| Full Logistic Regression | 0.971 | 0.934 |
| Reduced Logistic Regression | 0.971 | 0.935 |
| Decision Tree | 0.968 | 0.952 |

### 11.2. Model Parsimony

The minimal Logistic Regression model, using only Sleep Duration and Stress Level, achieved the highest observed pooled ROC-AUC and Average Precision among the evaluated baseline configurations.

It also demonstrated the lowest observed Brier score, approximately 0.032, compared with approximately 0.078 for the full Logistic Regression model.

These findings suggest that additional predictors may not provide incremental predictive value under the current evaluation framework.

However, the observed differences do not establish statistically significant superiority.

### 11.3. Validation Robustness

The minimal Logistic Regression model exhibited the smallest observed pooled ROC-AUC reduction between naive and near-duplicate grouped validation.

This suggests relatively low sensitivity to the evaluated changes in validation protocol and observation weighting.

However, near-duplicate grouping was defined using the full predictor space. Feature-specific predictor overlap may remain present for reduced and minimal models.

Additional feature-specific group-aware validation is therefore required.

### 11.4. Reference Model Classification Performance

The predefined reduced Logistic Regression reference model produced the following pooled confusion matrix under Experiment D:

- True negatives: 70
- False positives: 3
- False negatives: 4
- True positives: 32

Derived classification metrics:

- Accuracy: 93.58%
- Sensitivity: 88.89%
- Specificity: 95.89%
- Precision: 91.43%
- Balanced accuracy: 92.39%
- F1-score: 90.14%

These metrics describe classification of operational dataset labels rather than clinical diagnostic performance.

### 11.5. Potential Shortcut Learning

The exceptionally high discrimination achieved by single-feature and two-feature models raises the possibility that Sleep Duration and Stress Level are closely coupled to the dataset's underlying labeling mechanism.

This observation is consistent with the large standardized effect sizes identified during exploratory analysis.

The underlying data-generation process remains unverified.

Further feature ablation, coefficient stability analysis, feature-specific grouped validation, and decision-rule investigation are required.

### 11.6. Interpretation

The minimal Logistic Regression model is retained as a leading exploratory baseline candidate.

No final model selection has been performed.

The results represent internal exploratory benchmarking and must not be interpreted as evidence of clinical diagnostic validity or real-world generalization.

Numerical ROC-AUC and Average Precision values in this section are rounded to three decimal places. Brier scores are approximate chart-derived values pending verification against the numerical experiment reports.

## 12. Final Numerical Verification and Residual Feature Overlap

### 12.1. Automated Testing

All 51 automated tests passed successfully under Python 3.14.0 and pytest 9.2.0, with a total execution time of 2.84 seconds.

The aggregate experiment reports contain 28 model-protocol combinations and 6,762 pooled out-of-fold observations, consistent with the planned seven baseline models, four validation protocols, and five-fold evaluation design.

### 12.2. Minimal Logistic Regression Performance

Under near-duplicate grouped validation, the minimal Logistic Regression model achieved:

| Metric | Result |
|---|---:|
| Accuracy | 0.9633 |
| Balanced Accuracy | 0.9656 |
| Precision | 0.9211 |
| Recall | 0.9722 |
| Specificity | 0.9589 |
| F1-score | 0.9459 |
| Pooled ROC-AUC | 0.9895 |
| Mean Fold ROC-AUC | 0.9908 |
| Fold ROC-AUC Standard Deviation | 0.0205 |
| Average Precision | 0.9754 |
| Brier Score | 0.0317 |
| Log Loss | 0.1227 |
| Brier Skill Score | 0.8569 |

The pooled confusion matrix consisted of 70 true negatives, 3 false positives, 1 false negative, and 35 true positives.

The minimal model achieved 105 correct classifications among 109 unique profiles.

### 12.3. Residual Feature-Specific Overlap

Despite full-feature near-duplicate grouped validation, identical predictor combinations remained present across training and validation folds for some reduced-input models.

| Model | Exposed Validation Profiles |
|---|---:|
| Stress-only Logistic Regression | 100.00% |
| Sleep-only Logistic Regression | 91.74% |
| Minimal Logistic Regression | 54.13% |
| Full Logistic Regression | 0.00% |
| Reduced Logistic Regression | 0.00% |
| Decision Tree | 0.00% |

For the minimal model, 59 of 109 validation profiles shared an identical selected-feature combination with their corresponding training fold.

Identical predictor values do not necessarily establish data leakage. However, given the dataset's uncertain provenance and substantial redundancy, feature-specific group-aware validation is required to investigate performance on unseen predictor combinations.

### 12.4. Fold-Level Versus Pooled Discrimination

The Sleep-only Logistic Regression model achieved the highest mean fold ROC-AUC of 0.9960, with a standard deviation of 0.0066.

The minimal Logistic Regression model achieved the highest pooled ROC-AUC of 0.9895.

Both metrics will be retained in subsequent experiments because they characterize different aspects of cross-validation performance.

### 12.5. Model Selection Status

Minimal Logistic Regression remains the leading exploratory baseline candidate based on its pooled discrimination, classification performance, probability prediction error, and model parsimony.

Final model selection is deferred until feature-specific grouped validation, feature ablation, shortcut-learning investigation, probability calibration assessment, and advanced model benchmarking have been completed.

These results do not establish clinical validity, causal relationships, or external generalizability.

## 13. Limitations

The dataset contains substantial exact and near-duplicate structure, uncertain provenance, and potentially synthetic labeling relationships.

The complete dataset has already informed exploratory analysis and feature-set design.

Internal cross-validation therefore represents exploratory benchmarking rather than independent confirmatory validation.

Baseline comparisons are not used to claim unbiased performance for a subsequently selected best model.

Nested cross-validation and independent external validation are required for stronger evaluation.

SLEEPWISE AI is an educational machine-learning research demonstration. It is not a clinically validated diagnostic system or a substitute for medical assessment.