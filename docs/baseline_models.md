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

Pending local execution and empirical review.

No performance values are assumed or fabricated.

## 12. Limitations

The dataset contains substantial exact and near-duplicate structure, uncertain provenance, and potentially synthetic labeling relationships.

The complete dataset has already informed exploratory analysis and feature-set design.

Internal cross-validation therefore represents exploratory benchmarking rather than independent confirmatory validation.

Baseline comparisons are not used to claim unbiased performance for a subsequently selected best model.

Nested cross-validation and independent external validation are required for stronger evaluation.

SLEEPWISE AI is an educational machine-learning research demonstration. It is not a clinically validated diagnostic system or a substitute for medical assessment.