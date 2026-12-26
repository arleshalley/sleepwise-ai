# SLEEPWISE AI

### An Explainable Machine Learning System
### for Adult Sleep Health Assessment

## Overview

SLEEPWISE AI is a healthcare-focused machine
learning project designed to explore behavioral
patterns associated with adult sleep quality.

The project combines data science, supervised
machine learning, explainable AI, and Apple
Core ML integration.

## Objectives

- Analyze sleep health and lifestyle data.
- Develop machine learning classification models.
- Compare model performance.
- Explain model predictions using SHAP.
- Build an interactive healthcare application.
- Explore on-device inference using Apple Core ML.

## Technology Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- SHAP
- Streamlit
- Core ML
- SwiftUI

## Project Status

### Day 7 — Feature Ablation and Shortcut Investigation

- Evaluated seven logistic regression feature configurations.
- Implemented feature-specific exact and near-input grouping.
- Completed 16 of 21 validation experiments.
- Investigated coefficient stability and classification errors.
- Identified strong low-dimensional predictive structure.
- Achieved 0.9895 pooled ROC-AUC using two predictors
  on common reference folds.
- Achieved 0.9960 ROC-AUC under exact-input grouped
  validation.
- Generated six research visualizations.
- Passed all 66 automated tests.

See [Feature Ablation Report](docs/feature_ablation.md).

Results are exploratory and do not establish clinical validity.

## Disclaimer

This project is intended for educational and
research purposes.

It is not a medical diagnostic tool and does
not replace professional medical assessment.

## Author

Arles

## Baseline Machine Learning Evaluation

SLEEPWISE AI implements a reproducible baseline evaluation framework using Dummy Classification, Logistic Regression, and shallow Decision Trees.

The framework compares seven fixed model configurations across four cross-validation protocols, including exact and near-duplicate group-aware validation.

### Preliminary Baseline Results

Under near-duplicate grouped cross-validation, the two-feature Logistic Regression baseline achieved a pooled ROC-AUC of 0.990 and Average Precision of 0.975.

The minimal model uses Sleep Duration and Stress Level and demonstrated stronger observed discrimination and lower probability prediction error than the evaluated full-feature baseline.

These findings motivate further investigation of model parsimony, feature redundancy, potential shortcut learning, and feature-specific validation robustness.

![Baseline ROC-AUC Comparison](reports/baselines/figures/01_auc_comparison.png)

![Near-Grouped ROC Curves](reports/baselines/figures/02_roc_curves_near_grouped.png)

All results represent exploratory internal validation on a small dataset with uncertain provenance. SLEEPWISE AI is not a clinically validated diagnostic system.

### Evaluation Architecture

- Leakage-aware Scikit-learn preprocessing pipelines
- Reusable model factory
- Stratified and group-aware cross-validation
- Out-of-fold probability predictions
- Ten classification and probability evaluation metrics
- Predictor-profile overlap diagnostics
- Automated software tests

### Run Baseline Experiments

```bash
python scripts/train_baselines.py
python scripts/visualize_baselines.py
python -m pytest -v
```

### Research Methodology

The project investigates how dataset redundancy and validation design influence apparent machine-learning performance.

Predictive performance is interpreted as an internal exploratory benchmark, not evidence of clinical diagnostic validity.

See `docs/baseline_models.md` and `docs/validation_strategy.md` for methodological details.

## Model Robustness and Shortcut Learning

SLEEPWISE AI extends conventional machine-learning evaluation with an investigation of feature redundancy, model parsimony, coefficient stability, and potential shortcut learning.

Seven Logistic Regression feature configurations are evaluated using common near-duplicate grouped validation and additional model-specific exact and near-duplicate grouping constraints.

The experimental framework explicitly detects infeasible validation configurations rather than relaxing grouping constraints to obtain favorable results.

### Reproduce Day 7 Experiments

```bash
python scripts/run_ablation.py
python scripts/analyze_shortcuts.py
python scripts/visualize_ablation.py
python -m pytest -v
```

See `docs/feature_ablation.md` for the complete experimental methodology.

All model results represent exploratory internal benchmarking and do not establish clinical validity or external generalizability.
