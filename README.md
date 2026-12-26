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

Day 1 - Development Environment Setup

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