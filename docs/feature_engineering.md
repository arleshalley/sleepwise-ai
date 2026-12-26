# SLEEPWISE AI — Feature Engineering

## Objective

Develop a reproducible preprocessing architecture for binary classification of reported sleep quality using a synthetic benchmark dataset.

## Exploratory Findings

The deduplicated dataset contains 109 distinct predictor profiles, including 73 higher-quality and 36 lower-quality profiles.

The strongest numerical correlations with the binary target were:

- Sleep Duration: Pearson r = -0.793
- Stress Level: Pearson r = 0.790
- Heart Rate: Pearson r = 0.521

Strong predictor correlations were observed between:

- Systolic and Diastolic Blood Pressure: r = 0.968
- Sleep Duration and Stress Level: r = -0.817

These associations do not establish causal relationships or independent clinical risk factors.

## Experimental Feature Sets

Five feature configurations are defined:

1. Full: All 11 eligible predictors.
2. Reduced: Excludes Diastolic BP and Daily Steps.
3. No Occupation: Reduced feature set without Occupation.
4. No Sleep/Stress: Full feature set without Sleep Duration and Stress Level.
5. Minimal: Sleep Duration and Stress Level only.

These configurations support feature ablation and sensitivity analysis.

## Preprocessing

Numerical predictors:

- Median imputation.
- Optional standardization using StandardScaler.

Categorical predictors:

- Most-frequent imputation.
- One-hot encoding.
- Unknown-category handling.

All learned preprocessing transformations are fitted exclusively on training data within a Scikit-learn Pipeline.

## Leakage Prevention

- Exclude identifiers, target scores, sleep-disorder labels, and group metadata from predictors.
- Prevent exact duplicate feature vectors from crossing group-aware validation partitions.
- Fit preprocessing independently within each training fold.
- Conduct feature-set and hyperparameter selection within development folds.
- Treat full-dataset EDA-informed evaluation as exploratory rather than independent confirmatory validation.

## Intended Prediction Context

The system estimates contemporaneous reported sleep-quality class using available demographic, behavioral, and physiological variables.

It is not a validated forecasting model or clinical diagnostic system.

## Limitations

- Synthetic dataset provenance.
- Small number of unique predictor profiles.
- Potential dependence between near-identical profiles.
- Strong predictor correlations.
- Sparse occupation categories.
- Possible synthetic data-generation shortcuts.
- No external clinical validation.

Feature importance and model explanations must not be interpreted as causal effects.