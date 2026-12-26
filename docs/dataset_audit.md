# SLEEPWISE AI — Dataset Audit

## Dataset Overview

- Dataset: Sleep Health and Lifestyle Dataset
- Original observations: 374
- Original variables: 13
- Modeling predictors: 11
- Target: Binary reported sleep quality
- Intended use: Educational machine-learning benchmark
- Dataset provenance: Reported as synthetic; real-world clinical provenance has not been independently established.

## Target Definition

- Class 0: Reported sleep quality score ≥ 7
- Class 1: Reported sleep quality score ≤ 6

This operational threshold is not a clinically validated diagnostic criterion.

## Data Preparation

- Removed Person ID from the predictor set.
- Excluded Sleep Disorder from the primary model.
- Standardized Normal Weight to Normal in BMI Category.
- Separated blood pressure into systolic and diastolic measurements.
- Confirmed no missing values in the selected modeling variables.

## Duplicate Investigation

The processed dataset contains:

- 374 total observations.
- 345 observations belonging to duplicate groups.
- 265 redundant observations.
- 109 unique feature-target combinations.
- Zero identical feature groups with conflicting binary target labels.

Approximately 70.86% of the observations are redundant at the selected feature level.

## Evaluation Strategy

Four experimental configurations are planned:

1. Conventional random stratified validation.
2. Deduplicated dataset validation.
3. Group-aware validation of the original dataset.
4. Sensitivity analysis using groups of near-identical profiles.

The conventional random split is retained only as a methodological comparison. Deduplicated and group-aware evaluation will be used to investigate generalization more rigorously.

## Limitations

- Small number of distinct predictor profiles.
- High feature-level redundancy.
- Potential dependence between near-identical profiles.
- Limited age representation (27–59 years).
- Moderate class imbalance in the original dataset.
- Unresolved clinical validity of the sleep-quality measure.
- Absence of smartphone screen-exposure variables.
- No independent external clinical validation.

Model performance must not be interpreted as evidence of clinical diagnostic accuracy or causal relationships.

SLEEPWISE AI is intended for research demonstration and educational purposes only.