
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    ROOT / "data" / "processed"
    / "sleep_quality_unique_dataset.csv"
)

OUTPUT_DIR = ROOT / "reports" / "tables"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "Low_Sleep_Quality"

NUMERICAL_FEATURES = [
    "Age",
    "Sleep Duration",
    "Physical Activity Level",
    "Stress Level",
    "Systolic_BP",
    "Diastolic_BP",
    "Heart Rate",
    "Daily Steps"
]

df = pd.read_csv(DATA_PATH)

print("=" * 65)
print("SLEEPWISE AI - FEATURE DIAGNOSTICS")
print("=" * 65)


def calculate_vif(data, features):

    results = []

    for feature in features:

        other_features = [
            column for column in features
            if column != feature
        ]

        X = data[other_features]
        y = data[feature]

        model = LinearRegression()
        model.fit(X, y)

        r_squared = model.score(X, y)

        vif = (
            np.inf
            if r_squared >= 1 - 1e-12
            else 1 / (1 - r_squared)
        )

        results.append({
            "Feature": feature,
            "R_Squared": r_squared,
            "VIF": vif
        })

    return pd.DataFrame(results).sort_values(
        "VIF",
        ascending=False
    )


# 1. VIF using all numerical predictors

print("\n[1] FULL NUMERICAL FEATURE SET")

full_vif = calculate_vif(
    df,
    NUMERICAL_FEATURES
)

print(full_vif.round(3).to_string(index=False))

full_vif.to_csv(
    OUTPUT_DIR / "vif_full_features.csv",
    index=False
)


# 2. VIF after removing overlapping predictors

print("\n[2] REDUCED NUMERICAL FEATURE SET")

reduced_features = [
    feature for feature in NUMERICAL_FEATURES
    if feature not in [
        "Diastolic_BP",
        "Daily Steps"
    ]
]

reduced_vif = calculate_vif(
    df,
    reduced_features
)

print(reduced_vif.round(3).to_string(index=False))

reduced_vif.to_csv(
    OUTPUT_DIR / "vif_reduced_features.csv",
    index=False
)


# 3. Compare class-specific feature statistics

print("\n[3] CLASS-SPECIFIC FEATURE STATISTICS")

results = []

for feature in NUMERICAL_FEATURES:

    higher = df.loc[df[TARGET] == 0, feature]
    lower = df.loc[df[TARGET] == 1, feature]

    pooled_variance = (
        (len(higher) - 1) * higher.var()
        + (len(lower) - 1) * lower.var()
    ) / (len(higher) + len(lower) - 2)

    pooled_std = np.sqrt(pooled_variance)

    cohen_d = (
        (lower.mean() - higher.mean()) / pooled_std
        if pooled_std > 0
        else np.nan
    )

    results.append({
        "Feature": feature,
        "Higher_Quality_Mean": higher.mean(),
        "Lower_Quality_Mean": lower.mean(),
        "Mean_Difference": lower.mean() - higher.mean(),
        "Cohen_d": cohen_d
    })

effect_sizes = pd.DataFrame(results)

effect_sizes = effect_sizes.sort_values(
    "Cohen_d",
    key=lambda values: values.abs(),
    ascending=False
)

print(effect_sizes.round(3).to_string(index=False))

effect_sizes.to_csv(
    OUTPUT_DIR / "feature_effect_sizes.csv",
    index=False
)


# 4. Identify sparse categorical levels

print("\n[4] RARE CATEGORICAL LEVELS")

for feature in [
    "Gender",
    "Occupation",
    "BMI Category"
]:

    counts = df[feature].value_counts()

    rare = counts[counts < 5]

    print(f"\n{feature}:")

    if rare.empty:
        print("No categories with fewer than 5 profiles.")
    else:
        print(rare.to_string())


print("\n" + "=" * 65)
print("FEATURE DIAGNOSTICS COMPLETED")
print("=" * 65)
