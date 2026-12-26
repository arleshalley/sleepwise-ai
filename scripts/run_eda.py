
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

# ==================================================
# SLEEPWISE AI - EXPLORATORY DATA ANALYSIS
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed"
FIGURE_DIR = ROOT / "reports" / "figures"
TABLE_DIR = ROOT / "reports" / "tables"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)
TABLE_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "Low_Sleep_Quality"

original = pd.read_csv(
    DATA_DIR / "sleep_quality_model_dataset.csv"
)

unique = pd.read_csv(
    DATA_DIR / "sleep_quality_unique_dataset.csv"
)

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

CATEGORICAL_FEATURES = [
    "Gender",
    "Occupation",
    "BMI Category"
]

TARGET_LABELS = {
    0: "Higher reported quality",
    1: "Lower reported quality"
}

sns.set_theme(style="whitegrid", context="notebook")

print("=" * 65)
print("SLEEPWISE AI - EXPLORATORY DATA ANALYSIS")
print("=" * 65)


def save_figure(filename):
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()
    print("Saved:", filename)


# --------------------------------------------------
# 1. Comparative target distribution
# --------------------------------------------------

print("\n[1] TARGET DISTRIBUTION")

target_comparison = pd.DataFrame({
    "Original": original[TARGET].value_counts(
        normalize=True
    ) * 100,
    "Unique": unique[TARGET].value_counts(
        normalize=True
    ) * 100
}).sort_index()

target_comparison.index = (
    target_comparison.index.map(TARGET_LABELS)
)

print(target_comparison.round(2))

target_comparison.to_csv(
    TABLE_DIR / "target_comparison.csv"
)

target_comparison.plot(
    kind="bar",
    figsize=(9, 5)
)

plt.title("Class Distribution: Original vs Unique")
plt.ylabel("Percentage (%)")
plt.xlabel("")
plt.xticks(rotation=0)

save_figure("01_target_distribution.png")


# --------------------------------------------------
# 2. Comparative numerical distributions
# --------------------------------------------------

print("\n[2] NUMERICAL DISTRIBUTIONS")

combined = pd.concat([
    original.assign(Dataset="Original"),
    unique.assign(Dataset="Unique")
], ignore_index=True)

for feature in NUMERICAL_FEATURES:

    plt.figure(figsize=(9, 5))

    sns.histplot(
        data=combined,
        x=feature,
        hue="Dataset",
        stat="probability",
        common_norm=False,
        element="step",
        fill=False
    )

    plt.title(f"Distribution of {feature}")
    plt.ylabel("Proportion")

    safe_name = feature.lower().replace(" ", "_")

    save_figure(
        f"02_distribution_{safe_name}.png"
    )


# --------------------------------------------------
# 3. Numerical features by target class
# --------------------------------------------------

print("\n[3] FEATURE DISTRIBUTIONS BY CLASS")

plot_df = unique.copy()

plot_df["Sleep Quality Class"] = (
    plot_df[TARGET].map(TARGET_LABELS)
)

for feature in NUMERICAL_FEATURES:

    plt.figure(figsize=(8, 5))

    sns.boxplot(
        data=plot_df,
        x="Sleep Quality Class",
        y=feature,
        order=[
            "Higher reported quality",
            "Lower reported quality"
        ]
    )

    sns.stripplot(
        data=plot_df,
        x="Sleep Quality Class",
        y=feature,
        order=[
            "Higher reported quality",
            "Lower reported quality"
        ],
        alpha=0.4,
        size=3
    )

    plt.title(f"{feature} by Sleep Quality Class")
    plt.xlabel("")

    safe_name = feature.lower().replace(" ", "_")

    save_figure(
        f"03_boxplot_{safe_name}.png"
    )


# --------------------------------------------------
# 4. Correlation matrices
# --------------------------------------------------

print("\n[4] CORRELATION ANALYSIS")

correlation_columns = NUMERICAL_FEATURES + [TARGET]

for dataset_name, dataset in [
    ("original", original),
    ("unique", unique)
]:

    for method in ["pearson", "spearman"]:

        correlation = dataset[
            correlation_columns
        ].corr(method=method)

        correlation.to_csv(
            TABLE_DIR /
            f"{dataset_name}_{method}_correlation.csv"
        )

        plt.figure(figsize=(12, 9))

        sns.heatmap(
            correlation,
            annot=True,
            fmt=".2f",
            cmap="coolwarm",
            center=0,
            vmin=-1,
            vmax=1,
            square=True
        )

        plt.title(
            f"{method.title()} Correlation: "
            f"{dataset_name.title()} Dataset"
        )

        save_figure(
            f"04_{dataset_name}_{method}_correlation.png"
        )


# --------------------------------------------------
# 5. Feature-target correlation comparison
# --------------------------------------------------

print("\n[5] FEATURE-TARGET CORRELATIONS")

feature_correlation = pd.DataFrame({
    "Original Pearson": original[
        correlation_columns
    ].corr()[TARGET].drop(TARGET),

    "Unique Pearson": unique[
        correlation_columns
    ].corr()[TARGET].drop(TARGET),

    "Original Spearman": original[
        correlation_columns
    ].corr(method="spearman")[TARGET].drop(TARGET),

    "Unique Spearman": unique[
        correlation_columns
    ].corr(method="spearman")[TARGET].drop(TARGET)
})

feature_correlation = feature_correlation.loc[
    feature_correlation["Unique Pearson"]
    .abs()
    .sort_values(ascending=False)
    .index
]

print(feature_correlation.round(3).to_string())

feature_correlation.to_csv(
    TABLE_DIR / "feature_target_correlations.csv"
)

feature_correlation[
    ["Original Pearson", "Unique Pearson"]
].plot(
    kind="barh",
    figsize=(10, 7)
)

plt.axvline(0, color="black", linewidth=0.8)
plt.title("Feature-Target Correlation Comparison")
plt.xlabel("Pearson correlation")

save_figure("05_feature_target_correlations.png")


# --------------------------------------------------
# 6. Categorical feature analysis
# --------------------------------------------------

print("\n[6] CATEGORICAL FEATURE ANALYSIS")

for feature in CATEGORICAL_FEATURES:

    summary = unique.groupby(
        feature,
        observed=True
    )[TARGET].agg(
        Count="size",
        Lower_Quality_Count="sum",
        Lower_Quality_Proportion="mean"
    )

    summary["Lower_Quality_Percentage"] = (
        summary["Lower_Quality_Proportion"] * 100
    )

    summary = summary.sort_values(
        "Lower_Quality_Percentage",
        ascending=False
    )

    print(f"\n{feature}:")
    print(summary.round(3).to_string())

    safe_name = feature.lower().replace(" ", "_")

    summary.to_csv(
        TABLE_DIR / f"category_{safe_name}.csv"
    )

    labels = [
        f"{category} (n={int(count)})"
        for category, count in zip(
            summary.index,
            summary["Count"]
        )
    ]

    plt.figure(figsize=(10, 6))

    plt.barh(
        labels,
        summary["Lower_Quality_Percentage"]
    )

    plt.xlim(0, 100)
    plt.xlabel("Lower reported quality (%)")
    plt.title(f"Sleep Quality by {feature}")
    plt.gca().invert_yaxis()

    save_figure(
        f"06_category_{safe_name}.png"
    )


# --------------------------------------------------
# 7. Strong predictor correlations
# --------------------------------------------------

print("\n[7] POTENTIAL MULTICOLLINEARITY")

corr = unique[NUMERICAL_FEATURES].corr()

strong_pairs = []

for i, feature_a in enumerate(corr.columns):

    for feature_b in corr.columns[i + 1:]:

        value = corr.loc[feature_a, feature_b]

        if abs(value) >= 0.80:

            strong_pairs.append({
                "Feature A": feature_a,
                "Feature B": feature_b,
                "Pearson Correlation": value
            })

strong_df = pd.DataFrame(
    strong_pairs,
    columns=[
        "Feature A",
        "Feature B",
        "Pearson Correlation"
    ]
)

if strong_df.empty:
    print("No predictor pairs with |r| >= 0.80.")
else:
    print(strong_df.round(3).to_string(index=False))

strong_df.to_csv(
    TABLE_DIR / "strong_predictor_correlations.csv",
    index=False
)


# --------------------------------------------------
# 8. Descriptive statistics
# --------------------------------------------------

original[NUMERICAL_FEATURES].describe().T.to_csv(
    TABLE_DIR / "original_descriptive_statistics.csv"
)

unique[NUMERICAL_FEATURES].describe().T.to_csv(
    TABLE_DIR / "unique_descriptive_statistics.csv"
)

print("\n" + "=" * 65)
print("EXPLORATORY DATA ANALYSIS COMPLETED")
print("=" * 65)

print("\nFigures:", FIGURE_DIR)
print("Tables:", TABLE_DIR)
