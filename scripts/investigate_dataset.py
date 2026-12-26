
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    ROOT / "data" / "raw"
    / "Sleep_health_and_lifestyle_dataset.csv"
)

df = pd.read_csv(DATA_PATH)

print("=" * 60)
print("SLEEPWISE AI - DATASET INVESTIGATION")
print("=" * 60)

# 1. Sleep Disorder: inspect actual raw values
print("\n[1] SLEEP DISORDER VALUES")
print("-" * 60)

print("Raw unique values:")
for value in df["Sleep Disorder"].unique():
    print(repr(value))

print("\nValue counts including missing values:")
print(
    df["Sleep Disorder"]
    .value_counts(dropna=False)
    .to_string()
)

# 2. Check whether missing values are truly blank
print("\n[2] BLANK VALUE INVESTIGATION")
print("-" * 60)

print("NaN count:", df["Sleep Disorder"].isna().sum())

print(
    "Empty string count:",
    (df["Sleep Disorder"] == "").sum()
)

print(
    "Whitespace-only count:",
    df["Sleep Disorder"]
    .astype("string")
    .str.strip()
    .eq("")
    .sum()
)

# 3. Target distribution
print("\n[3] BINARY SLEEP QUALITY TARGET")
print("-" * 60)

df["Low_Sleep_Quality"] = (
    df["Quality of Sleep"] <= 6
).astype(int)

target_counts = (
    df["Low_Sleep_Quality"]
    .value_counts()
    .sort_index()
)

target_labels = {
    0: "Higher reported quality (>=7)",
    1: "Lower reported quality (<=6)"
}

for target, count in target_counts.items():
    percentage = count / len(df) * 100

    print(
        f"{target_labels[target]}: "
        f"{count} ({percentage:.2f}%)"
    )

# 4. Duplicate analysis
print("\n[4] DUPLICATE ANALYSIS")
print("-" * 60)

print("Exact duplicate rows:", df.duplicated().sum())

print(
    "Duplicate Person IDs:",
    df["Person ID"].duplicated().sum()
)

# 5. Category analysis
print("\n[5] CATEGORICAL VARIABLES")
print("-" * 60)

for column in [
    "Gender",
    "Occupation",
    "BMI Category",
    "Sleep Disorder"
]:
    print(f"\n{column}:")
    print(
        df[column]
        .value_counts(dropna=False)
        .to_string()
    )

# 6. Quality of sleep by sleep disorder
print("\n[6] SLEEP QUALITY BY SLEEP DISORDER")
print("-" * 60)

print(
    df.groupby("Sleep Disorder", dropna=False)
    ["Quality of Sleep"]
    .agg(["count", "mean", "median", "std"])
    .round(2)
    .to_string()
)

print("\nInvestigation completed.")
