
from pathlib import Path
import pandas as pd
import numpy as np

# --------------------------------------------------
# SLEEPWISE AI - DATASET AUDIT
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "Sleep_health_and_lifestyle_dataset.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 65)
print("SLEEPWISE AI - DATASET AUDIT")
print("=" * 65)

# 1. Check dataset availability
if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATA_PATH}\n"
        "Download the CSV and place it in data/raw/."
    )

# 2. Load dataset
df = pd.read_csv(DATA_PATH)

print("\n[1] DATASET OVERVIEW")
print("-" * 65)
print(f"Rows                 : {df.shape[0]}")
print(f"Columns              : {df.shape[1]}")
print(f"Memory usage         : {df.memory_usage(deep=True).sum() / 1024:.2f} KB")

print("\nColumn names:")
for column in df.columns:
    print(f"- {column}")

# 3. Data types
print("\n[2] DATA TYPES")
print("-" * 65)
print(df.dtypes.to_string())

# 4. Missing values
print("\n[3] MISSING VALUES")
print("-" * 65)

missing = pd.DataFrame({
    "Missing Count": df.isnull().sum(),
    "Missing Percentage": (
        df.isnull().mean() * 100
    ).round(2)
})

print(missing.to_string())

# 5. Duplicate analysis
print("\n[4] DUPLICATE ANALYSIS")
print("-" * 65)

print(f"Exact duplicate rows: {df.duplicated().sum()}")

if "Person ID" in df.columns:
    print(
        "Duplicate Person IDs : "
        f"{df['Person ID'].duplicated().sum()}"
    )

# 6. Numerical descriptive statistics
print("\n[5] NUMERICAL DESCRIPTIVE STATISTICS")
print("-" * 65)

print(
    df.describe(include=[np.number])
    .round(2)
    .to_string()
)

# 7. Categorical distributions
print("\n[6] CATEGORICAL DISTRIBUTIONS")
print("-" * 65)

categorical_columns = df.select_dtypes(
    include=["object", "category"]
).columns

for column in categorical_columns:
    print(f"\n{column}:")
    print(
        df[column]
        .value_counts(dropna=False)
        .to_string()
    )

# 8. Target distribution
target = "Quality of Sleep"

if target in df.columns:
    print("\n[7] SLEEP QUALITY DISTRIBUTION")
    print("-" * 65)

    print(
        df[target]
        .value_counts()
        .sort_index()
        .to_string()
    )

    # Operational research target:
    # 1 = Quality of Sleep <= 6
    # 0 = Quality of Sleep >= 7

    binary_target = (
        df[target] <= 6
    ).astype(int)

    print("\nProposed binary target:")
    print("1 = Quality of Sleep <= 6")
    print("0 = Quality of Sleep >= 7")

    print(
        binary_target
        .value_counts()
        .sort_index()
        .rename(index={
            0: "Higher reported quality (>=7)",
            1: "Lower reported quality (<=6)"
        })
        .to_string()
    )

# 9. Potential data quality checks
print("\n[8] BASIC DATA QUALITY CHECKS")
print("-" * 65)

if "Age" in df.columns:
    print(
        "Age outside 18-100:",
        ((df["Age"] < 18) | (df["Age"] > 100)).sum()
    )

if "Sleep Duration" in df.columns:
    print(
        "Sleep duration <= 0:",
        (df["Sleep Duration"] <= 0).sum()
    )

if "Quality of Sleep" in df.columns:
    print(
        "Sleep quality outside 1-10:",
        (
            (df["Quality of Sleep"] < 1)
            | (df["Quality of Sleep"] > 10)
        ).sum()
    )

# 10. Save audit outputs
missing.to_csv(
    OUTPUT_DIR / "missing_value_report.csv"
)

df.describe(include="all").transpose().to_csv(
    OUTPUT_DIR / "descriptive_statistics.csv"
)

print("\n[9] OUTPUT FILES")
print("-" * 65)
print("Saved missing_value_report.csv")
print("Saved descriptive_statistics.csv")

print("\n" + "=" * 65)
print("DATASET AUDIT COMPLETED")
print("=" * 65)
