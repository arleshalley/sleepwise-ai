
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed"

INPUT_PATH = DATA_DIR / "sleep_quality_model_dataset.csv"

OUTPUT_PATH = DATA_DIR / "sleep_quality_unique_dataset.csv"

GROUPED_PATH = DATA_DIR / "sleep_quality_grouped_dataset.csv"

TARGET = "Low_Sleep_Quality"

print("=" * 65)
print("SLEEPWISE AI - DATASET DEDUPLICATION")
print("=" * 65)

# 1. Load prepared dataset
df = pd.read_csv(INPUT_PATH)

features = [
    column for column in df.columns
    if column != TARGET
]

print("\nOriginal shape:", df.shape)

# 2. Validate target consistency
label_counts = (
    df.groupby(features, dropna=False)[TARGET]
    .nunique()
)

conflicting_groups = label_counts[label_counts > 1]

if not conflicting_groups.empty:
    raise ValueError(
        "Identical feature vectors have conflicting labels."
    )

# 3. Assign group identifiers using predictors only
grouped_df = df.copy()

grouped_df["Profile_Group"] = (
    grouped_df.groupby(
        features,
        sort=True,
        dropna=False
    ).ngroup()
)

# 4. Generate unique dataset
unique_df = (
    df.drop_duplicates(subset=features)
    .reset_index(drop=True)
)

# 5. Report results
removed = len(df) - len(unique_df)

print("\n[1] DEDUPLICATION SUMMARY")
print("-" * 65)

print("Original observations:", len(df))
print("Unique profiles:", len(unique_df))
print("Redundant observations:", removed)
print(f"Redundancy percentage: {removed / len(df):.2%}")

print("\n[2] GROUP SUMMARY")
print("-" * 65)

group_sizes = grouped_df["Profile_Group"].value_counts()

print("Total groups:", len(group_sizes))
print("Largest group:", group_sizes.max())
print("Mean group size:", round(group_sizes.mean(), 2))

print("\nGroup size distribution:")
print(group_sizes.value_counts().sort_index())

# 6. Compare class distributions
print("\n[3] TARGET DISTRIBUTION COMPARISON")
print("-" * 65)

comparison = pd.DataFrame({
    "Original Count": df[TARGET].value_counts(),
    "Unique Count": unique_df[TARGET].value_counts(),
    "Original Percentage": (
        df[TARGET].value_counts(normalize=True) * 100
    ).round(2),
    "Unique Percentage": (
        unique_df[TARGET].value_counts(normalize=True) * 100
    ).round(2)
}).sort_index()

print(comparison.to_string())

# 7. Validate
assert not unique_df[features].duplicated().any()
assert unique_df.isna().sum().sum() == 0
assert len(group_sizes) == len(unique_df)
assert set(unique_df[TARGET].unique()) == {0, 1}

# 8. Save datasets
unique_df.to_csv(OUTPUT_PATH, index=False)

grouped_df.to_csv(GROUPED_PATH, index=False)

comparison.to_csv(
    DATA_DIR / "deduplication_summary.csv"
)

print("\n[4] OUTPUT FILES")
print("-" * 65)

print("Unique dataset:", OUTPUT_PATH)
print("Grouped dataset:", GROUPED_PATH)

print("\n" + "=" * 65)
print("DATASET DEDUPLICATION COMPLETED")
print("=" * 65)
