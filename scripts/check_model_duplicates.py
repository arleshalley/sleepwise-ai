
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    ROOT / "data" / "processed"
    / "sleep_quality_model_dataset.csv"
)

df = pd.read_csv(DATA_PATH)

print("=" * 60)
print("SLEEPWISE AI - MODEL DUPLICATE INVESTIGATION")
print("=" * 60)

# Count duplicated feature-target rows
duplicate_mask = df.duplicated(keep=False)

print("\nTotal observations:", len(df))
print("Rows belonging to duplicate groups:", duplicate_mask.sum())
print("Duplicate rows after first occurrence:",
      df.duplicated().sum())

# Count unique feature-target combinations
print("Unique feature-target combinations:",
      len(df.drop_duplicates()))

# Check duplicate feature vectors regardless of target
features = df.drop(columns=["Low_Sleep_Quality"])

feature_duplicate_mask = features.duplicated(keep=False)

print("\nDuplicate feature vectors:", feature_duplicate_mask.sum())

# Inspect duplicate groups
duplicates = df.loc[duplicate_mask].sort_values(
    by=list(df.columns)
)

print("\nDuplicate records:")
print(duplicates.to_string(index=False))

# Check whether identical features have conflicting labels
label_counts = (
    df.groupby(list(features.columns), dropna=False)
    ["Low_Sleep_Quality"]
    .nunique()
)

conflicting_groups = label_counts[label_counts > 1]

print("\nFeature groups with conflicting target labels:",
      len(conflicting_groups))

print("\nInvestigation completed.")
