
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

RAW_PATH = (
    ROOT / "data" / "raw"
    / "Sleep_health_and_lifestyle_dataset.csv"
)

OUTPUT_DIR = ROOT / "data" / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_PATH = OUTPUT_DIR / "sleep_quality_model_dataset.csv"

print("=" * 65)
print("SLEEPWISE AI - DATASET PREPARATION")
print("=" * 65)

# 1. Load raw data
df = pd.read_csv(RAW_PATH)

print(f"\nOriginal dataset shape: {df.shape}")

# 2. Standardize BMI categories
df["BMI Category"] = (
    df["BMI Category"]
    .astype("string")
    .str.strip()
    .replace({
        "Normal Weight": "Normal"
    })
)

# 3. Parse blood pressure into numerical features
bp = (
    df["Blood Pressure"]
    .astype("string")
    .str.extract(
        r"^\s*(\d{2,3})\s*/\s*(\d{2,3})\s*$"
    )
)

df["Systolic_BP"] = pd.to_numeric(
    bp[0],
    errors="coerce"
)

df["Diastolic_BP"] = pd.to_numeric(
    bp[1],
    errors="coerce"
)

invalid_bp = df["Systolic_BP"].isna() | df["Diastolic_BP"].isna()

print(f"Invalid blood pressure records: {invalid_bp.sum()}")

if invalid_bp.any():
    raise ValueError(
        "Blood pressure parsing failed. "
        "Inspect the original Blood Pressure values."
    )

# 4. Create operational binary target
df["Low_Sleep_Quality"] = (
    df["Quality of Sleep"] <= 6
).astype("int8")

# 5. Define model features
feature_columns = [
    "Gender",
    "Age",
    "Occupation",
    "Sleep Duration",
    "Physical Activity Level",
    "Stress Level",
    "BMI Category",
    "Systolic_BP",
    "Diastolic_BP",
    "Heart Rate",
    "Daily Steps"
]

target_column = "Low_Sleep_Quality"

model_df = df[feature_columns + [target_column]].copy()

# 6. Final validation
if model_df.isnull().sum().sum() > 0:
    raise ValueError(
        "Missing values detected in modeling dataset."
    )

if model_df.duplicated().sum() > 0:
    print(
        "Warning: duplicate feature/target rows detected. "
        "These are not automatically removed."
    )

print("\nPrepared dataset shape:", model_df.shape)

print("\nTarget distribution:")
print(
    model_df[target_column]
    .value_counts()
    .sort_index()
)

print("\nFeature columns:")
for column in feature_columns:
    print("-", column)

# 7. Save processed dataset
model_df.to_csv(OUTPUT_PATH, index=False)

print("\nSaved:", OUTPUT_PATH)

print("\n" + "=" * 65)
print("DATASET PREPARATION COMPLETED")
print("=" * 65)
