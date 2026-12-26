
from pathlib import Path

import pandas as pd

from sleepwise.features.specification import (
    TARGET,
    FEATURE_SETS,
    get_feature_set
)

from sleepwise.evaluation.splitters import (
    generate_splits
)

from sleepwise.evaluation.leakage import (
    calculate_profile_overlap
)

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed"

REPORT_DIR = ROOT / "reports" / "validation"

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

original = pd.read_csv(
    DATA_DIR
    / "sleep_quality_model_dataset.csv"
)

unique = pd.read_csv(
    DATA_DIR
    / "sleep_quality_unique_dataset.csv"
)

grouped = pd.read_csv(
    DATA_DIR
    / "sleep_quality_grouped_dataset.csv"
)

near_grouped = pd.read_csv(
    DATA_DIR
    / "sleep_quality_near_grouped_dataset.csv"
)

experiments = {

    "A_naive": (
        original,
        None
    ),

    "B_deduplicated": (
        unique,
        None
    ),

    "C_exact_grouped": (
        grouped,
        "Profile_Group"
    ),

    "D_near_grouped": (
        near_grouped,
        "Near_Duplicate_Group"
    )
}

N_SPLITS = 5

all_results = []
fold_assignments = []
failed_experiments = []

print("=" * 65)
print("SLEEPWISE AI - VALIDATION AUDIT")
print("=" * 65)


for experiment, (
    df, group_column
) in experiments.items():

    print("\n" + "=" * 65)
    print("EXPERIMENT:", experiment)
    print("=" * 65)

    X = df[get_feature_set("full")]

    y = df[TARGET]

    groups = (
        df[group_column]
        if group_column is not None
        else None
    )

    try:

        splits = list(
            generate_splits(
                X=X,
                y=y,
                groups=groups,
                n_splits=N_SPLITS
            )
        )

    except ValueError as error:

        print("VALIDATION FAILED:", error)

        failed_experiments.append({
            "Experiment": experiment,
            "Error": str(error)
        })

        continue

    experiment_results = []

    for fold, (
        train_idx, val_idx
    ) in enumerate(splits, start=1):

        train_df = df.iloc[train_idx]

        val_df = df.iloc[val_idx]

        print("\nFold:", fold)

        print(
            "Training rows:",
            len(train_df)
        )

        print(
            "Validation rows:",
            len(val_df)
        )

        print(
            "Validation positive class:",
            int(val_df[TARGET].sum())
        )

        for idx in val_idx:

            fold_assignments.append({
                "Experiment": experiment,
                "Row_Index": int(idx),
                "Validation_Fold": fold
            })

        for feature_set in FEATURE_SETS:

            features = get_feature_set(
                feature_set
            )

            overlap = (
                calculate_profile_overlap(
                    train_df,
                    val_df,
                    features
                )
            )

            result = {

                "Experiment": experiment,

                "Fold": fold,

                "Feature_Set": feature_set,

                "Training_Positive":
                    int(train_df[TARGET].sum()),

                "Validation_Positive":
                    int(val_df[TARGET].sum()),

                "Validation_Positive_Percentage":
                    100 * val_df[TARGET].mean(),

                **overlap
            }

            experiment_results.append(
                result
            )

            print(
                f"  {feature_set:18s}"
                f" | Shared profiles: "
                f"{overlap['Shared_Profiles']:3d}"
                f" | Exposure: "
                f"{overlap['Exposed_Validation_Percentage']:6.2f}%"
            )

            if (
                experiment != "A_naive"
                and feature_set == "full"
            ):

                assert (
                    overlap["Shared_Profiles"] == 0
                ), "Unexpected full-profile overlap."

    all_results.extend(
        experiment_results
    )


if not all_results:

    raise RuntimeError(
        "No valid experiments completed."
    )


details = pd.DataFrame(all_results)

details.to_csv(
    REPORT_DIR / "validation_details.csv",
    index=False
)

summary = details.groupby([
    "Experiment",
    "Feature_Set"
]).agg(

    Mean_Exposure=(
        "Exposed_Validation_Percentage",
        "mean"
    ),

    Maximum_Exposure=(
        "Exposed_Validation_Percentage",
        "max"
    ),

    Total_Exposed_Rows=(
        "Exposed_Validation_Rows",
        "sum"
    ),

    Total_Validation_Rows=(
        "Validation_Rows",
        "sum"
    ),

    Minimum_Validation_Positives=(
        "Validation_Positive",
        "min"
    )

).reset_index()

summary["Pooled_Exposure"] = (
    100
    * summary["Total_Exposed_Rows"]
    / summary["Total_Validation_Rows"]
)

summary.to_csv(
    REPORT_DIR / "validation_summary.csv",
    index=False
)

assignments = pd.DataFrame(
    fold_assignments
)

assignments.to_csv(
    REPORT_DIR / "fold_assignments.csv",
    index=False
)

print("\n" + "=" * 65)
print("VALIDATION EXPOSURE SUMMARY")
print("=" * 65)

print(
    summary.round(3).to_string(
        index=False
    )
)

if failed_experiments:

    print("\nFAILED EXPERIMENTS:")

    for failure in failed_experiments:
        print(failure)

print("\n" + "=" * 65)
print("VALIDATION AUDIT COMPLETED")
print("=" * 65)
