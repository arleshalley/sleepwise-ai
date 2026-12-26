
from pathlib import Path

import pandas as pd

from sleepwise.features.specification import (
    TARGET,
    get_feature_set
)

from sleepwise.evaluation.grouping import (
    create_near_duplicate_groups
)

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed"

REPORT_DIR = ROOT / "reports" / "validation"

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

df = pd.read_csv(
    DATA_DIR
    / "sleep_quality_unique_dataset.csv"
)

features = get_feature_set("full")

THRESHOLDS = [0.5, 1.0, 1.5, 2.0]

print("=" * 65)
print("SLEEPWISE AI - NEAR-DUPLICATE ANALYSIS")
print("=" * 65)

print("\nTotal profiles:", len(df))

results = []

for threshold in THRESHOLDS:

    groups, linked_pairs = (
        create_near_duplicate_groups(
            df,
            threshold=threshold,
            features=features
        )
    )

    grouped = df.assign(
        Near_Duplicate_Group=groups
    )

    sizes = groups.value_counts()

    label_counts = grouped.groupby(
        "Near_Duplicate_Group"
    )[TARGET].nunique()

    mixed_groups = int(
        (label_counts > 1).sum()
    )

    multi_profile_groups = int(
        (sizes > 1).sum()
    )

    linked_profiles = int(
        sizes[sizes > 1].sum()
    )

    class_group_counts = (
        grouped.groupby(TARGET)[
            "Near_Duplicate_Group"
        ].nunique()
    )

    results.append({

        "Threshold": threshold,

        "Total_Groups": len(sizes),

        "Linked_Pairs": linked_pairs,

        "Multi_Profile_Groups":
            multi_profile_groups,

        "Profiles_In_Multi_Profile_Groups":
            linked_profiles,

        "Largest_Group":
            int(sizes.max()),

        "Mixed_Target_Groups":
            mixed_groups,

        "Class_0_Groups":
            int(class_group_counts.get(0, 0)),

        "Class_1_Groups":
            int(class_group_counts.get(1, 0))
    })

    print("\n" + "-" * 65)

    print("Threshold:", threshold)
    print("Groups:", len(sizes))
    print("Directly linked pairs:", linked_pairs)
    print("Largest group:", sizes.max())
    print("Mixed-target groups:", mixed_groups)

    print("\nGroup size distribution:")

    print(
        sizes.value_counts()
        .sort_index()
        .to_string()
    )

    if threshold == 1.0:

        grouped.to_csv(
            DATA_DIR
            / "sleep_quality_near_grouped_dataset.csv",
            index=False
        )

        print(
            "\nSaved default grouped dataset."
        )


summary = pd.DataFrame(results)

print("\n[GROUPING SENSITIVITY SUMMARY]")

print(summary.to_string(index=False))

summary.to_csv(
    REPORT_DIR
    / "near_duplicate_sensitivity.csv",
    index=False
)

print("\n" + "=" * 65)
print("NEAR-DUPLICATE ANALYSIS COMPLETED")
print("=" * 65)
