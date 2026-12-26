
from pathlib import Path

import json

import numpy as np
import pandas as pd

from sklearn.tree import (
    DecisionTreeClassifier,
    export_text
)

from sleepwise.config import RANDOM_STATE

from sleepwise.features.specification import (
    TARGET,
    get_feature_set
)

from sleepwise.features.preprocessing import (
    build_model_pipeline
)

from sleepwise.models.ablation import (
    build_ablation_model,
    get_minimal_equation
)


ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    ROOT / "data" / "processed"
    / "sleep_quality_near_grouped_dataset.csv"
)

REPORT_DIR = ROOT / "reports" / "ablation"

FEATURE_SETS = [
    "full",
    "reduced",
    "no_occupation",
    "no_sleep_stress",
    "minimal",
    "sleep_only",
    "stress_only"
]


def analyze_label_consistency(df):

    results = []

    for feature_set in FEATURE_SETS:

        features = get_feature_set(feature_set)

        counts = (
            df.groupby(
                features,
                dropna=False
            )[TARGET]
            .agg(
                Total="size",
                Positive="sum"
            )
            .reset_index()
        )

        counts["Negative"] = (
            counts["Total"] - counts["Positive"]
        )

        counts["Mixed"] = (
            (counts["Positive"] > 0)
            & (counts["Negative"] > 0)
        )

        counts["Majority_Correct"] = counts[
            ["Positive", "Negative"]
        ].max(axis=1)

        results.append({

            "Feature_Set": feature_set,

            "Unique_Input_Combinations": len(counts),

            "Repeated_Input_Combinations": int(
                (counts["Total"] > 1).sum()
            ),

            "Mixed_Label_Combinations": int(
                counts["Mixed"].sum()
            ),

            "Profiles_In_Mixed_Combinations": int(
                counts.loc[
                    counts["Mixed"], "Total"
                ].sum()
            ),

            "In_Sample_Lookup_Accuracy": float(
                counts["Majority_Correct"].sum()
                / len(df)
            )
        })

    return pd.DataFrame(results)


def analyze_oof_errors(df, oof):

    data = oof[
        oof["Experiment"] == "D_reference"
    ].copy()

    data["Error"] = (
        data["Actual"] != data["Prediction"]
    )

    data["False_Positive"] = (
        (data["Actual"] == 0)
        & (data["Prediction"] == 1)
    )

    data["False_Negative"] = (
        (data["Actual"] == 1)
        & (data["Prediction"] == 0)
    )

    data["Squared_Error"] = (
        data["Probability"] - data["Actual"]
    ) ** 2

    data["Confidence"] = np.maximum(
        data["Probability"],
        1 - data["Probability"]
    )

    summary = data.groupby(
        "Model"
    ).agg(

        Observations=("Actual", "size"),

        Errors=("Error", "sum"),

        False_Positives=("False_Positive", "sum"),

        False_Negatives=("False_Negative", "sum"),

        Mean_Brier=("Squared_Error", "mean")

    ).reset_index()

    summary["Error_Rate"] = (
        summary["Errors"]
        / summary["Observations"]
    )

    # Compare seen vs unseen exact input vectors.
    exposure = data.groupby([
        "Model",
        "Profile_Exposed"
    ]).agg(

        Observations=("Actual", "size"),

        Errors=("Error", "sum"),

        Positive_Count=("Actual", "sum"),

        Mean_Brier=("Squared_Error", "mean")

    ).reset_index()

    exposure["Error_Rate"] = (
        exposure["Errors"]
        / exposure["Observations"]
    )

    # Validate row alignment before joining
    # local dataset attributes to OOF errors.
    row_index = data["Row_Index"].to_numpy(
        dtype=int
    )

    if (
        (row_index < 0).any()
        or (row_index >= len(df)).any()
    ):

        raise ValueError("Invalid OOF row index.")

    np.testing.assert_array_equal(

        data["Actual"].to_numpy(),

        df.iloc[row_index][TARGET].to_numpy()
    )

    selected_models = [
        "minimal",
        "reduced",
        "full"
    ]

    errors = data[
        data["Error"]
        & data["Model"].isin(selected_models)
    ].copy()

    profile_data = df.reset_index(
        drop=True
    ).copy()

    profile_data["Row_Index"] = np.arange(len(df))

    errors = errors.merge(

        profile_data,

        on="Row_Index",

        how="left",

        validate="many_to_one"
    )

    error_matrix = data.pivot(

        index="Row_Index",

        columns="Model",

        values="Error"
    )

    pairwise = []

    models = list(error_matrix.columns)

    for i, first in enumerate(models):

        for second in models[i + 1:]:

            first_error = error_matrix[first]

            second_error = error_matrix[second]

            pairwise.append({

                "Model_A": first,

                "Model_B": second,

                "Both_Incorrect": int(
                    (first_error & second_error).sum()
                ),

                "Only_A_Incorrect": int(
                    (first_error & ~second_error).sum()
                ),

                "Only_B_Incorrect": int(
                    (~first_error & second_error).sum()
                )
            })

    return (
        summary,
        exposure,
        errors,
        pd.DataFrame(pairwise)
    )


def fit_descriptive_models(df):

    features = get_feature_set("minimal")

    X = df[features]

    y = df[TARGET]

    logistic = build_ablation_model("minimal")

    logistic.fit(X, y)

    equation = get_minimal_equation(logistic)

    equation["Purpose"] = (
        "Descriptive full-data fit, "
        "not an independently evaluated model."
    )

    # Verify the original-unit equation against
    # the actual fitted pipeline.
    z = (

        equation["Intercept"]

        + equation["Sleep_Coefficient"]
        * X["Sleep Duration"].to_numpy()

        + equation["Stress_Coefficient"]
        * X["Stress Level"].to_numpy()
    )

    np.testing.assert_allclose(

        z,

        logistic.decision_function(X),

        rtol=1e-10,

        atol=1e-10
    )

    with open(

        REPORT_DIR / "minimal_equation.json",

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(equation, file, indent=2)

    # Shallow tree using the two dominant features.
    tree = build_model_pipeline(

        estimator=DecisionTreeClassifier(

            max_depth=3,

            min_samples_leaf=5,

            criterion="gini",

            random_state=RANDOM_STATE
        ),

        feature_set="minimal",

        scale_numeric=False
    )

    tree.fit(X, y)

    feature_names = (

        tree.named_steps["preprocessor"]

        .get_feature_names_out()
    )

    rules = export_text(

        tree.named_steps["model"],

        feature_names=list(feature_names),

        decimals=3
    )

    with open(

        REPORT_DIR / "descriptive_tree_rules.txt",

        "w",

        encoding="utf-8"

    ) as file:

        file.write(
            "DESCRIPTIVE FULL-DATA TREE\n"
            "Not an independently evaluated model.\n\n"
        )

        file.write(rules)

    return equation, rules


def main():

    df = pd.read_csv(DATA_PATH).reset_index(drop=True)

    oof = pd.read_csv(
        REPORT_DIR / "oof_predictions.csv"
    )

    print("=" * 70)
    print("SLEEPWISE AI - SHORTCUT INVESTIGATION")
    print("=" * 70)

    consistency = analyze_label_consistency(df)

    consistency.to_csv(
        REPORT_DIR / "label_consistency.csv",
        index=False
    )

    print("\n[1] IDENTICAL-INPUT LABEL CONSISTENCY")

    print(
        consistency.round(4).to_string(
            index=False
        )
    )

    summary, exposure, errors, pairs = (
        analyze_oof_errors(df, oof)
    )

    summary.to_csv(
        REPORT_DIR / "error_summary.csv",
        index=False
    )

    exposure.to_csv(
        REPORT_DIR / "exposure_error_summary.csv",
        index=False
    )

    errors.to_csv(
        REPORT_DIR / "misclassified_profiles.csv",
        index=False
    )

    pairs.to_csv(
        REPORT_DIR / "pairwise_error_comparison.csv",
        index=False
    )

    print("\n[2] OOF ERROR SUMMARY")

    print(
        summary.round(4).to_string(
            index=False
        )
    )

    print("\n[3] EXPOSED VS UNEXPOSED PROFILE ERRORS")

    print(
        exposure.round(4).to_string(
            index=False
        )
    )

    print("\n[4] MISCLASSIFIED REFERENCE PROFILES")

    columns = [
        "Model",
        "Row_Index",
        "Actual",
        "Prediction",
        "Probability",
        "Profile_Exposed",
        "Sleep Duration",
        "Stress Level",
        "Near_Duplicate_Group"
    ]

    print(
        errors[columns]
        .round(4)
        .to_string(index=False)
    )

    print("\n[5] PAIRWISE ERROR COMPARISONS")

    print(pairs.to_string(index=False))

    equation, rules = fit_descriptive_models(df)

    print("\n[6] DESCRIPTIVE MINIMAL LR EQUATION")

    print(json.dumps(equation, indent=2))

    print("\n[7] DESCRIPTIVE DECISION TREE RULES")

    print(rules)

    print("\n" + "=" * 70)
    print("SHORTCUT INVESTIGATION COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    main()
