
from pathlib import Path
from time import perf_counter

import pandas as pd

from sleepwise.config import RANDOM_STATE

from sleepwise.features.specification import (
    TARGET,
    get_feature_set
)

from sleepwise.evaluation.splitters import (
    generate_splits
)

from sleepwise.evaluation.runner import (
    evaluate_model,
    summarize_fold_metrics
)

from sleepwise.evaluation.feature_groups import (
    build_feature_specific_groups,
    describe_groups,
    check_group_feasibility
)

from sleepwise.models.ablation import (
    build_ablation_model,
    extract_coefficients,
    summarize_coefficients
)


ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    ROOT / "data" / "processed"
    / "sleep_quality_near_grouped_dataset.csv"
)

REPORT_DIR = ROOT / "reports" / "ablation"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

FEATURE_SETS = [
    "full",
    "reduced",
    "no_occupation",
    "no_sleep_stress",
    "minimal",
    "sleep_only",
    "stress_only"
]

PROTOCOLS = [
    "D_reference",
    "E_exact_inputs",
    "F_near_inputs"
]

N_SPLITS = 5
THRESHOLD = 1.0


def evaluate_grouped_configuration(
    df,
    y,
    base_groups,
    feature_set,
    protocol,
    reference_splits
):

    features = get_feature_set(feature_set)

    X = df[features]

    if protocol == "D_reference":

        groups = base_groups

    elif protocol == "E_exact_inputs":

        groups = build_feature_specific_groups(
            df,
            features,
            base_groups,
            mode="exact"
        )

    elif protocol == "F_near_inputs":

        groups = build_feature_specific_groups(
            df,
            features,
            base_groups,
            mode="near",
            threshold=THRESHOLD
        )

    else:

        raise ValueError("Unknown protocol.")

    diagnostics = {
        "Protocol": protocol,
        "Feature_Set": feature_set,
        "Raw_Predictors": len(features),
        **describe_groups(groups, y)
    }

    try:

        check_group_feasibility(
            groups,
            y,
            n_splits=N_SPLITS
        )

        if protocol == "D_reference":

            splits = reference_splits

        else:

            splits = list(
                generate_splits(
                    X=X,
                    y=y,
                    groups=groups,
                    n_splits=N_SPLITS,
                    random_state=RANDOM_STATE
                )
            )

    except ValueError as error:

        diagnostics["Status"] = "INFEASIBLE"
        diagnostics["Reason"] = str(error)

        return diagnostics, None

    diagnostics["Status"] = "COMPLETED"
    diagnostics["Reason"] = ""

    model = build_ablation_model(feature_set)

    folds, oof, pooled = evaluate_model(

        estimator=model,

        X=X,

        y=y,

        splits=splits,

        model_name=feature_set,

        experiment_name=protocol,

        groups=groups,

        threshold=0.5
    )

    if protocol != "D_reference":

        if pooled["Pooled_Exposure_Percentage"] != 0:

            raise RuntimeError(
                "Unexpected selected-feature overlap "
                "in feature-specific validation."
            )

    pooled["Raw_Predictors"] = len(features)

    pooled["Groups"] = groups.nunique()

    return diagnostics, (folds, oof, pooled)


def main():

    start = perf_counter()

    df = pd.read_csv(DATA_PATH).reset_index(drop=True)

    y = df[TARGET]

    base_groups = df["Near_Duplicate_Group"]

    reference_splits = list(
        generate_splits(
            X=df[get_feature_set("full")],
            y=y,
            groups=base_groups,
            n_splits=N_SPLITS,
            random_state=RANDOM_STATE
        )
    )

    print("=" * 72)
    print("SLEEPWISE AI - FEATURE ABLATION")
    print("=" * 72)

    print("Unique profiles:", len(df))
    print("Reference groups:", base_groups.nunique())

    all_diagnostics = []
    all_folds = []
    all_oof = []
    all_pooled = []
    all_coefficients = []

    for protocol in PROTOCOLS:

        print("\n" + "=" * 72)
        print("PROTOCOL:", protocol)
        print("=" * 72)

        for feature_set in FEATURE_SETS:

            diagnostics, result = (
                evaluate_grouped_configuration(
                    df=df,
                    y=y,
                    base_groups=base_groups,
                    feature_set=feature_set,
                    protocol=protocol,
                    reference_splits=reference_splits
                )
            )

            all_diagnostics.append(diagnostics)

            if result is None:

                print(
                    f"{feature_set:18s} "
                    f"| INFEASIBLE "
                    f"| Groups: {diagnostics['Groups']} "
                    f"| {diagnostics['Reason']}"
                )

                continue

            fold_df, oof_df, pooled = result

            all_folds.append(fold_df)
            all_oof.append(oof_df)
            all_pooled.append(pooled)

            print(

                f"{feature_set:18s}"

                f" | Groups: {pooled['Groups']:3d}"

                f" | AUC: {pooled['ROC_AUC']:.4f}"

                f" | F1: {pooled['F1']:.4f}"

                f" | Brier: {pooled['Brier_Score']:.4f}"

                f" | Exposure: "
                f"{pooled['Pooled_Exposure_Percentage']:.2f}%"
            )

            # Separate coefficient audit.
            # Refit the same configuration on
            # the same D training folds.
            if protocol == "D_reference":

                X = df[get_feature_set(feature_set)]

                for fold, (train, val) in enumerate(
                    reference_splits,
                    start=1
                ):

                    fitted = build_ablation_model(
                        feature_set
                    )

                    fitted.fit(
                        X.iloc[train],
                        y.iloc[train]
                    )

                    coefficients = extract_coefficients(
                        fitted,
                        feature_set,
                        fold
                    )

                    all_coefficients.append(
                        coefficients
                    )

    diagnostics = pd.DataFrame(all_diagnostics)

    folds = pd.concat(
        all_folds,
        ignore_index=True
    )

    oof = pd.concat(
        all_oof,
        ignore_index=True
    )

    pooled = pd.DataFrame(all_pooled)

    summary = summarize_fold_metrics(folds)

    coefficients = pd.concat(
        all_coefficients,
        ignore_index=True
    )

    stability = summarize_coefficients(
        coefficients
    )

    grouped_count = len(all_pooled)

    assert len(diagnostics) == 21
    assert len(folds) == grouped_count * N_SPLITS
    assert len(oof) == grouped_count * len(df)

    assert not oof.duplicated(
        subset=[
            "Experiment",
            "Model",
            "Row_Index"
        ]
    ).any()

    diagnostics.to_csv(
        REPORT_DIR / "grouping_feasibility.csv",
        index=False
    )

    folds.to_csv(
        REPORT_DIR / "fold_metrics.csv",
        index=False
    )

    oof.to_csv(
        REPORT_DIR / "oof_predictions.csv",
        index=False
    )

    pooled.to_csv(
        REPORT_DIR / "pooled_metrics.csv",
        index=False
    )

    summary.to_csv(
        REPORT_DIR / "ablation_summary.csv",
        index=False
    )

    coefficients.to_csv(
        REPORT_DIR / "fold_coefficients.csv",
        index=False
    )

    stability.to_csv(
        REPORT_DIR / "coefficient_stability.csv",
        index=False
    )

    comparison = pooled.merge(

        summary[
            [
                "Experiment",
                "Model",
                "ROC_AUC_mean",
                "ROC_AUC_std"
            ]
        ],

        on=["Experiment", "Model"],

        validate="one_to_one"
    )

    comparison.to_csv(
        REPORT_DIR / "ablation_comparison.csv",
        index=False
    )

    # Paired ablation comparisons.
    # Only use common D reference folds.
    reference = pooled[
        pooled["Experiment"] == "D_reference"
    ].set_index("Model")

    pairs = [
        ("reduced", "full"),
        ("no_occupation", "reduced"),
        ("no_sleep_stress", "full"),
        ("minimal", "full"),
        ("minimal", "sleep_only"),
        ("minimal", "stress_only")
    ]

    contrasts = []

    for new, reference_name in pairs:

        contrasts.append({

            "Configuration": new,

            "Reference": reference_name,

            "Delta_ROC_AUC": (
                reference.loc[new, "ROC_AUC"]
                - reference.loc[
                    reference_name, "ROC_AUC"
                ]
            ),

            "Delta_F1": (
                reference.loc[new, "F1"]
                - reference.loc[reference_name, "F1"]
            ),

            "Delta_Brier": (
                reference.loc[new, "Brier_Score"]
                - reference.loc[
                    reference_name, "Brier_Score"
                ]
            )
        })

    contrasts = pd.DataFrame(contrasts)

    contrasts.to_csv(
        REPORT_DIR / "ablation_contrasts.csv",
        index=False
    )

    print("\n[GROUPING FEASIBILITY]")

    print(
        diagnostics.round(4).to_string(
            index=False
        )
    )

    print("\n[PERFORMANCE COMPARISON]")

    columns = [
        "Experiment",
        "Model",
        "Groups",
        "ROC_AUC",
        "ROC_AUC_mean",
        "ROC_AUC_std",
        "Accuracy",
        "Recall",
        "F1",
        "Brier_Score",
        "Pooled_Exposure_Percentage"
    ]

    print(
        comparison[columns]
        .round(4)
        .to_string(index=False)
    )

    print("\n[COMMON-FOLD ABLATION CONTRASTS]")

    print(
        contrasts.round(4).to_string(
            index=False
        )
    )

    print("\n[MINIMAL MODEL COEFFICIENT STABILITY]")

    print(
        stability[
            stability["Feature_Set"] == "minimal"
        ].round(4).to_string(index=False)
    )

    print("\n" + "=" * 72)
    print("ABLATION EXPERIMENT COMPLETED")
    print("=" * 72)

    print("Attempted configurations:", len(diagnostics))
    print("Successful configurations:", grouped_count)

    print(
        "Infeasible configurations:",
        (diagnostics["Status"] == "INFEASIBLE").sum()
    )

    print("Evaluation model fits:", len(folds))

    print(
        "Additional coefficient-audit fits:",
        len(all_coefficients)
    )

    print("OOF predictions:", len(oof))

    print(
        "Elapsed seconds:",
        round(perf_counter() - start, 2)
    )


if __name__ == "__main__":
    main()
