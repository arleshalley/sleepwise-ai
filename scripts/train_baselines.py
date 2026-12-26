
from pathlib import Path
from time import perf_counter

import pandas as pd

from sleepwise.config import RANDOM_STATE

from sleepwise.features.specification import (
    TARGET,
    get_feature_set
)

from sleepwise.models.baselines import (
    BASELINE_SPECS,
    build_baseline,
    get_baseline_features
)

from sleepwise.evaluation.splitters import (
    generate_splits
)

from sleepwise.evaluation.runner import (
    evaluate_model,
    summarize_fold_metrics
)


ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed"

REPORT_DIR = ROOT / "reports" / "baselines"

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

N_SPLITS = 5

THRESHOLD = 0.5


EXPERIMENTS = {

    "A_naive": {

        "file":
            "sleep_quality_model_dataset.csv",

        "group_column": None
    },

    "B_deduplicated": {

        "file":
            "sleep_quality_unique_dataset.csv",

        "group_column": None
    },

    "C_exact_grouped": {

        "file":
            "sleep_quality_grouped_dataset.csv",

        "group_column": "Profile_Group"
    },

    "D_near_grouped": {

        "file":
            "sleep_quality_near_grouped_dataset.csv",

        "group_column":
            "Near_Duplicate_Group"
    }
}


def main():

    start = perf_counter()

    all_folds = []

    all_oof = []

    all_pooled = []

    print("=" * 70)
    print("SLEEPWISE AI - BASELINE EXPERIMENTS")
    print("=" * 70)

    for experiment_name, spec in (
        EXPERIMENTS.items()
    ):

        df = pd.read_csv(
            DATA_DIR / spec["file"]
        )

        df = df.reset_index(drop=True)

        y = df[TARGET]

        X_full = df[
            get_feature_set("full")
        ]

        group_column = spec[
            "group_column"
        ]

        groups = (
            df[group_column]
            if group_column is not None
            else None
        )

        splits = list(
            generate_splits(
                X=X_full,
                y=y,
                groups=groups,
                n_splits=N_SPLITS,
                random_state=RANDOM_STATE
            )
        )

        print("\n" + "=" * 70)
        print("EXPERIMENT:", experiment_name)
        print("=" * 70)

        print("Observations:", len(df))

        print(
            "Positive prevalence:",
            round(y.mean(), 4)
        )

        if groups is not None:

            print(
                "Groups:",
                groups.nunique()
            )

        for model_name in BASELINE_SPECS:

            model = build_baseline(
                model_name
            )

            features = (
                get_baseline_features(
                    model_name
                )
            )

            X = df[features]

            fold_df, oof_df, pooled = (
                evaluate_model(
                    estimator=model,
                    X=X,
                    y=y,
                    splits=splits,
                    model_name=model_name,
                    experiment_name=experiment_name,
                    groups=groups,
                    threshold=THRESHOLD
                )
            )

            all_folds.append(fold_df)

            all_oof.append(oof_df)

            all_pooled.append(pooled)

            print(

                f"{model_name:20s}"

                f" | AUC: "
                f"{pooled['ROC_AUC']:.4f}"

                f" | F1: "
                f"{pooled['F1']:.4f}"

                f" | Recall: "
                f"{pooled['Recall']:.4f}"

                f" | Brier: "
                f"{pooled['Brier_Score']:.4f}"
            )

    folds = pd.concat(
        all_folds,
        ignore_index=True
    )

    oof = pd.concat(
        all_oof,
        ignore_index=True
    )

    pooled = pd.DataFrame(
        all_pooled
    )

    summary = summarize_fold_metrics(
        folds
    )

    expected_combinations = (
        len(EXPERIMENTS)
        * len(BASELINE_SPECS)
    )

    expected_fits = (
        expected_combinations
        * N_SPLITS
    )

    assert len(pooled) == (
        expected_combinations
    )

    assert len(folds) == expected_fits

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
        REPORT_DIR / "baseline_summary.csv",
        index=False
    )

    comparison = pooled.pivot(
        index="Model",
        columns="Experiment",
        values="ROC_AUC"
    )

    comparison["A_minus_D"] = (
        comparison["A_naive"]
        - comparison["D_near_grouped"]
    )

    comparison["B_minus_D"] = (
        comparison["B_deduplicated"]
        - comparison["D_near_grouped"]
    )

    comparison.to_csv(
        REPORT_DIR / "auc_comparison.csv"
    )

    print("\n" + "=" * 70)
    print("POOLED PERFORMANCE SUMMARY")
    print("=" * 70)

    columns = [

        "Experiment",
        "Model",
        "Accuracy",
        "Balanced_Accuracy",
        "Recall",
        "Specificity",
        "F1",
        "ROC_AUC",
        "Average_Precision",
        "Brier_Score",
        "Log_Loss"
    ]

    print(
        pooled[columns]
        .round(4)
        .to_string(index=False)
    )

    print("\n" + "=" * 70)
    print("MEAN FOLD ROC-AUC")
    print("=" * 70)

    print(
        summary.pivot(
            index="Model",
            columns="Experiment",
            values="ROC_AUC_mean"
        ).round(4).to_string()
    )

    print("\n" + "=" * 70)
    print("POOLED ROC-AUC COMPARISON")
    print("=" * 70)

    print(
        comparison.round(4).to_string()
    )

    print("\n" + "=" * 70)
    print("EXPERIMENT COMPLETION")
    print("=" * 70)

    print(
        "Model-protocol combinations:",
        len(pooled)
    )

    print(
        "Model fits:",
        len(folds)
    )

    print(
        "OOF predictions:",
        len(oof)
    )

    print(
        "Elapsed seconds:",
        round(perf_counter() - start, 2)
    )

    print(
        "Reports saved to:",
        REPORT_DIR
    )


if __name__ == "__main__":

    main()
