
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    roc_curve,
    roc_auc_score,
    precision_recall_curve,
    average_precision_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)


ROOT = Path(__file__).resolve().parents[1]

REPORT_DIR = ROOT / "reports" / "baselines"

FIGURE_DIR = REPORT_DIR / "figures"

FIGURE_DIR.mkdir(
    parents=True,
    exist_ok=True
)

EXPERIMENTS = [

    "A_naive",
    "B_deduplicated",
    "C_exact_grouped",
    "D_near_grouped"
]

MODEL_ORDER = [

    "M0_dummy",
    "M1_sleep_only",
    "M2_stress_only",
    "M3_minimal",
    "M4_full",
    "M5_reduced",
    "M6_tree"
]

MODEL_LABELS = {

    "M0_dummy": "Dummy",

    "M1_sleep_only": "LR: Sleep",

    "M2_stress_only": "LR: Stress",

    "M3_minimal": "LR: Minimal",

    "M4_full": "LR: Full",

    "M5_reduced": "LR: Reduced",

    "M6_tree": "Decision Tree"
}


def save_figure(fig, filename):

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / filename,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Saved:", filename)


def plot_auc_comparison(summary):

    fig, ax = plt.subplots(
        figsize=(12, 6)
    )

    x = np.arange(
        len(MODEL_ORDER)
    )

    width = 0.19

    for i, experiment in enumerate(
        EXPERIMENTS
    ):

        data = summary[
            summary["Experiment"]
            == experiment
        ].set_index("Model").reindex(
            MODEL_ORDER
        )

        ax.bar(

            x + (i - 1.5) * width,

            data["ROC_AUC_mean"],

            width=width,

            yerr=data["ROC_AUC_std"],

            capsize=3,

            label=experiment
        )

    ax.axhline(
        0.5,
        linestyle="--",
        color="gray",
        label="No-skill reference"
    )

    ax.set_xticks(x)

    ax.set_xticklabels(
        [MODEL_LABELS[m] for m in MODEL_ORDER],
        rotation=20,
        ha="right"
    )

    ax.set_ylabel("Mean fold ROC-AUC")

    ax.set_title(
        "Baseline Discrimination Across "
        "Validation Protocols"
    )

    ax.set_ylim(bottom=0)

    ax.legend()

    save_figure(
        fig,
        "01_auc_comparison.png"
    )


def plot_roc_curves(oof):

    data = oof[
        oof["Experiment"]
        == "D_near_grouped"
    ]

    fig, ax = plt.subplots(
        figsize=(8, 7)
    )

    for model_name in MODEL_ORDER:

        model_data = data[
            data["Model"] == model_name
        ]

        y = model_data["Actual"]

        p = model_data["Probability"]

        fpr, tpr, _ = roc_curve(y, p)

        auc = roc_auc_score(y, p)

        ax.plot(

            fpr,
            tpr,

            label=(
                f"{MODEL_LABELS[model_name]}"
                f" ({auc:.3f})"
            )
        )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="gray"
    )

    ax.set_xlabel("False Positive Rate")

    ax.set_ylabel("True Positive Rate")

    ax.set_title(
        "Pooled OOF ROC Curves\n"
        "Near-Duplicate Grouped Validation"
    )

    ax.legend(loc="lower right")

    save_figure(
        fig,
        "02_roc_curves_near_grouped.png"
    )


def plot_precision_recall(oof):

    data = oof[
        oof["Experiment"]
        == "D_near_grouped"
    ]

    fig, ax = plt.subplots(
        figsize=(8, 7)
    )

    for model_name in MODEL_ORDER:

        model_data = data[
            data["Model"] == model_name
        ]

        y = model_data["Actual"]

        p = model_data["Probability"]

        precision, recall, _ = (
            precision_recall_curve(y, p)
        )

        ap = average_precision_score(
            y, p
        )

        ax.step(

            recall,
            precision,

            where="post",

            label=(
                f"{MODEL_LABELS[model_name]}"
                f" ({ap:.3f})"
            )
        )

    prevalence = data[
        data["Model"] == MODEL_ORDER[0]
    ]["Actual"].mean()

    ax.axhline(

        prevalence,

        linestyle="--",

        color="gray",

        label=(
            f"Prevalence ({prevalence:.3f})"
        )
    )

    ax.set_xlabel("Recall")

    ax.set_ylabel("Precision")

    ax.set_title(
        "Pooled OOF Precision-Recall Curves\n"
        "Near-Duplicate Grouped Validation"
    )

    ax.legend(loc="lower left")

    save_figure(
        fig,
        "03_precision_recall_near_grouped.png"
    )


def plot_confusion_matrix(oof):

    # Predefined reference model.
    # Not selected using the best observed score.

    data = oof[

        (oof["Experiment"] == "D_near_grouped")

        & (oof["Model"] == "M5_reduced")
    ]

    cm = confusion_matrix(

        data["Actual"],

        data["Prediction"],

        labels=[0, 1]
    )

    fig, ax = plt.subplots(
        figsize=(6, 5)
    )

    display = ConfusionMatrixDisplay(

        confusion_matrix=cm,

        display_labels=[
            "Higher quality",
            "Lower quality"
        ]
    )

    display.plot(

        ax=ax,

        colorbar=False,

        cmap="Blues"
    )

    ax.set_title(
        "Reduced Logistic Regression\n"
        "Near-Grouped OOF Confusion Matrix"
    )

    save_figure(
        fig,
        "04_confusion_matrix_reduced.png"
    )


def plot_probability_metrics(pooled):

    data = pooled[
        pooled["Experiment"]
        == "D_near_grouped"
    ].set_index("Model").reindex(
        MODEL_ORDER
    )

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    ax.bar(

        [MODEL_LABELS[m] for m in MODEL_ORDER],

        data["Brier_Score"]
    )

    ax.set_ylabel(
        "Brier Score (Lower Is Better)"
    )

    ax.set_title(
        "Probability Prediction Error\n"
        "Near-Duplicate Grouped Validation"
    )

    ax.tick_params(
        axis="x",
        rotation=25
    )

    save_figure(
        fig,
        "05_brier_score_comparison.png"
    )


def plot_validation_gap(pooled):

    comparison = pooled.pivot(

        index="Model",

        columns="Experiment",

        values="ROC_AUC"

    ).reindex(MODEL_ORDER)

    gap = (

        comparison["A_naive"]

        - comparison["D_near_grouped"]
    )

    fig, ax = plt.subplots(
        figsize=(9, 6)
    )

    ax.barh(

        [MODEL_LABELS[m] for m in MODEL_ORDER],

        gap
    )

    ax.axvline(
        0,
        color="gray",
        linestyle="--"
    )

    ax.set_xlabel(
        "Pooled ROC-AUC Difference (A - D)"
    )

    ax.set_title(
        "Descriptive Performance Difference\n"
        "Naive vs Near-Grouped Validation"
    )

    save_figure(
        fig,
        "06_validation_performance_gap.png"
    )


def main():

    summary = pd.read_csv(
        REPORT_DIR / "baseline_summary.csv"
    )

    pooled = pd.read_csv(
        REPORT_DIR / "pooled_metrics.csv"
    )

    oof = pd.read_csv(
        REPORT_DIR / "oof_predictions.csv"
    )

    print("=" * 65)
    print("SLEEPWISE AI - BASELINE VISUALIZATION")
    print("=" * 65)

    plot_auc_comparison(summary)

    plot_roc_curves(oof)

    plot_precision_recall(oof)

    plot_confusion_matrix(oof)

    plot_probability_metrics(pooled)

    plot_validation_gap(pooled)

    print("\nVisualization completed.")

    print(
        "Figures saved to:",
        FIGURE_DIR
    )


if __name__ == "__main__":

    main()
