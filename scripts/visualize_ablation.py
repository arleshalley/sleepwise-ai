
from pathlib import Path

import json

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


ROOT = Path(__file__).resolve().parents[1]

REPORT_DIR = ROOT / "reports" / "ablation"

FIGURE_DIR = REPORT_DIR / "figures"

FIGURE_DIR.mkdir(
    parents=True,
    exist_ok=True
)

DATA_PATH = (
    ROOT / "data" / "processed"
    / "sleep_quality_near_grouped_dataset.csv"
)

FEATURE_ORDER = [
    "full",
    "reduced",
    "no_occupation",
    "no_sleep_stress",
    "minimal",
    "sleep_only",
    "stress_only"
]

PROTOCOL_ORDER = [
    "D_reference",
    "E_exact_inputs",
    "F_near_inputs"
]

LABELS = {
    "full": "Full",
    "reduced": "Reduced",
    "no_occupation": "No occupation",
    "no_sleep_stress": "No sleep/stress",
    "minimal": "Minimal",
    "sleep_only": "Sleep only",
    "stress_only": "Stress only"
}

sns.set_theme(
    style="whitegrid",
    context="notebook"
)


def save_figure(fig, filename):

    fig.tight_layout()

    fig.savefig(

        FIGURE_DIR / filename,

        dpi=300,

        bbox_inches="tight"
    )

    plt.close(fig)

    print("Saved:", filename)


def plot_reference_ablation(comparison):

    data = comparison[
        comparison["Experiment"] == "D_reference"
    ].set_index("Model").reindex(
        FEATURE_ORDER
    )

    y = np.arange(len(data))

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    ax.barh(

        y - 0.18,

        data["ROC_AUC"],

        height=0.32,

        color="#0D9488",

        label="Pooled ROC-AUC"
    )

    ax.barh(

        y + 0.18,

        data["ROC_AUC_mean"],

        height=0.32,

        color="#4477BB",

        label="Mean fold ROC-AUC"
    )

    ax.set_yticks(y)

    ax.set_yticklabels(
        [LABELS[name] for name in data.index]
    )

    ax.invert_yaxis()

    ax.set_xlim(0, 1.03)

    ax.axvline(
        0.5,
        linestyle="--",
        color="gray",
        linewidth=1
    )

    ax.set_xlabel("ROC-AUC")

    ax.set_title(
        "Feature Ablation on Common "
        "Near-Grouped Validation Folds"
    )

    ax.legend(loc="lower right")

    save_figure(
        fig,
        "01_reference_ablation.png"
    )


def plot_grouping_feasibility(diagnostics):

    group_counts = diagnostics.pivot(

        index="Feature_Set",

        columns="Protocol",

        values="Groups"

    ).reindex(

        index=FEATURE_ORDER,

        columns=PROTOCOL_ORDER
    )

    status = diagnostics.pivot(

        index="Feature_Set",

        columns="Protocol",

        values="Status"

    ).reindex(

        index=FEATURE_ORDER,

        columns=PROTOCOL_ORDER
    )

    annotations = np.empty(
        group_counts.shape,
        dtype=object
    )

    for i in range(len(FEATURE_ORDER)):

        for j in range(len(PROTOCOL_ORDER)):

            count = group_counts.iloc[i, j]

            state = status.iloc[i, j]

            annotations[i, j] = (
                f"{int(count)} groups\n"
                f"{state}"
            )

    fig, ax = plt.subplots(
        figsize=(10, 7)
    )

    sns.heatmap(

        group_counts,

        annot=annotations,

        fmt="",

        cmap="YlGnBu",

        linewidths=1,

        cbar_kws={"label": "Number of groups"},

        ax=ax
    )

    ax.set_yticklabels(

        [LABELS[name] for name in FEATURE_ORDER],

        rotation=0
    )

    ax.set_xticklabels(

        [
            "D: Reference",
            "E: Exact inputs",
            "F: Near inputs"
        ],

        rotation=15,

        ha="right"
    )

    ax.set_title(
        "Feature-Specific Grouping Feasibility"
    )

    ax.set_xlabel("")
    ax.set_ylabel("")

    save_figure(
        fig,
        "02_grouping_feasibility.png"
    )


def plot_protocol_comparison(comparison):

    values = comparison.pivot(

        index="Model",

        columns="Experiment",

        values="ROC_AUC"

    ).reindex(

        index=FEATURE_ORDER,

        columns=PROTOCOL_ORDER
    )

    fig, ax = plt.subplots(
        figsize=(9, 7)
    )

    sns.heatmap(

        values,

        annot=True,

        fmt=".3f",

        cmap="YlGnBu",

        vmin=0,

        vmax=1,

        linewidths=1,

        mask=values.isna(),

        cbar_kws={"label": "Pooled ROC-AUC"},

        ax=ax
    )

    for i in range(len(FEATURE_ORDER)):

        for j in range(len(PROTOCOL_ORDER)):

            if pd.isna(values.iloc[i, j]):

                ax.text(

                    j + 0.5,

                    i + 0.5,

                    "Infeasible",

                    ha="center",

                    va="center",

                    fontsize=9
                )

    ax.set_yticklabels(

        [LABELS[name] for name in FEATURE_ORDER],

        rotation=0
    )

    ax.set_xticklabels(

        [
            "D: Reference",
            "E: Exact inputs",
            "F: Near inputs"
        ],

        rotation=15,

        ha="right"
    )

    ax.set_title(
        "Discrimination Under Different "
        "Grouping Constraints"
    )

    ax.set_xlabel("")
    ax.set_ylabel("")

    save_figure(
        fig,
        "03_protocol_comparison.png"
    )


def plot_coefficient_stability(coefficients):

    data = coefficients[
        coefficients["Feature_Set"] == "minimal"
    ]

    fig, ax = plt.subplots(
        figsize=(9, 5)
    )

    for name, group in data.groupby("Feature"):

        label = name.replace("numeric__", "")

        group = group.sort_values("Fold")

        ax.plot(

            group["Fold"],

            group["Coefficient"],

            marker="o",

            linewidth=2,

            label=label
        )

    ax.axhline(
        0,
        color="gray",
        linestyle="--"
    )

    ax.set_xticks([1, 2, 3, 4, 5])

    ax.set_xlabel("Reference validation fold")

    ax.set_ylabel("Standardized LR coefficient")

    ax.set_title(
        "Minimal Logistic Regression "
        "Coefficient Stability"
    )

    ax.legend()

    save_figure(
        fig,
        "04_coefficient_stability.png"
    )


def plot_classification_errors(errors):

    data = errors.set_index(
        "Model"
    ).reindex(FEATURE_ORDER)

    y = np.arange(len(data))

    fig, ax = plt.subplots(
        figsize=(9, 6)
    )

    ax.barh(

        y,

        data["False_Positives"],

        color="#64748B",

        label="False positives"
    )

    ax.barh(

        y,

        data["False_Negatives"],

        left=data["False_Positives"],

        color="#D97706",

        label="False negatives"
    )

    ax.set_yticks(y)

    ax.set_yticklabels(
        [LABELS[name] for name in data.index]
    )

    ax.invert_yaxis()

    ax.set_xlabel("Number of OOF errors")

    ax.set_title(
        "Classification Errors on Common "
        "Reference Folds"
    )

    ax.legend()

    save_figure(
        fig,
        "05_classification_errors.png"
    )


def plot_decision_surface(df, equation):

    sleep = np.linspace(

        df["Sleep Duration"].min(),

        df["Sleep Duration"].max(),

        200
    )

    stress = np.linspace(

        df["Stress Level"].min(),

        df["Stress Level"].max(),

        200
    )

    sleep_mesh, stress_mesh = np.meshgrid(
        sleep,
        stress
    )

    logit = (

        equation["Intercept"]

        + equation["Sleep_Coefficient"]
        * sleep_mesh

        + equation["Stress_Coefficient"]
        * stress_mesh
    )

    probability = 1 / (
        1 + np.exp(
            -np.clip(logit, -700, 700)
        )
    )

    fig, ax = plt.subplots(
        figsize=(9, 7)
    )

    contour = ax.contourf(

        sleep_mesh,

        stress_mesh,

        probability,

        levels=np.linspace(0, 1, 21),

        cmap="RdYlBu_r",

        alpha=0.8
    )

    fig.colorbar(

        contour,

        ax=ax,

        label="Model probability of class 1"
    )

    if probability.min() < 0.5 < probability.max():

        ax.contour(

            sleep_mesh,

            stress_mesh,

            probability,

            levels=[0.5],

            colors="black",

            linewidths=2
        )

    ax.set_xlabel("Sleep Duration (hours)")

    ax.set_ylabel("Stress Level")

    ax.set_title(
        "Descriptive Minimal-Model Decision Surface\n"
        "Full-data fit; not a clinical risk map"
    )

    save_figure(
        fig,
        "06_descriptive_decision_surface.png"
    )


def main():

    comparison = pd.read_csv(
        REPORT_DIR / "ablation_comparison.csv"
    )

    diagnostics = pd.read_csv(
        REPORT_DIR / "grouping_feasibility.csv"
    )

    coefficients = pd.read_csv(
        REPORT_DIR / "fold_coefficients.csv"
    )

    errors = pd.read_csv(
        REPORT_DIR / "error_summary.csv"
    )

    df = pd.read_csv(DATA_PATH)

    with open(

        REPORT_DIR / "minimal_equation.json",

        "r",

        encoding="utf-8"

    ) as file:

        equation = json.load(file)

    print("=" * 66)
    print("SLEEPWISE AI - ABLATION VISUALIZATION")
    print("=" * 66)

    plot_reference_ablation(comparison)

    plot_grouping_feasibility(diagnostics)

    plot_protocol_comparison(comparison)

    plot_coefficient_stability(coefficients)

    plot_classification_errors(errors)

    plot_decision_surface(df, equation)

    print("\nVisualization completed.")


if __name__ == "__main__":
    main()
