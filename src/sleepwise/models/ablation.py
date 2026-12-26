
import inspect

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression

from sleepwise.config import RANDOM_STATE

from sleepwise.features.preprocessing import (
    build_model_pipeline
)

from sleepwise.features.specification import (
    get_feature_types
)


def build_ablation_model(feature_set):
    """
    Fixed-regularization Logistic Regression.

    Support both new and older sklearn APIs.
    """

    parameters = inspect.signature(
        LogisticRegression
    ).parameters

    options = {
        "solver": "lbfgs",
        "max_iter": 2000,
        "random_state": RANDOM_STATE
    }

    if "alpha" in parameters:

        # Equivalent to the baseline C = 1
        # according to the local sklearn warning.
        options["alpha"] = 1.0

    else:

        options["C"] = 1.0

    estimator = LogisticRegression(**options)

    return build_model_pipeline(
        estimator=estimator,
        feature_set=feature_set,
        scale_numeric=True
    )


def extract_coefficients(
    pipeline,
    feature_set,
    fold
):
    """
    Extract fitted Logistic Regression coefficients.

    Numerical coefficients are also converted
    into original measurement units.
    """

    preprocessor = pipeline.named_steps[
        "preprocessor"
    ]

    model = pipeline.named_steps["model"]

    transformed_names = (
        preprocessor.get_feature_names_out()
    )

    coefficients = model.coef_[0]

    if len(transformed_names) != len(coefficients):
        raise ValueError(
            "Coefficient/feature length mismatch."
        )

    numerical, _ = get_feature_types(feature_set)

    numeric_scales = {}

    if numerical:

        scaler = (
            preprocessor
            .named_transformers_["numeric"]
            .named_steps["scaler"]
        )

        numeric_scales = dict(
            zip(numerical, scaler.scale_)
        )

    rows = []

    for name, coefficient in zip(
        transformed_names,
        coefficients
    ):

        is_numeric = name.startswith(
            "numeric__"
        )

        raw_name = name.split("__", 1)[1]

        original_coefficient = np.nan
        original_odds_ratio = np.nan
        half_hour_odds_ratio = np.nan

        if is_numeric:

            original_coefficient = (
                coefficient / numeric_scales[raw_name]
            )

            original_odds_ratio = np.exp(
                original_coefficient
            )

            if raw_name == "Sleep Duration":

                half_hour_odds_ratio = np.exp(
                    original_coefficient * 0.5
                )

        rows.append({

            "Feature_Set": feature_set,

            "Fold": fold,

            "Feature": name,

            "Feature_Type": (
                "Numerical"
                if is_numeric
                else "Categorical"
            ),

            "Coefficient": float(coefficient),

            "Original_Unit_Coefficient": float(
                original_coefficient
            ),

            "Original_Unit_Odds_Ratio": float(
                original_odds_ratio
            ),

            "Sleep_Half_Hour_Odds_Ratio": float(
                half_hour_odds_ratio
            )
        })

    return pd.DataFrame(rows)


def summarize_coefficients(coefficients):
    """
    Descriptive stability summaries.

    Missing categorical levels are not treated
    as zero-valued coefficients.
    """

    result = coefficients.groupby([
        "Feature_Set",
        "Feature",
        "Feature_Type"
    ]).agg(

        Folds_Present=("Fold", "nunique"),

        Coefficient_Mean=("Coefficient", "mean"),

        Coefficient_SD=("Coefficient", "std"),

        Coefficient_Min=("Coefficient", "min"),

        Coefficient_Max=("Coefficient", "max"),

        Positive_Fraction=(
            "Coefficient",
            lambda x: float((x > 0).mean())
        ),

        Negative_Fraction=(
            "Coefficient",
            lambda x: float((x < 0).mean())
        ),

        Original_Coefficient_Mean=(
            "Original_Unit_Coefficient",
            "mean"
        ),

        Original_Coefficient_SD=(
            "Original_Unit_Coefficient",
            "std"
        )

    ).reset_index()

    result["Sign_Consistency"] = result[
        [
            "Positive_Fraction",
            "Negative_Fraction"
        ]
    ].max(axis=1)

    result["Geometric_Mean_Original_OR"] = np.exp(
        result["Original_Coefficient_Mean"]
    )

    return result


def get_minimal_equation(pipeline):
    """
    Convert a fitted minimal LR model into:

    z = intercept + beta_sleep * sleep_hours
                  + beta_stress * stress_score
    """

    preprocessor = pipeline.named_steps[
        "preprocessor"
    ]

    model = pipeline.named_steps["model"]

    scaler = (
        preprocessor
        .named_transformers_["numeric"]
        .named_steps["scaler"]
    )

    names, _ = get_feature_types("minimal")

    beta_original = (
        model.coef_[0] / scaler.scale_
    )

    intercept_original = (
        model.intercept_[0]
        - np.dot(
            beta_original,
            scaler.mean_
        )
    )

    coefficients = dict(
        zip(names, beta_original)
    )

    return {

        "Intercept": float(intercept_original),

        "Sleep_Coefficient": float(
            coefficients["Sleep Duration"]
        ),

        "Stress_Coefficient": float(
            coefficients["Stress Level"]
        ),

        "Sleep_OR_Per_Half_Hour": float(
            np.exp(
                coefficients["Sleep Duration"] * 0.5
            )
        ),

        "Stress_OR_Per_Point": float(
            np.exp(
                coefficients["Stress Level"]
            )
        )
    }
