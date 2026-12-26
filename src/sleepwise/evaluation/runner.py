
import numpy as np
import pandas as pd

from sklearn.base import clone

from sleepwise.evaluation.metrics import (
    calculate_binary_metrics,
    METRIC_NAMES
)

from sleepwise.evaluation.leakage import (
    calculate_profile_overlap,
    profile_keys
)


def evaluate_model(
    estimator,
    X,
    y,
    splits,
    model_name,
    experiment_name,
    groups=None,
    threshold=0.5
):
    """
    Evaluate a model using predefined CV splits.

    Returns:
        fold_results
        oof_predictions
        pooled_metrics
    """

    X = X.reset_index(drop=True)

    y = y.reset_index(drop=True)

    if len(X) != len(y):
        raise ValueError(
            "X and y lengths do not match."
        )

    if groups is not None:

        groups = groups.reset_index(
            drop=True
        )

        if len(groups) != len(X):
            raise ValueError(
                "Invalid group length."
            )

    n = len(X)

    oof_probability = np.full(
        n, np.nan
    )

    oof_fold = np.full(
        n, -1, dtype=int
    )

    oof_exposed = np.zeros(
        n, dtype=bool
    )

    coverage = np.zeros(
        n, dtype=int
    )

    fold_results = []

    for fold, (
        train_idx,
        val_idx
    ) in enumerate(splits, start=1):

        train_idx = np.asarray(
            train_idx, dtype=int
        )

        val_idx = np.asarray(
            val_idx, dtype=int
        )

        if set(train_idx) & set(val_idx):
            raise ValueError(
                "Train-validation overlap."
            )

        if (
            len(np.unique(train_idx))
            != len(train_idx)
            or len(np.unique(val_idx))
            != len(val_idx)
        ):
            raise ValueError(
                "Repeated indices within a fold."
            )

        if (
            (train_idx < 0).any()
            or (val_idx < 0).any()
            or (train_idx >= n).any()
            or (val_idx >= n).any()
        ):
            raise ValueError(
                "Fold indices out of range."
            )

        if (
            y.iloc[train_idx].nunique() != 2
            or y.iloc[val_idx].nunique() != 2
        ):
            raise ValueError(
                "Both classes required in every fold."
            )

        if groups is not None:

            train_groups = set(
                groups.iloc[train_idx]
            )

            val_groups = set(
                groups.iloc[val_idx]
            )

            if train_groups & val_groups:
                raise ValueError(
                    "Group leakage detected."
                )

        X_train = X.iloc[train_idx]

        X_val = X.iloc[val_idx]

        y_train = y.iloc[train_idx]

        y_val = y.iloc[val_idx]

        model = clone(estimator)

        model.fit(
            X_train,
            y_train
        )

        positive_index = np.flatnonzero(
            model.classes_ == 1
        )

        if len(positive_index) != 1:
            raise ValueError(
                "Positive class not found."
            )

        probability = model.predict_proba(
            X_val
        )[:, positive_index[0]]

        metrics = calculate_binary_metrics(
            y_val,
            probability,
            threshold=threshold
        )

        features = X.columns.tolist()

        overlap = calculate_profile_overlap(
            X_train,
            X_val,
            features
        )

        train_keys = set(
            profile_keys(
                X_train,
                features
            )
        )

        exposed = profile_keys(
            X_val,
            features
        ).isin(train_keys).to_numpy()

        oof_probability[val_idx] = (
            probability
        )

        oof_fold[val_idx] = fold

        oof_exposed[val_idx] = exposed

        coverage[val_idx] += 1

        fold_results.append({

            "Experiment": experiment_name,

            "Model": model_name,

            "Fold": fold,

            "Training_Rows": len(train_idx),

            "Validation_Rows": len(val_idx),

            "Validation_Positive":
                int(y_val.sum()),

            "Exposure_Percentage":
                overlap[
                    "Exposed_Validation_Percentage"
                ],

            **metrics
        })

    if not np.all(coverage == 1):
        raise ValueError(
            "Every row must receive exactly "
            "one out-of-fold prediction."
        )

    if not np.isfinite(
        oof_probability
    ).all():
        raise ValueError(
            "Incomplete OOF probabilities."
        )

    oof_prediction = (
        oof_probability >= threshold
    ).astype(int)

    oof_df = pd.DataFrame({

        "Experiment": experiment_name,

        "Model": model_name,

        "Row_Index": np.arange(n),

        "Fold": oof_fold,

        "Actual": y.to_numpy(),

        "Probability": oof_probability,

        "Prediction": oof_prediction,

        "Profile_Exposed": oof_exposed
    })

    if groups is not None:

        oof_df["Group"] = (
            groups.to_numpy()
        )

    pooled = {

        "Experiment": experiment_name,

        "Model": model_name,

        "Observations": n,

        "Pooled_Exposure_Percentage":
            float(
                100 * oof_exposed.mean()
            ),

        **calculate_binary_metrics(
            y,
            oof_probability,
            threshold=threshold
        )
    }

    return (
        pd.DataFrame(fold_results),
        oof_df,
        pooled
    )


def summarize_fold_metrics(fold_df):
    """
    Calculate fold-level mean and standard
    deviation for each experimental combination.
    """

    summary = fold_df.groupby(
        ["Experiment", "Model"]
    )[METRIC_NAMES].agg(
        ["mean", "std"]
    )

    summary.columns = [
        f"{metric}_{statistic}"
        for metric, statistic
        in summary.columns
    ]

    return summary.reset_index()
