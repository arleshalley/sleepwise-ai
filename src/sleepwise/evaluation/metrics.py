
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    log_loss,
    confusion_matrix
)


METRIC_NAMES = [
    "Accuracy",
    "Balanced_Accuracy",
    "Precision",
    "Recall",
    "Specificity",
    "F1",
    "ROC_AUC",
    "Average_Precision",
    "Brier_Score",
    "Log_Loss"
]


def calculate_binary_metrics(
    y_true,
    y_probability,
    threshold=0.5
):
    """
    Calculate binary classification metrics.

    Positive class:
        1 = Lower reported sleep quality.
    """

    y_true = np.asarray(y_true)

    y_probability = np.asarray(
        y_probability,
        dtype=float
    )

    if (
        y_true.ndim != 1
        or y_probability.ndim != 1
    ):
        raise ValueError(
            "Inputs must be one-dimensional."
        )

    if len(y_true) != len(y_probability):
        raise ValueError(
            "Input lengths do not match."
        )

    if len(y_true) == 0:
        raise ValueError(
            "Inputs cannot be empty."
        )

    if not np.isin(y_true, [0, 1]).all():
        raise ValueError(
            "Target must contain binary labels."
        )

    if np.unique(y_true).size != 2:
        raise ValueError(
            "Both target classes are required."
        )

    if not np.isfinite(y_probability).all():
        raise ValueError(
            "Probabilities must be finite."
        )

    if (
        (y_probability < 0).any()
        or (y_probability > 1).any()
    ):
        raise ValueError(
            "Probabilities must be between 0 and 1."
        )

    if not 0 < threshold < 1:
        raise ValueError(
            "Threshold must be between 0 and 1."
        )

    y_pred = (
        y_probability >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else 0.0
    )

    return {

        "Accuracy": float(
            accuracy_score(y_true, y_pred)
        ),

        "Balanced_Accuracy": float(
            balanced_accuracy_score(
                y_true, y_pred
            )
        ),

        "Precision": float(
            precision_score(
                y_true,
                y_pred,
                zero_division=0
            )
        ),

        "Recall": float(
            recall_score(
                y_true,
                y_pred,
                zero_division=0
            )
        ),

        "Specificity": float(specificity),

        "F1": float(
            f1_score(
                y_true,
                y_pred,
                zero_division=0
            )
        ),

        "ROC_AUC": float(
            roc_auc_score(
                y_true,
                y_probability
            )
        ),

        "Average_Precision": float(
            average_precision_score(
                y_true,
                y_probability
            )
        ),

        "Brier_Score": float(
            brier_score_loss(
                y_true,
                y_probability
            )
        ),

        "Log_Loss": float(
            log_loss(
                y_true,
                y_probability,
                labels=[0, 1]
            )
        ),

        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp)
    }
