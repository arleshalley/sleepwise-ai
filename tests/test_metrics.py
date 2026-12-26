
import numpy as np
import pytest

from sleepwise.evaluation.metrics import (
    calculate_binary_metrics,
    METRIC_NAMES
)


def test_metric_count():

    assert len(METRIC_NAMES) == 10


def test_perfect_predictions():

    y = [0, 0, 1, 1]

    p = [0.0, 0.0, 1.0, 1.0]

    result = calculate_binary_metrics(
        y, p
    )

    assert result["Accuracy"] == 1.0

    assert result["ROC_AUC"] == 1.0

    assert result["F1"] == 1.0

    assert result["Brier_Score"] == 0.0

    assert result["Log_Loss"] < 1e-10


def test_constant_predictions():

    y = [0, 0, 0, 1]

    p = [0.25] * 4

    result = calculate_binary_metrics(
        y, p
    )

    assert result["Accuracy"] == 0.75

    assert result["Recall"] == 0.0

    assert result["Specificity"] == 1.0

    assert result["Balanced_Accuracy"] == 0.5

    assert result["ROC_AUC"] == 0.5

    assert result["Average_Precision"] == 0.25


def test_confusion_matrix_counts():

    y = [0, 0, 1, 1]

    p = [0.1, 0.8, 0.2, 0.9]

    result = calculate_binary_metrics(
        y, p
    )

    assert result["TN"] == 1

    assert result["FP"] == 1

    assert result["FN"] == 1

    assert result["TP"] == 1


def test_brier_score():

    result = calculate_binary_metrics(

        [0, 1],

        [0.2, 0.8]
    )

    assert result[
        "Brier_Score"
    ] == pytest.approx(0.04)


def test_threshold_behavior():

    y = [0, 1]

    p = [0.4, 0.6]

    default = calculate_binary_metrics(
        y, p,
        threshold=0.5
    )

    high = calculate_binary_metrics(
        y, p,
        threshold=0.7
    )

    assert default["Recall"] == 1.0

    assert high["Recall"] == 0.0

    assert (

        default["ROC_AUC"]

        == high["ROC_AUC"]
    )


def test_invalid_probabilities():

    with pytest.raises(ValueError):

        calculate_binary_metrics(

            [0, 1],

            [-0.1, 1.1]
        )


def test_nonfinite_probabilities():

    with pytest.raises(ValueError):

        calculate_binary_metrics(

            [0, 1],

            [np.nan, 0.8]
        )


def test_mismatched_lengths():

    with pytest.raises(ValueError):

        calculate_binary_metrics(

            [0, 1],

            [0.5]
        )


def test_single_class_rejected():

    with pytest.raises(ValueError):

        calculate_binary_metrics(

            [0, 0],

            [0.1, 0.2]
        )
