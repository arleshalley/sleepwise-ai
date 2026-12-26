
import numpy as np
import pandas as pd
import pytest

from sklearn.linear_model import LogisticRegression

from sleepwise.evaluation.runner import (
    evaluate_model,
    summarize_fold_metrics
)

from sleepwise.evaluation.splitters import (
    generate_splits
)


@pytest.fixture
def sample_data():

    X = pd.DataFrame({

        "Feature": np.arange(
            20, dtype=float
        )
    })

    y = pd.Series(
        [0, 1] * 10
    )

    splits = list(
        generate_splits(
            X, y,
            n_splits=5
        )
    )

    return X, y, splits


def test_runner_output(sample_data):

    X, y, splits = sample_data

    folds, oof, pooled = evaluate_model(

        estimator=LogisticRegression(),

        X=X,

        y=y,

        splits=splits,

        model_name="test_model",

        experiment_name="test_experiment"
    )

    assert len(folds) == 5

    assert len(oof) == 20

    assert pooled["Observations"] == 20

    assert oof["Row_Index"].is_unique


def test_oof_probabilities(sample_data):

    X, y, splits = sample_data

    _, oof, _ = evaluate_model(

        LogisticRegression(),

        X, y, splits,

        "test_model",

        "test_experiment"
    )

    assert np.isfinite(
        oof["Probability"]
    ).all()

    assert oof["Probability"].between(
        0, 1
    ).all()


def test_pooled_confusion_total(sample_data):

    X, y, splits = sample_data

    _, _, pooled = evaluate_model(

        LogisticRegression(),

        X, y, splits,

        "test_model",

        "test_experiment"
    )

    total = (

        pooled["TN"]

        + pooled["FP"]

        + pooled["FN"]

        + pooled["TP"]
    )

    assert total == len(y)


def test_runner_does_not_fit_original(
    sample_data
):

    X, y, splits = sample_data

    model = LogisticRegression()

    evaluate_model(

        model,

        X, y, splits,

        "test_model",

        "test_experiment"
    )

    assert not hasattr(
        model,
        "coef_"
    )


def test_fold_summary(sample_data):

    X, y, splits = sample_data

    folds, _, _ = evaluate_model(

        LogisticRegression(),

        X, y, splits,

        "test_model",

        "test_experiment"
    )

    summary = summarize_fold_metrics(
        folds
    )

    assert len(summary) == 1

    assert "ROC_AUC_mean" in summary.columns

    assert "ROC_AUC_std" in summary.columns


def test_incomplete_oof_coverage(
    sample_data
):

    X, y, splits = sample_data

    with pytest.raises(
        ValueError,
        match="exactly one"
    ):

        evaluate_model(

            LogisticRegression(),

            X, y, splits[:-1],

            "test_model",

            "test_experiment"
        )


def test_runner_rejects_row_overlap(
    sample_data
):

    X, y, _ = sample_data

    invalid_splits = [

        (
            np.array([0, 1, 2, 3]),
            np.array([2, 3, 4, 5])
        )
    ]

    with pytest.raises(
        ValueError,
        match="overlap"
    ):

        evaluate_model(

            LogisticRegression(),

            X, y, invalid_splits,

            "test_model",

            "test_experiment"
        )


def test_runner_rejects_group_overlap(
    sample_data
):

    X, y, splits = sample_data

    groups = pd.Series(
        np.zeros(len(X), dtype=int)
    )

    with pytest.raises(
        ValueError,
        match="Group leakage"
    ):

        evaluate_model(

            LogisticRegression(),

            X, y, splits,

            "test_model",

            "test_experiment",

            groups=groups
        )
