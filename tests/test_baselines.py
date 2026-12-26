
import pytest

from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from sleepwise.models.baselines import (
    BASELINE_SPECS,
    build_baseline,
    get_baseline_features
)

from sleepwise.features.specification import (
    FORBIDDEN_FEATURES
)


def test_baseline_count():

    assert len(BASELINE_SPECS) == 7


def test_all_baselines_are_pipelines():

    for name in BASELINE_SPECS:

        model = build_baseline(name)

        assert isinstance(
            model,
            Pipeline
        )


def test_dummy_configuration():

    model = build_baseline(
        "M0_dummy"
    )

    estimator = model.named_steps[
        "model"
    ]

    assert isinstance(
        estimator,
        DummyClassifier
    )

    assert estimator.strategy == "prior"


def test_logistic_configuration():

    model = build_baseline(
        "M4_full"
    )

    estimator = model.named_steps[
        "model"
    ]

    assert isinstance(
        estimator,
        LogisticRegression
    )

    assert estimator.C == 1.0


def test_tree_configuration():

    model = build_baseline(
        "M6_tree"
    )

    estimator = model.named_steps[
        "model"
    ]

    assert isinstance(
        estimator,
        DecisionTreeClassifier
    )

    assert estimator.max_depth == 3

    assert estimator.min_samples_leaf == 5


def test_single_feature_models():

    assert get_baseline_features(
        "M1_sleep_only"
    ) == ["Sleep Duration"]

    assert get_baseline_features(
        "M2_stress_only"
    ) == ["Stress Level"]


def test_no_forbidden_baseline_features():

    for name in BASELINE_SPECS:

        features = set(
            get_baseline_features(name)
        )

        assert not (
            features & FORBIDDEN_FEATURES
        )


def test_unknown_baseline():

    with pytest.raises(ValueError):

        build_baseline(
            "unknown_model"
        )


def test_fresh_model_instances():

    first = build_baseline(
        "M3_minimal"
    )

    second = build_baseline(
        "M3_minimal"
    )

    assert first is not second

    assert (

        first.named_steps["model"]

        is not

        second.named_steps["model"]
    )
