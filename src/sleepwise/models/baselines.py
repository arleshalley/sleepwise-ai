
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from sleepwise.config import RANDOM_STATE

from sleepwise.features.preprocessing import (
    build_model_pipeline
)

from sleepwise.features.specification import (
    get_feature_set
)


BASELINE_SPECS = {

    "M0_dummy": {
        "estimator": "dummy",
        "feature_set": "full",
        "scale_numeric": False
    },

    "M1_sleep_only": {
        "estimator": "logistic",
        "feature_set": "sleep_only",
        "scale_numeric": True
    },

    "M2_stress_only": {
        "estimator": "logistic",
        "feature_set": "stress_only",
        "scale_numeric": True
    },

    "M3_minimal": {
        "estimator": "logistic",
        "feature_set": "minimal",
        "scale_numeric": True
    },

    "M4_full": {
        "estimator": "logistic",
        "feature_set": "full",
        "scale_numeric": True
    },

    "M5_reduced": {
        "estimator": "logistic",
        "feature_set": "reduced",
        "scale_numeric": True
    },

    "M6_tree": {
        "estimator": "tree",
        "feature_set": "full",
        "scale_numeric": False
    }
}


def build_baseline(
    model_name,
    random_state=RANDOM_STATE
):
    """
    Build a fresh baseline model pipeline.
    """

    if model_name not in BASELINE_SPECS:
        raise ValueError(
            f"Unknown baseline model: {model_name}"
        )

    spec = BASELINE_SPECS[model_name]

    estimator_name = spec["estimator"]

    if estimator_name == "dummy":

        estimator = DummyClassifier(
            strategy="prior",
            random_state=random_state
        )

    elif estimator_name == "logistic":

        estimator = LogisticRegression(
            C=1.0,
            solver="lbfgs",
            max_iter=2000,
            random_state=random_state
        )

    elif estimator_name == "tree":

        estimator = DecisionTreeClassifier(
            criterion="gini",
            max_depth=3,
            min_samples_leaf=5,
            random_state=random_state
        )

    else:

        raise ValueError(
            f"Unsupported estimator: {estimator_name}"
        )

    return build_model_pipeline(
        estimator=estimator,
        feature_set=spec["feature_set"],
        scale_numeric=spec["scale_numeric"]
    )


def get_baseline_features(model_name):
    """
    Return the raw predictor names for a model.
    """

    if model_name not in BASELINE_SPECS:
        raise ValueError(
            f"Unknown baseline model: {model_name}"
        )

    feature_set = BASELINE_SPECS[
        model_name
    ]["feature_set"]

    return get_feature_set(feature_set)
