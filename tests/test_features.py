
import numpy as np
import pandas as pd
import pytest

from sklearn.linear_model import LogisticRegression

from sleepwise.features.specification import (
    FEATURE_SETS,
    FORBIDDEN_FEATURES,
    get_feature_set
)

from sleepwise.features.preprocessing import (
    build_preprocessor,
    build_model_pipeline
)


@pytest.fixture
def sample_data():

    return pd.DataFrame({

        "Age": [30, 40, 50, 45],

        "Sleep Duration": [
            6.0, 7.5, 8.0, 6.5
        ],

        "Physical Activity Level": [
            30, 60, 90, 45
        ],

        "Stress Level": [8, 4, 3, 7],

        "Systolic_BP": [
            120, 125, 130, 135
        ],

        "Diastolic_BP": [
            80, 82, 85, 88
        ],

        "Heart Rate": [78, 68, 65, 75],

        "Daily Steps": [
            4000, 7000, 9000, 5000
        ],

        "Gender": [
            "Male", "Female", "Male", "Female"
        ],

        "Occupation": [
            "Doctor", "Nurse", "Engineer", "Doctor"
        ],

        "BMI Category": [
            "Normal", "Normal", "Overweight", "Obese"
        ]
    })


def test_feature_set_count():
    
    assert len(FEATURE_SETS) == 7


def test_full_feature_count():

    assert len(get_feature_set("full")) == 11


def test_reduced_feature_count():

    assert len(get_feature_set("reduced")) == 9


def test_minimal_feature_count():

    assert len(get_feature_set("minimal")) == 2


def test_no_forbidden_features():

    for name in FEATURE_SETS:

        features = set(get_feature_set(name))

        assert not features.intersection(
            FORBIDDEN_FEATURES
        )


def test_invalid_feature_set():

    with pytest.raises(ValueError):
        get_feature_set("invalid")


def test_preprocessor_output(sample_data):

    preprocessor = build_preprocessor("full")

    transformed = preprocessor.fit_transform(
        sample_data
    )

    assert transformed.shape[0] == len(sample_data)

    assert np.isfinite(transformed).all()


def test_minimal_preprocessor(sample_data):

    preprocessor = build_preprocessor("minimal")

    transformed = preprocessor.fit_transform(
        sample_data
    )

    assert transformed.shape == (4, 2)


def test_unseen_category(sample_data):

    preprocessor = build_preprocessor("full")

    preprocessor.fit(sample_data)

    unseen = sample_data.iloc[[0]].copy()

    unseen["Occupation"] = "Unknown Occupation"

    transformed = preprocessor.transform(unseen)

    assert np.isfinite(transformed).all()


def test_scaler_training_only():

    train = pd.DataFrame({
        "Sleep Duration": [6.0, 8.0],
        "Stress Level": [4, 6]
    })

    test = pd.DataFrame({
        "Sleep Duration": [10.0],
        "Stress Level": [9]
    })

    preprocessor = build_preprocessor("minimal")

    preprocessor.fit(train)

    scaler = (
        preprocessor
        .named_transformers_["numeric"]
        .named_steps["scaler"]
    )

    np.testing.assert_allclose(
        scaler.mean_,
        [7.0, 5.0]
    )

    transformed = preprocessor.transform(test)

    np.testing.assert_allclose(
        transformed,
        [[3.0, 4.0]]
    )

    np.testing.assert_allclose(
        scaler.mean_,
        [7.0, 5.0]
    )


def test_model_pipeline(sample_data):

    y = np.array([1, 0, 0, 1])

    pipeline = build_model_pipeline(
        estimator=LogisticRegression(
            max_iter=1000
        ),
        feature_set="full"
    )

    pipeline.fit(sample_data, y)

    probabilities = pipeline.predict_proba(
        sample_data
    )

    assert probabilities.shape == (4, 2)

    np.testing.assert_allclose(
        probabilities.sum(axis=1),
        np.ones(4)
    )
