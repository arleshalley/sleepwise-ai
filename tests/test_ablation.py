
import numpy as np
import pandas as pd
import pytest

from sklearn.pipeline import Pipeline

from sleepwise.evaluation.feature_groups import (
    create_exact_groups,
    merge_group_partitions,
    build_feature_specific_groups,
    describe_groups,
    check_group_feasibility
)

from sleepwise.models.ablation import (
    build_ablation_model,
    extract_coefficients,
    summarize_coefficients,
    get_minimal_equation
)


def test_exact_groups():

    data = pd.DataFrame({

        "Sleep Duration": [
            6.0, 6.0, 7.0, 6.0
        ],

        "Stress Level": [
            7, 7, 4, 8
        ]
    })

    groups = create_exact_groups(

        data,

        ["Sleep Duration", "Stress Level"]
    )

    assert groups.nunique() == 3

    assert groups.iloc[0] == groups.iloc[1]

    assert groups.iloc[0] != groups.iloc[3]


def test_exact_groups_ignore_target():

    data = pd.DataFrame({

        "Age": [30, 30, 40],

        "Target": [0, 1, 0]
    })

    first = create_exact_groups(
        data, ["Age"]
    )

    data["Target"] = [1, 0, 1]

    second = create_exact_groups(
        data, ["Age"]
    )

    pd.testing.assert_series_equal(
        first,
        second
    )


def test_merge_chaining():

    base = pd.Series([0, 0, 1, 2])

    additional = pd.Series([0, 1, 1, 2])

    merged = merge_group_partitions(
        base,
        additional
    )

    assert merged.nunique() == 2

    assert merged.iloc[0] == merged.iloc[1]

    assert merged.iloc[1] == merged.iloc[2]

    assert merged.iloc[2] != merged.iloc[3]


def test_merge_rejects_length_mismatch():

    with pytest.raises(ValueError):

        merge_group_partitions(

            pd.Series([0, 1]),

            pd.Series([0, 1, 2])
        )


def test_merge_rejects_index_mismatch():

    with pytest.raises(ValueError):

        merge_group_partitions(

            pd.Series([0, 1], index=[0, 1]),

            pd.Series([0, 1], index=[1, 2])
        )


def test_exact_feature_group_preserves_base():

    data = pd.DataFrame({
        "Age": [30, 31, 31, 50]
    })

    base = pd.Series([0, 0, 1, 2])

    groups = build_feature_specific_groups(

        data,

        ["Age"],

        base,

        mode="exact"
    )

    assert groups.nunique() == 2

    assert groups.iloc[0] == groups.iloc[1]

    assert groups.iloc[1] == groups.iloc[2]

    assert groups.iloc[2] != groups.iloc[3]


def test_near_feature_group():

    data = pd.DataFrame({

        "Sleep Duration": [
            6.0, 6.2, 7.5, 7.6
        ]
    })

    base = pd.Series([0, 1, 2, 3])

    groups = build_feature_specific_groups(

        data,

        ["Sleep Duration"],

        base,

        mode="near",

        threshold=1.0
    )

    assert groups.nunique() == 2

    assert groups.iloc[0] == groups.iloc[1]

    assert groups.iloc[2] == groups.iloc[3]

    assert groups.iloc[0] != groups.iloc[2]


def test_group_count_infeasible():

    groups = pd.Series([0, 0, 1, 1])

    y = pd.Series([0, 1, 0, 1])

    with pytest.raises(
        ValueError,
        match="Fewer groups"
    ):

        check_group_feasibility(
            groups, y, n_splits=5
        )


def test_class_group_count_infeasible():

    groups = pd.Series(np.arange(8))

    y = pd.Series([1, 1, 0, 0, 0, 0, 0, 0])

    with pytest.raises(
        ValueError,
        match="class 1"
    ):

        check_group_feasibility(
            groups, y, n_splits=5
        )


def test_mixed_label_groups():

    groups = pd.Series([0, 0, 1, 1])

    y = pd.Series([0, 1, 1, 1])

    result = describe_groups(groups, y)

    assert result["Mixed_Target_Groups"] == 1

    assert result["Groups"] == 2


def test_feasible_groups():

    groups = pd.Series(np.arange(10))

    y = pd.Series([0] * 5 + [1] * 5)

    result = check_group_feasibility(

        groups,

        y,

        n_splits=5
    )

    assert result["Groups"] == 10

    assert result["Class_0_Groups"] == 5

    assert result["Class_1_Groups"] == 5


def test_ablation_models():

    feature_sets = [

        "full",

        "reduced",

        "no_occupation",

        "no_sleep_stress",

        "minimal",

        "sleep_only",

        "stress_only"
    ]

    for feature_set in feature_sets:

        model = build_ablation_model(
            feature_set
        )

        assert isinstance(model, Pipeline)


@pytest.fixture
def fitted_minimal_model():

    X = pd.DataFrame({

        "Sleep Duration": [
            6.0, 6.2, 6.5, 6.8,
            7.1, 7.5, 7.8, 8.0
        ],

        "Stress Level": [
            8, 7, 7, 6,
            5, 4, 4, 3
        ]
    })

    y = pd.Series([
        1, 1, 1, 0, 1, 0, 0, 0
    ])

    model = build_ablation_model(
        "minimal"
    )

    model.fit(X, y)

    return model, X


def test_minimal_equation_parity(
    fitted_minimal_model
):

    model, X = fitted_minimal_model

    equation = get_minimal_equation(model)

    logits = (

        equation["Intercept"]

        + equation["Sleep_Coefficient"]
        * X["Sleep Duration"].to_numpy()

        + equation["Stress_Coefficient"]
        * X["Stress Level"].to_numpy()
    )

    np.testing.assert_allclose(

        logits,

        model.decision_function(X),

        rtol=1e-10,

        atol=1e-10
    )

    probability = 1 / (1 + np.exp(-logits))

    np.testing.assert_allclose(

        probability,

        model.predict_proba(X)[:, 1],

        rtol=1e-10,

        atol=1e-10
    )


def test_coefficient_stability(
    fitted_minimal_model
):

    model, _ = fitted_minimal_model

    first = extract_coefficients(

        model,

        "minimal",

        fold=1
    )

    second = extract_coefficients(

        model,

        "minimal",

        fold=2
    )

    coefficients = pd.concat(
        [first, second],
        ignore_index=True
    )

    summary = summarize_coefficients(
        coefficients
    )

    assert len(summary) == 2

    assert (summary["Folds_Present"] == 2).all()

    np.testing.assert_allclose(
        summary["Coefficient_SD"],
        [0.0, 0.0]
    )

    np.testing.assert_allclose(
        summary["Sign_Consistency"],
        [1.0, 1.0]
    )


def test_missing_grouping_values():

    data = pd.DataFrame({

        "Age": [30, np.nan, 40]
    })

    with pytest.raises(
        ValueError,
        match="Missing"
    ):

        create_exact_groups(
            data,
            ["Age"]
        )
