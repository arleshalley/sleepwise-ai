
import numpy as np
import pandas as pd
import pytest

from sleepwise.evaluation.splitters import (
    generate_splits
)

from sleepwise.evaluation.leakage import (
    calculate_profile_overlap
)

from sleepwise.evaluation.grouping import (
    create_near_duplicate_groups
)


@pytest.fixture
def sample_data():

    return pd.DataFrame({

        "Age": np.arange(20),

        "Target": [
            0, 0, 1, 1
        ] * 5,

        "Group": np.repeat(
            np.arange(10),
            2
        )
    })


def test_stratified_split(sample_data):

    X = sample_data[["Age"]]

    y = sample_data["Target"]

    splits = list(
        generate_splits(X, y)
    )

    assert len(splits) == 5

    for train, val in splits:

        assert not (
            set(train) & set(val)
        )

        assert y.iloc[train].nunique() == 2
        assert y.iloc[val].nunique() == 2


def test_group_split(sample_data):

    X = sample_data[["Age"]]

    y = sample_data["Target"]

    groups = sample_data["Group"]

    splits = list(
        generate_splits(
            X, y, groups
        )
    )

    assert len(splits) == 5

    for train, val in splits:

        assert not (
            set(groups.iloc[train])
            & set(groups.iloc[val])
        )


def test_complete_validation_coverage(
    sample_data
):

    splits = list(
        generate_splits(
            sample_data[["Age"]],
            sample_data["Target"]
        )
    )

    validation_indices = np.concatenate([
        val for _, val in splits
    ])

    assert sorted(
        validation_indices.tolist()
    ) == list(range(len(sample_data)))


def test_reproducible_splits(sample_data):

    X = sample_data[["Age"]]

    y = sample_data["Target"]

    first = list(generate_splits(X, y))

    second = list(generate_splits(X, y))

    for (t1, v1), (t2, v2) in zip(
        first, second
    ):

        np.testing.assert_array_equal(t1, t2)
        np.testing.assert_array_equal(v1, v2)


def test_exact_profile_overlap():

    train = pd.DataFrame({
        "Age": [30, 40, 50]
    })

    val = pd.DataFrame({
        "Age": [30, 30, 60, 70]
    })

    result = calculate_profile_overlap(
        train,
        val,
        ["Age"]
    )

    assert result["Shared_Profiles"] == 1

    assert (
        result["Exposed_Validation_Rows"]
        == 2
    )

    assert (
        result["Exposed_Validation_Percentage"]
        == 50.0
    )


def test_zero_profile_overlap():

    train = pd.DataFrame({
        "Age": [30, 40]
    })

    val = pd.DataFrame({
        "Age": [50, 60]
    })

    result = calculate_profile_overlap(
        train,
        val,
        ["Age"]
    )

    assert result["Shared_Profiles"] == 0


def test_near_duplicate_grouping():

    df = pd.DataFrame({

        "Age": [35, 35, 35, 50],

        "Sleep Duration": [
            7.0, 7.1, 7.2, 8.0
        ],

        "Gender": [
            "Male", "Male",
            "Female", "Male"
        ]
    })

    groups, links = (
        create_near_duplicate_groups(
            df,
            threshold=1.0,
            features=[
                "Age",
                "Sleep Duration",
                "Gender"
            ]
        )
    )

    assert groups.iloc[0] == groups.iloc[1]

    assert groups.iloc[0] != groups.iloc[2]

    assert groups.iloc[0] != groups.iloc[3]

    assert links == 1


def test_connected_component_chaining():

    df = pd.DataFrame({
        "Sleep Duration": [
            7.0, 7.2, 7.4
        ]
    })

    groups, links = (
        create_near_duplicate_groups(
            df,
            threshold=1.0,
            features=["Sleep Duration"]
        )
    )

    assert groups.nunique() == 1

    assert links == 2


def test_invalid_grouping_threshold():

    df = pd.DataFrame({
        "Age": [30, 31]
    })

    with pytest.raises(ValueError):

        create_near_duplicate_groups(
            df,
            threshold=0,
            features=["Age"]
        )


def test_grouping_without_target():

    df = pd.DataFrame({
        "Age": [30, 31, 50],
        "Target": [0, 1, 0]
    })

    first, _ = (
        create_near_duplicate_groups(
            df,
            features=["Age"]
        )
    )

    df["Target"] = [1, 0, 1]

    second, _ = (
        create_near_duplicate_groups(
            df,
            features=["Age"]
        )
    )

    pd.testing.assert_series_equal(
        first,
        second
    )
