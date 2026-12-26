
import numpy as np
import pandas as pd

from sleepwise import data
from sleepwise.features.specification import (
    NUMERICAL_FEATURES,
    CATEGORICAL_FEATURES
)


DEFAULT_TOLERANCES = {
    "Age": 1.0,
    "Sleep Duration": 0.2,
    "Physical Activity Level": 5.0,
    "Stress Level": 1.0,
    "Systolic_BP": 3.0,
    "Diastolic_BP": 3.0,
    "Heart Rate": 2.0,
    "Daily Steps": 500.0
}


def create_near_duplicate_groups(
    data,
    threshold=1.0,
    features=None
):
    """
    Construct connected components of similar
    predictor profiles without using target labels.
    """

    if threshold <= 0:
        raise ValueError(
            "Threshold must be positive."
        )

    if features is None:
        features = (
            NUMERICAL_FEATURES
            + CATEGORICAL_FEATURES
        )

    numerical = [
        f for f in features
        if f in NUMERICAL_FEATURES
    ]

    categorical = [
        f for f in features
        if f in CATEGORICAL_FEATURES
    ]

    if set(features) != set(
        numerical + categorical
    ):
        raise ValueError(
            "Unsupported grouping features."
        )

    if data[features].isna().any().any():
        raise ValueError(
            "Missing grouping values detected."
        )

    n = len(data)

    if n == 0:
        raise ValueError("Dataset is empty.")

    parent = np.arange(n)

    def find(i):

        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]

        return i

    def union(i, j):

        root_i = find(i)
        root_j = find(j)

        if root_i != root_j:
            parent[root_j] = root_i

    numeric_values = data[
        numerical
    ].to_numpy(dtype=float)

    tolerances = np.array([
        DEFAULT_TOLERANCES[f]
        for f in numerical
    ])

    if not np.isfinite(numeric_values).all():
        raise ValueError(
            "Non-finite numerical values."
        )

    categorical_values = data[
        categorical
    ].to_numpy()

    linked_pairs = 0

    for i in range(n):

        for j in range(i + 1, n):

            if not np.array_equal(
                categorical_values[i],
                categorical_values[j]
            ):
                continue

            if numerical:

                distance = np.max(
                    np.abs(
                        numeric_values[i]
                        - numeric_values[j]
                    ) / tolerances
                )

            else:
                distance = 0.0

            if distance <= threshold + 1e-9:

                union(i, j)

                linked_pairs += 1

    roots = np.array(
        [find(i) for i in range(n)],
        dtype=np.int64
    )

    group_ids = pd.factorize(
        roots,
        sort=False
    )[0]

    groups = pd.Series(
        group_ids,
        index=data.index,
        name="Near_Duplicate_Group"
    )

    return groups, linked_pairs
