
import numpy as np
import pandas as pd

from sleepwise.evaluation.grouping import (
    create_near_duplicate_groups
)


def create_exact_groups(data, features):
    """
    Group identical selected-feature vectors.

    Target labels are not used.
    """

    if not features:
        raise ValueError("Feature list cannot be empty.")

    if len(data) == 0:
        raise ValueError("Dataset cannot be empty.")

    if data[features].isna().any().any():
        raise ValueError("Missing grouping values.")

    mapping = {}
    group_ids = []

    for key in data[features].itertuples(
        index=False,
        name=None
    ):

        if key not in mapping:
            mapping[key] = len(mapping)

        group_ids.append(mapping[key])

    return pd.Series(
        group_ids,
        index=data.index,
        name="Exact_Feature_Group",
        dtype="int64"
    )


def merge_group_partitions(*partitions):
    """
    Merge multiple grouping constraints.

    If two rows share a group in any supplied
    partition, they belong to the same final
    connected component.
    """

    if not partitions:
        raise ValueError(
            "At least one partition is required."
        )

    n = len(partitions[0])

    if n == 0:
        raise ValueError("Empty group partition.")

    index = partitions[0].index

    for partition in partitions:

        if len(partition) != n:
            raise ValueError(
                "Group partition lengths differ."
            )

        if not partition.index.equals(index):
            raise ValueError(
                "Group partition indices differ."
            )

        if partition.isna().any():
            raise ValueError(
                "Missing group identifiers."
            )

    parent = np.arange(n, dtype=np.int64)

    def find(i):

        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]

        return int(i)

    def union(i, j):

        root_i = find(i)
        root_j = find(j)

        if root_i != root_j:
            parent[root_j] = root_i

    for partition in partitions:

        first_seen = {}

        for i, label in enumerate(partition):

            if label in first_seen:

                union(i, first_seen[label])

            else:

                first_seen[label] = i

    roots = np.asarray(
        [find(i) for i in range(n)],
        dtype=np.int64
    )

    # NumPy array is compatible with Pandas 3.x.
    group_ids = pd.factorize(
        roots,
        sort=False
    )[0]

    return pd.Series(
        group_ids,
        index=index,
        name="Merged_Group",
        dtype="int64"
    )


def build_feature_specific_groups(
    data,
    features,
    base_groups,
    mode="exact",
    threshold=1.0
):
    """
    Preserve existing full-space near groups
    while adding selected-feature constraints.
    """

    if mode == "exact":

        feature_groups = create_exact_groups(
            data,
            features
        )

    elif mode == "near":

        feature_groups, _ = (
            create_near_duplicate_groups(
                data,
                features=features,
                threshold=threshold
            )
        )

    else:

        raise ValueError(
            f"Unknown grouping mode: {mode}"
        )

    return merge_group_partitions(
        base_groups,
        feature_groups
    )


def describe_groups(groups, y):
    """
    Calculate grouping diagnostics.
    Mixed-label groups are permitted.
    """

    if len(groups) != len(y):
        raise ValueError("Group/target length mismatch.")

    if not groups.index.equals(y.index):
        raise ValueError("Group/target index mismatch.")

    if len(groups) == 0:
        raise ValueError("Empty group partition.")

    if groups.isna().any() or y.isna().any():
        raise ValueError("Missing group or target values.")

    frame = pd.DataFrame({
        "Group": groups.to_numpy(),
        "Target": y.to_numpy()
    })

    sizes = frame.groupby("Group").size()

    target_counts = (
        frame.groupby("Group")["Target"]
        .nunique()
    )

    class_groups = (
        frame.groupby("Target")["Group"]
        .nunique()
    )

    return {
        "Groups": int(groups.nunique()),

        "Largest_Group": int(sizes.max()),

        "Singleton_Groups": int(
            (sizes == 1).sum()
        ),

        "Mixed_Target_Groups": int(
            (target_counts > 1).sum()
        ),

        "Class_0_Groups": int(
            class_groups.get(0, 0)
        ),

        "Class_1_Groups": int(
            class_groups.get(1, 0)
        )
    }


def check_group_feasibility(
    groups,
    y,
    n_splits=5
):
    """
    Check necessary conditions for grouped CV.

    Passing these checks does not guarantee
    that every resulting fold is valid.
    """

    diagnostics = describe_groups(groups, y)

    if diagnostics["Groups"] < n_splits:
        raise ValueError(
            "Fewer groups than requested folds."
        )

    if diagnostics["Class_0_Groups"] < n_splits:
        raise ValueError(
            "Insufficient groups containing class 0."
        )

    if diagnostics["Class_1_Groups"] < n_splits:
        raise ValueError(
            "Insufficient groups containing class 1."
        )

    return diagnostics
