
from sklearn.model_selection import (
    StratifiedKFold,
    StratifiedGroupKFold
)

from sleepwise.config import RANDOM_STATE


def build_splitter(
    n_splits=5,
    grouped=False,
    random_state=RANDOM_STATE
):
    """
    Build a reproducible cross-validation splitter.
    """

    if n_splits < 2:
        raise ValueError(
            "n_splits must be at least 2."
        )

    if grouped:
        return StratifiedGroupKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=random_state
        )

    return StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state
    )


def generate_splits(
    X,
    y,
    groups=None,
    n_splits=5,
    random_state=RANDOM_STATE
):
    """
    Generate validated train/validation indices.
    """

    splitter = build_splitter(
        n_splits=n_splits,
        grouped=groups is not None,
        random_state=random_state
    )

    for train_idx, val_idx in splitter.split(
        X, y, groups
    ):

        if set(train_idx) & set(val_idx):
            raise ValueError(
                "Row overlap detected."
            )

        if y.iloc[train_idx].nunique() != 2:
            raise ValueError(
                "Training fold lacks both classes."
            )

        if y.iloc[val_idx].nunique() != 2:
            raise ValueError(
                "Validation fold lacks both classes."
            )

        if groups is not None:

            train_groups = set(
                groups.iloc[train_idx]
            )

            val_groups = set(
                groups.iloc[val_idx]
            )

            if train_groups & val_groups:
                raise ValueError(
                    "Group leakage detected."
                )

        yield train_idx, val_idx
