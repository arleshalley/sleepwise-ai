
import pandas as pd


def profile_keys(data, features):
    """
    Create exact feature-profile keys.

    The target and group identifiers must not
    be included in features.
    """

    return pd.Series(
        list(
            data[features].itertuples(
                index=False,
                name=None
            )
        ),
        index=data.index
    )


def calculate_profile_overlap(
    train_df,
    val_df,
    features
):
    """
    Measure exact predictor overlap between
    training and validation partitions.
    """

    train_keys = profile_keys(
        train_df,
        features
    )

    val_keys = profile_keys(
        val_df,
        features
    )

    train_profiles = set(train_keys)
    val_profiles = set(val_keys)

    shared_profiles = (
        train_profiles & val_profiles
    )

    exposed_rows = int(
        val_keys.isin(train_profiles).sum()
    )

    return {
        "Training_Rows": len(train_df),
        "Validation_Rows": len(val_df),

        "Training_Unique_Profiles":
            len(train_profiles),

        "Validation_Unique_Profiles":
            len(val_profiles),

        "Shared_Profiles":
            len(shared_profiles),

        "Exposed_Validation_Rows":
            exposed_rows,

        "Exposed_Validation_Percentage":
            100 * exposed_rows / len(val_df)
            if len(val_df) else 0.0
    }
