
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split

from sleepwise.features.specification import (
    TARGET,
    FEATURE_SETS,
    get_feature_set
)

from sleepwise.features.preprocessing import (
    build_preprocessor
)

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    ROOT / "data" / "processed"
    / "sleep_quality_unique_dataset.csv"
)

df = pd.read_csv(DATA_PATH)

print("=" * 65)
print("SLEEPWISE AI - PREPROCESSING VERIFICATION")
print("=" * 65)

# Temporary split for preprocessing verification.
# This is not the final model evaluation split.

train_df, test_df = train_test_split(
    df,
    test_size=0.20,
    random_state=42,
    stratify=df[TARGET]
)

print("\nTraining rows:", len(train_df))
print("Test rows:", len(test_df))

print("\nTraining target distribution:")
print(train_df[TARGET].value_counts())

print("\nTest target distribution:")
print(test_df[TARGET].value_counts())


for name in FEATURE_SETS:

    print("\n" + "-" * 65)
    print("FEATURE SET:", name.upper())
    print("-" * 65)

    features = get_feature_set(name)

    X_train = train_df[features]
    X_test = test_df[features]

    preprocessor = build_preprocessor(
        feature_set=name,
        scale_numeric=True
    )

    # Fit only on training data.
    X_train_processed = (
        preprocessor.fit_transform(X_train)
    )

    # Apply learned transformations to test data.
    X_test_processed = (
        preprocessor.transform(X_test)
    )

    feature_names = (
        preprocessor.get_feature_names_out()
    )

    print("Original predictors:", len(features))

    print(
        "Transformed training shape:",
        X_train_processed.shape
    )

    print(
        "Transformed test shape:",
        X_test_processed.shape
    )

    print(
        "Missing transformed values:",
        np.isnan(X_train_processed).sum()
        + np.isnan(X_test_processed).sum()
    )

    assert np.isfinite(X_train_processed).all()
    assert np.isfinite(X_test_processed).all()

    assert (
        X_train_processed.shape[1]
        == X_test_processed.shape[1]
    )

    assert (
        len(feature_names)
        == X_train_processed.shape[1]
    )

    print("\nTransformed feature names:")

    for feature in feature_names:
        print("-", feature)

    if name == "full":

        numeric_pipeline = (
            preprocessor
            .named_transformers_["numeric"]
        )

        scaler = numeric_pipeline.named_steps["scaler"]

        print("\nLearned training means:")
        print(np.round(scaler.mean_, 3))

        print("\nLearned training scales:")
        print(np.round(scaler.scale_, 3))

        # Verify unseen category handling.
        unseen = X_test.iloc[[0]].copy()
        unseen["Occupation"] = "Unseen Occupation"

        transformed_unseen = (
            preprocessor.transform(unseen)
        )

        assert np.isfinite(transformed_unseen).all()

        print("\nUnseen category test: PASSED")

    print("\nValidation: PASSED")


print("\n" + "=" * 65)
print("PREPROCESSING VERIFICATION COMPLETED")
print("=" * 65)
