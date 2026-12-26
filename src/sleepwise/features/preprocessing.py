
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler
)
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sleepwise.features.specification import (
    get_feature_types
)


def build_preprocessor(
    feature_set="full",
    scale_numeric=True
):
    """
    Create an unfitted preprocessing pipeline.

    All learned preprocessing parameters must
    be fitted using training data only.
    """

    numerical_features, categorical_features = (
        get_feature_types(feature_set)
    )

    numerical_steps = [
        (
            "imputer",
            SimpleImputer(strategy="median")
        )
    ]

    if scale_numeric:
        numerical_steps.append(
            ("scaler", StandardScaler())
        )

    numerical_pipeline = Pipeline(
        steps=numerical_steps
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="most_frequent"
                )
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False
                )
            )
        ]
    )

    transformers = []

    if numerical_features:

        transformers.append(
            (
                "numeric",
                numerical_pipeline,
                numerical_features
            )
        )

    if categorical_features:

        transformers.append(
            (
                "categorical",
                categorical_pipeline,
                categorical_features
            )
        )

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=True
    )

    return preprocessor


def build_model_pipeline(
    estimator,
    feature_set="full",
    scale_numeric=True
):
    """
    Combine preprocessing and an estimator
    into a single machine-learning pipeline.
    """

    return Pipeline(
        steps=[
            (
                "preprocessor",
                build_preprocessor(
                    feature_set=feature_set,
                    scale_numeric=scale_numeric
                )
            ),
            ("model", estimator)
        ]
    )
