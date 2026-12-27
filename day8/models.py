"""Fixed candidates; train-only preprocessing and explicitly group-aware stacking."""
from __future__ import annotations

import numpy as np
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from .validation import CATEGORICAL, checked_features, make_splits

MODEL_NAMES = ("dummy", "logistic", "tree", "knn", "random_forest",
               "extra_trees", "gradient_boosting", "soft_voting", "group_stacking")
ENSEMBLE_MEMBERS = ("logistic", "random_forest", "gradient_boosting")


def build_preprocessor(features, scale=True):
    features = checked_features(features)
    num = [c for c in features if c not in CATEGORICAL]
    cat = [c for c in features if c in CATEGORICAL]
    transformers = []
    if num:
        transformers.append(("numeric", StandardScaler() if scale else "passthrough", num))
    if cat:
        transformers.append(("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat))
    return ColumnTransformer(transformers, remainder="drop")


def build_model(name, features, seed=42):
    if name == "group_stacking":
        return GroupStack(features, seed=seed)
    if name == "soft_voting":
        return VotingClassifier([(n, build_model(n, features, seed)) for n in ENSEMBLE_MEMBERS],
                                voting="soft", n_jobs=1)
    estimators = {
        "dummy": DummyClassifier(strategy="prior"),
        # Default regularization corresponds to C=1 in older sklearn.
        "logistic": LogisticRegression(max_iter=2000, random_state=seed),
        "tree": DecisionTreeClassifier(max_depth=3, min_samples_leaf=3, random_state=seed),
        "knn": KNeighborsClassifier(n_neighbors=5, weights="distance", n_jobs=1),
        "random_forest": RandomForestClassifier(n_estimators=100, max_depth=5, min_samples_leaf=2,
                                                 random_state=seed, n_jobs=1),
        "extra_trees": ExtraTreesClassifier(n_estimators=100, max_depth=5, min_samples_leaf=2,
                                              random_state=seed, n_jobs=1),
        "gradient_boosting": GradientBoostingClassifier(n_estimators=80, learning_rate=.05,
                                                         max_depth=2, min_samples_leaf=3,
                                                         random_state=seed),
    }
    if name not in estimators:
        raise ValueError(f"Unknown model: {name}")
    return Pipeline([("preprocess", build_preprocessor(features, name in {"logistic", "knn"})),
                     ("model", estimators[name])])


def positive_probability(model, X):
    p = np.asarray(model.predict_proba(X))[:, list(model.classes_).index(1)]
    if not np.all(np.isfinite(p)) or np.any((p < 0) | (p > 1)):
        raise ValueError("Invalid probabilities")
    return p


class GroupStack:
    """Meta training exclusively on inner grouped OOF predictions of outer training rows."""
    def __init__(self, features, seed=42, inner_folds=3):
        self.features = list(features)
        self.seed = seed
        self.inner_folds = inner_folds

    def fit(self, X, y, groups):
        X = X.reset_index(drop=True)
        y, groups = np.asarray(y), np.asarray(groups)
        splits = make_splits(y, groups, self.inner_folds, self.seed)
        Z = np.full((len(y), len(ENSEMBLE_MEMBERS)), np.nan)
        self.inner_audit_ = []
        for fold, (train, valid) in enumerate(splits, 1):
            self.inner_audit_.append({"inner_fold": fold, "train_n": len(train),
                                      "valid_n": len(valid), "group_overlap": 0,
                                      "train_groups": len(set(groups[train])),
                                      "valid_groups": len(set(groups[valid]))})
            for j, name in enumerate(ENSEMBLE_MEMBERS):
                model = build_model(name, self.features, self.seed)
                model.fit(X.iloc[train], y[train])
                Z[valid, j] = positive_probability(model, X.iloc[valid])
        if not np.isfinite(Z).all():
            raise RuntimeError("Incomplete inner OOF predictions")
        self.meta_ = LogisticRegression(max_iter=2000, random_state=self.seed)
        self.meta_.fit(Z, y)
        self.models_ = []
        for name in ENSEMBLE_MEMBERS:
            model = build_model(name, self.features, self.seed)
            model.fit(X, y)
            self.models_.append(model)
        self.classes_ = self.meta_.classes_
        return self

    def predict_proba(self, X):
        Z = np.column_stack([positive_probability(model, X) for model in self.models_])
        return self.meta_.predict_proba(Z)


def structure(model):
    """Counts by family; not a universal parameter count."""
    counts = dict(trees=0, tree_nodes=0, linear_coefficients=0, knn_stored_rows=0)
    if isinstance(model, Pipeline):
        return structure(model.named_steps["model"])
    if isinstance(model, GroupStack):
        children = model.models_ + [model.meta_]
    elif isinstance(model, VotingClassifier):
        children = model.estimators_
    elif hasattr(model, "tree_"):
        counts["trees"], counts["tree_nodes"] = 1, model.tree_.node_count
        return counts
    elif hasattr(model, "estimators_"):
        children = np.asarray(model.estimators_, dtype=object).ravel().tolist()
    elif hasattr(model, "coef_"):
        counts["linear_coefficients"] = model.coef_.size + model.intercept_.size
        return counts
    elif isinstance(model, KNeighborsClassifier):
        counts["knn_stored_rows"] = model.n_samples_fit_
        return counts
    else:
        return counts
    for child in children:
        for key, value in structure(child).items():
            counts[key] += value
    return counts
