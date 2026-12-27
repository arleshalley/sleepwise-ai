"""Target-blind grouping and fail-closed stratified group CV."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

TARGET = "Low_Sleep_Quality"
CATEGORICAL = ["Gender", "Occupation", "BMI Category"]
TOLERANCES = {
    "Age": 1, "Sleep Duration": .2, "Physical Activity Level": 5,
    "Stress Level": 1, "Systolic_BP": 3, "Diastolic_BP": 3,
    "Heart Rate": 2, "Daily Steps": 500,
}
FULL = ["Gender", "Age", "Occupation", "Sleep Duration",
        "Physical Activity Level", "Stress Level", "BMI Category",
        "Systolic_BP", "Diastolic_BP", "Heart Rate", "Daily Steps"]
REDUCED = [c for c in FULL if c not in {"Diastolic_BP", "Daily Steps"}]
FEATURES = {
    "full": FULL, "reduced": REDUCED,
    "no_occupation": [c for c in REDUCED if c != "Occupation"],
    "no_sleep_stress": [c for c in FULL if c not in {"Sleep Duration", "Stress Level"}],
    "minimal": ["Sleep Duration", "Stress Level"],
    "sleep_only": ["Sleep Duration"], "stress_only": ["Stress Level"],
}
PROTOCOLS = ("D_reference", "E_exact_inputs", "F_near_inputs")


class Infeasible(ValueError):
    """A protocol cannot be estimated without relaxing predefined rules."""


def prepare(data: pd.DataFrame) -> pd.DataFrame:
    """Retain one row per full-predictor/target combination; keep conflicts."""
    if data.columns.duplicated().any():
        raise ValueError("Duplicate column names")
    missing = set(FULL + [TARGET]) - set(data.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    df = data[FULL + [TARGET]].copy()
    if df.isna().any().any():
        raise ValueError("Missing values: resolve explicitly before grouping.")
    for c in TOLERANCES:
        df[c] = pd.to_numeric(df[c], errors="raise")
        if not np.isfinite(df[c]).all():
            raise ValueError(f"Nonfinite input: {c}")
    df[TARGET] = pd.to_numeric(df[TARGET], errors="raise")
    if set(df[TARGET].unique()) != {0, 1}:
        raise ValueError("Target must contain both binary classes 0 and 1.")
    df[TARGET] = df[TARGET].astype(int)
    # Stable order; never sort or use target to connect profiles.
    return df.drop_duplicates(subset=FULL + [TARGET]).reset_index(drop=True)


class UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))

    def find(self, i):
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)

    def labels(self):
        return pd.factorize(np.array([self.find(i) for i in range(len(self.parent))]),
                            sort=False)[0]


def checked_features(features):
    if not features or len(set(features)) != len(features) or not set(features) <= set(FULL):
        raise ValueError("Grouping/model features must be unique allowed predictors.")
    return list(features)


def exact_groups(df, features):
    features = checked_features(features)
    if df[features].isna().any().any():
        raise ValueError("Missing grouping inputs")
    keys = pd.MultiIndex.from_frame(df[features])
    return pd.factorize(keys, sort=False)[0]


def near_groups(df, features, threshold=1.0):
    """Categorical equality AND max normalized numerical difference <= threshold."""
    features = checked_features(features)
    if not np.isfinite(threshold) or threshold < 0:
        raise ValueError("Invalid threshold")
    if df[features].isna().any().any():
        raise ValueError("Missing grouping inputs")
    cat = [c for c in features if c in CATEGORICAL]
    num = [c for c in features if c in TOLERANCES]
    categorical = df[cat].to_numpy()
    numeric = df[num].to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise ValueError("Nonfinite grouping inputs")
    tol = np.array([TOLERANCES[c] for c in num])
    uf = UnionFind(len(df))
    for i in range(len(df)):
        for j in range(i + 1, len(df)):
            if cat and not np.array_equal(categorical[i], categorical[j]):
                continue
            if num and np.max(np.abs(numeric[i] - numeric[j]) / tol) > threshold + 1e-9:
                continue
            uf.union(i, j)
    return uf.labels()


def merge_groups(*partitions):
    if not partitions or any(len(p) != len(partitions[0]) for p in partitions):
        raise ValueError("Group partitions must have identical positional lengths")
    uf = UnionFind(len(partitions[0]))
    for p in partitions:
        first = {}
        for i, value in enumerate(p):
            if pd.isna(value):
                raise ValueError("Missing group identifier")
            if value in first:
                uf.union(first[value], i)
            else:
                first[value] = i
    return uf.labels()


def protocol_groups(df, features, reference, protocol):
    if protocol == "D_reference":
        return np.asarray(reference).copy()
    if protocol == "E_exact_inputs":
        return merge_groups(reference, exact_groups(df, features))
    if protocol == "F_near_inputs":
        return merge_groups(reference, near_groups(df, features))
    raise ValueError(f"Unknown protocol: {protocol}")


def group_summary(y, groups):
    frame = pd.DataFrame({"y": np.asarray(y), "group": groups})
    g = frame.groupby("group")["y"]
    sizes = g.size()
    return {"groups": len(sizes), "largest_group": int(sizes.max()),
            "singleton_groups": int((sizes == 1).sum()),
            "mixed_target_groups": int((g.nunique() > 1).sum()),
            "class_0_groups": int((g.min() == 0).sum()),
            "class_1_groups": int((g.max() == 1).sum())}


def audit_splits(y, groups, splits, n_splits=None):
    y, groups = np.asarray(y), np.asarray(groups)
    coverage = np.zeros(len(y), dtype=int)
    if n_splits is not None and len(splits) != n_splits:
        raise Infeasible("Wrong number of folds")
    for train, valid in splits:
        train, valid = np.asarray(train), np.asarray(valid)
        if (set(train) & set(valid) or len(train) != len(set(train))
                or len(valid) != len(set(valid))
                or set(train) | set(valid) != set(range(len(y)))):
            raise Infeasible("Incomplete partition or overlapping rows")
        if set(groups[train]) & set(groups[valid]):
            raise Infeasible("Training/validation group overlap")
        if set(y[train]) != {0, 1} or set(y[valid]) != {0, 1}:
            raise Infeasible("Train or validation fold lacks both classes")
        coverage[valid] += 1
    if not np.all(coverage == 1):
        raise Infeasible("OOF coverage must be exactly once")
    return splits


def make_splits(y, groups, n_splits=5, seed=42):
    y, groups = np.asarray(y), np.asarray(groups)
    s = group_summary(y, groups)
    if s["groups"] < n_splits:
        raise Infeasible("Fewer groups than requested folds")
    if min(s["class_0_groups"], s["class_1_groups"]) < n_splits:
        raise Infeasible("Insufficient groups containing one class")
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    splits = list(splitter.split(np.zeros((len(y), 1)), y, groups))
    return audit_splits(y, groups, splits, n_splits)


def manifest_splits(path, y, groups, n_splits):
    """Optional previous fold assignment: profile_id 0..n-1, fold arbitrary integers."""
    m = pd.read_csv(path)
    if not {"profile_id", "fold"} <= set(m.columns):
        raise ValueError("Reference manifest needs profile_id and fold")
    if m["profile_id"].duplicated().any() or set(m["profile_id"]) != set(range(len(y))):
        raise ValueError("Reference manifest must cover each deduplicated profile once")
    if m["fold"].isna().any():
        raise ValueError("Missing fold label")
    fold = m.set_index("profile_id").loc[range(len(y)), "fold"].to_numpy()
    splits = [(np.flatnonzero(fold != f), np.flatnonzero(fold == f))
              for f in sorted(set(fold))]
    return audit_splits(y, groups, splits, n_splits)


def exposure_mask(df, features, train, valid):
    keys = exact_groups(df, features)
    return np.isin(keys[valid], keys[train])
