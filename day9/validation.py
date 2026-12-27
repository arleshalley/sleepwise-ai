"""Verify the exact Day 8 strict reduced manifest; reject accidental repartitioning."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from day8.validation import (FEATURES, FULL, TARGET, prepare, near_groups, protocol_groups,
                             group_summary, exposure_mask, audit_splits, make_splits)

PROTOCOL = "F_near_inputs"
FEATURE_SET = "reduced"
OUTER_FOLDS = 5
INNER_FOLDS = 3
SEED = 42
# SHA-256 of compact JSON integer tuples [profile_id, group, fold, actual],
# sorted by profile_id. Computed from the actual audited Day 8 manifest.
AUDITED_MANIFEST_SHA256 = "1a201476d5f1adeada9b07dc6843e2192be1626d34dc22482a3e03bbb233324a"


def data_digest(df):
    """Exactly the normalized-data hash used by Day 8 metadata.json."""
    return hashlib.sha256(df.to_csv(index=False).encode()).hexdigest()


def manifest_digest(manifest):
    cols = ["profile_id", "group", "fold", "actual"]
    rows = manifest.sort_values("profile_id")[cols].astype(int).to_numpy().tolist()
    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()


def canonical_groups(groups):
    return pd.factorize(np.asarray(groups), sort=False)[0]


def strict_groups(df):
    return protocol_groups(df, FEATURES[FEATURE_SET], near_groups(df, FULL), PROTOCOL)


def select_manifest(manifest):
    required = {"protocol","feature_set","profile_id","group","fold","actual","exposed"}
    if not required <= set(manifest):
        raise ValueError("Day 8 manifest missing columns: " + str(sorted(required-set(manifest))))
    m = manifest[(manifest.protocol==PROTOCOL)&(manifest.feature_set==FEATURE_SET)].copy()
    if m.empty:
        raise ValueError("No audited F_near_inputs/reduced manifest rows")
    for col in ("profile_id","group","fold","actual"):
        v = pd.to_numeric(m[col], errors="raise").to_numpy(dtype=float, copy=True)
        if not np.isfinite(v).all() or not np.equal(v, np.floor(v)).all():
            raise ValueError(f"Noninteger manifest column {col}")
        m[col] = v.astype(int)
    if m.profile_id.duplicated().any():
        raise ValueError("Duplicate profile assignment")
    # Strict exposure flags must be explicit False, not missing or arbitrary text.
    if not m.exposed.astype(str).str.lower().eq("false").all():
        raise ValueError("Strict manifest contains exposure or invalid exposure flag")
    return m.sort_values("profile_id").reset_index(drop=True)


def load_verified(data, manifest, metadata, synthetic=False):
    """Validate source identity, fixed outer assignment, labels, groups and exposure."""
    df = prepare(data)
    if not isinstance(metadata, dict):
        raise ValueError("Day 8 metadata must be JSON object")
    if metadata.get("synthetic") is not bool(synthetic):
        raise ValueError("Synthetic flag and Day 8 metadata disagree")
    if metadata.get("dataset_sha256") != data_digest(df):
        raise ValueError("Day 8 normalized dataset hash mismatch; restore original CSV/order/environment")
    if (metadata.get("source_rows") != len(data) or metadata.get("profiles") != len(df)
            or metadata.get("positives") != int(df[TARGET].sum())):
        raise ValueError("Day 8 source/profile/positive counts disagree")
    if metadata.get("outer_folds") != OUTER_FOLDS or metadata.get("seed") != SEED:
        raise ValueError("Day 8 fold/seed settings differ from the audited run")
    if not synthetic and metadata.get("historical_check") is not True:
        raise ValueError("Day 8 original-data historical check must be enabled")
    m = select_manifest(manifest)
    if not np.array_equal(m.profile_id.to_numpy(), np.arange(len(df))):
        raise ValueError("Missing/extra/reordered profile identities")
    y = df[TARGET].to_numpy()
    if not np.array_equal(m.actual.to_numpy(), y):
        raise ValueError("Day 8 labels differ")
    groups = strict_groups(df)
    if not np.array_equal(canonical_groups(m.group), canonical_groups(groups)):
        raise ValueError("Recomputed strict group partition differs from Day 8")
    if set(m.fold) != set(range(1, OUTER_FOLDS+1)):
        raise ValueError("Manifest does not have the exact expected fold labels 1..5")
    ref_summary = group_summary(y, near_groups(df,FULL))
    if metadata.get("reference_group_summary") != ref_summary:
        raise ValueError("Reference grouping metadata mismatch")
    if not synthetic:
        if (len(data),len(df),int(y.sum()),len(set(groups)),ref_summary["largest_group"]) != (374,109,36,51,10):
            raise ValueError("Historical Day 8 counts mismatch")
        if manifest_digest(m) != AUDITED_MANIFEST_SHA256:
            raise ValueError("Manifest differs from the independently audited Day 8 assignment")
    # Use original persisted IDs for downstream auditing, not a new split.
    groups = m.group.to_numpy()
    folds = m.fold.to_numpy()
    splits = [(np.flatnonzero(folds!=k),np.flatnonzero(folds==k)) for k in range(1,OUTER_FOLDS+1)]
    audit_splits(y,groups,splits,OUTER_FOLDS)
    for tr,va in splits:
        if exposure_mask(df, FEATURES[FEATURE_SET], tr,va).any():
            raise ValueError("Recomputed selected-input exact exposure in outer split")
    return df, y, groups, splits, m


def make_inner(df, y, groups, outer_train, outer_valid):
    """Return global index splits confined to outer train; audit exact IDs and groups."""
    outer_train,outer_valid=np.asarray(outer_train),np.asarray(outer_valid)
    if set(outer_train)&set(outer_valid) or set(groups[outer_train])&set(groups[outer_valid]):
        raise ValueError("Outer partition overlaps")
    if set(outer_train)|set(outer_valid)!=set(range(len(y))):
        raise ValueError("Incomplete outer partition")
    local = make_splits(y[outer_train],groups[outer_train],INNER_FOLDS,SEED)
    result=[]
    for tr,va in local:
        gt,gv=outer_train[tr],outer_train[va]
        if set(gt)&set(outer_valid) or set(gv)&set(outer_valid):
            raise RuntimeError("Outer test touched by inner split")
        if exposure_mask(df,FEATURES[FEATURE_SET],gt,gv).any():
            raise RuntimeError("Exact input overlap in inner split")
        result.append((gt,gv))
    covered=np.concatenate([v for _,v in result])
    if not np.array_equal(np.sort(covered),np.sort(outer_train)):
        raise RuntimeError("Inner OOF coverage mismatch")
    return result
