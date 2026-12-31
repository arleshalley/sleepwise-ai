"""Selection across the whole development cohort. No new performance claim."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from day8.validation import prepare, REDUCED, make_splits, exposure_mask, audit_splits
from day8.models import positive_probability
from day9.validation import data_digest, load_verified, manifest_digest
from day9.search import candidates, fit_model, choose
from .runtime import require, FIELDS, digest

SEED = 15015


def historical_metadata(raw, meta, pinned):
    """Check the original LF identity first. Adapt only the legacy in-memory comparison."""
    normalized = prepare(raw)
    def identity(ending):
        return digest(normalized.to_csv(index=False, lineterminator=ending).encode("utf-8"))
    require(meta["dataset_sha256"] == pinned == identity("\n"),
            "Original LF dataset identity mismatch. Check source, row order and environment.")
    native = data_digest(normalized)
    require(native in {pinned, identity("\r\n")}, "Unexpected native serialization")
    return dict(meta, dataset_sha256=native)


def inputs(data, root, synthetic):
    d = Path(root)/"day8"
    meta = json.loads((d/"metadata.json").read_text())
    raw = pd.read_csv(data)
    checked = meta
    if not synthetic:
        from day14.inputs import DIGESTS
        checked = historical_metadata(raw, meta, DIGESTS["dataset_sha256"])
    df, y, g, outer, m = load_verified(raw, pd.read_csv(d/"fold_assignments.csv"),
                                       checked, synthetic)
    require(REDUCED == FIELDS, "Feature order changed")
    if not synthetic:
        from day14.verify import verify
        verify(Path(root)/"day14")
        require(meta["dataset_sha256"] == DIGESTS["dataset_sha256"] and
                manifest_digest(m) == DIGESTS["outer_manifest_sha256"], "Historical identity")
    folds = make_splits(y, g, 3, SEED)
    audit_splits(y, g, folds, 3)
    assignment = np.zeros(len(y), int)
    audit = []
    for i, (tr, va) in enumerate(folds, 1):
        require(not exposure_mask(df, FIELDS, tr, va).any(), "Exact exposure")
        assignment[va] = i
        audit.append(dict(fold=i, training=len(tr), validation=len(va),
                          positives=int(y[va].sum()), groups=len(set(g[va])),
                          overlap=len(set(g[va]) & set(g[tr]))))
    provenance = dict(dataset_sha256=meta["dataset_sha256"], outer_sha256=manifest_digest(m),
                      profiles=len(y), groups=len(set(g)), positives=int(y.sum()),
                      protocol="F_near_inputs", feature_set="reduced", selection_seed=SEED,
                      historical_folds=len(outer), folds=audit,
                      native_digest_differs=checked["dataset_sha256"] != meta["dataset_sha256"])
    return df[FIELDS], y, g, folds, assignment, provenance


def grid():
    return [c for c in candidates("grid") if c.family=="gradient_boosting"
            or c.params.get("regularization")=="l1"]


def select(X, y, folds):
    trials, winners, models = [], {}, {}
    for c in grid():
        p = np.full(len(y), np.nan)
        for tr, va in folds:
            require(np.isnan(p[va]).all(), "Repeated validation")
            pipe, _ = fit_model(c, X, y, tr)
            p[va] = positive_probability(pipe, X.iloc[va])
        require(np.isfinite(p).all(), "Missing prediction")
        trials.append(dict(family=c.family, candidate_id=c.candidate_id,
                           status="COMPLETED", baseline=c.baseline, params=c.params_json(),
                           brier=float(np.mean((p-y)**2)), roc_auc=float(roc_auc_score(y,p))))
    for family in ("logistic", "gradient_boosting"):
        winner = choose(trials, family)["candidate_id"]
        candidate = next(c for c in grid() if c.candidate_id == winner)
        models[family], _ = fit_model(candidate, X, y, np.arange(len(y)))
        winners[family] = winner
    return trials, winners, models
