"""Run fixed candidate models on shared, audited out-of-fold partitions."""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             brier_score_loss, confusion_matrix, f1_score, log_loss,
                             precision_score, recall_score, roc_auc_score)
from threadpoolctl import threadpool_limits

from .models import MODEL_NAMES, build_model, positive_probability, structure
from .validation import (FEATURES, FULL, PROTOCOLS, TARGET, Infeasible, exposure_mask,
                         group_summary, make_splits, manifest_splits, near_groups,
                         prepare, protocol_groups)

THRESHOLD = .5
HISTORICAL = {
    ("D_reference", "full"): (.9707, .8000, .0781),
    ("D_reference", "reduced"): (.9715, .9014, .0592),
    ("D_reference", "minimal"): (.9895, .9459, .0317),
    ("E_exact_inputs", "minimal"): (.9960, .9459, .0294),
}


def metrics(y, p):
    y, p = np.asarray(y), np.asarray(p)
    if (y.ndim != 1 or y.shape != p.shape or set(y) != {0, 1}
            or not np.isfinite(p).all() or np.any((p < 0) | (p > 1))):
        raise ValueError("Metrics require matching binary labels and valid probabilities")
    pred = (p >= THRESHOLD).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(roc_auc=roc_auc_score(y, p), average_precision=average_precision_score(y, p),
                accuracy=accuracy_score(y, pred), balanced_accuracy=balanced_accuracy_score(y, pred),
                precision=precision_score(y, pred, zero_division=0),
                recall=recall_score(y, pred), specificity=tn/(tn+fp),
                f1=f1_score(y, pred, zero_division=0), brier=brier_score_loss(y, p),
                log_loss=log_loss(y, p, labels=[0, 1]), tn=tn, fp=fp, fn=fn, tp=tp)


def identity(partition):
    # Stable canonical group assignment, independent of raw group numbering.
    return tuple(pd.factorize(partition, sort=False)[0])


def fit_fold(name, features, X, y, groups, train, valid, seed, inner_folds):
    model = build_model(name, features, seed)
    tic = time.perf_counter()
    if name == "group_stacking":
        model.inner_folds = inner_folds
        model.fit(X.iloc[train], y[train], groups[train])
    else:
        model.fit(X.iloc[train], y[train])
    fit_s = time.perf_counter() - tic
    Xv = X.iloc[valid]
    p = positive_probability(model, Xv)   # warm-up; not included in timing
    batch_times, single_times = [], []
    for _ in range(5):
        tic = time.perf_counter()
        positive_probability(model, Xv)
        batch_times.append(1000*(time.perf_counter()-tic))
        tic = time.perf_counter()
        positive_probability(model, Xv.iloc[:1])
        single_times.append(1000*(time.perf_counter()-tic))
    train_p = positive_probability(model, X.iloc[train])
    sizes = structure(model)
    costs = dict(fit_s=fit_s, batch_ms=float(np.median(batch_times)),
                 batch_ms_per_profile=float(np.median(batch_times))/len(valid),
                 single_ms=float(np.median(single_times)),
                 serialized_bytes=len(pickle.dumps(model, protocol=pickle.HIGHEST_PROTOCOL)),
                 train_auc=roc_auc_score(y[train], train_p), **sizes)
    audit = getattr(model, "inner_audit_", [])
    return p, costs, audit


def pareto(frame):
    """Nondominance: maximize AUC, minimize Brier and serialized bytes."""
    a = frame[
        ["roc_auc", "brier", "serialized_bytes_median"]
    ].to_numpy(dtype=float, copy=True)

    a[:, 0] *= -1

    return np.array([
        not any(
            np.all(other <= row) and np.any(other < row)
            for other in a
        )
        for row in a
    ])


def compare(summary, oof):
    rows = []
    for (protocol, fs), group in summary.groupby(["protocol", "feature_set"], sort=False):
        baseline = group[group.model == "logistic"]
        if baseline.empty:
            continue
        base = baseline.iloc[0]
        ref = oof[(oof.protocol == protocol) & (oof.feature_set == fs) &
                  (oof.model == "logistic")].sort_values("profile_id")
        for _, row in group.iterrows():
            if row.model == "logistic":
                continue
            cand = oof[(oof.protocol == protocol) & (oof.feature_set == fs) &
                       (oof.model == row.model)].sort_values("profile_id")
            if not np.array_equal(ref[["profile_id", "fold", "actual", "group"]].to_numpy(),
                                  cand[["profile_id", "fold", "actual", "group"]].to_numpy()):
                raise RuntimeError("Unpaired candidate comparison")
            rows.append(dict(protocol=protocol, feature_set=fs, model=row.model, reference="logistic",
                             delta_auc=row.roc_auc-base.roc_auc, delta_f1=row.f1-base.f1,
                             delta_brier=row.brier-base.brier,
                             delta_ap=row.average_precision-base.average_precision,
                             size_ratio=row.serialized_bytes_median/base.serialized_bytes_median,
                             single_latency_ratio=row.single_ms_median/base.single_ms_median))
    return pd.DataFrame(rows, columns=["protocol", "feature_set", "model", "reference",
                       "delta_auc", "delta_f1", "delta_brier", "delta_ap", "size_ratio",
                       "single_latency_ratio"])


def run(data, out, *, features=("full", "reduced", "minimal"), protocols=PROTOCOLS,
        models=MODEL_NAMES, seed=42, outer_folds=5, inner_folds=3,
        reference_folds=None, historical_check=True, synthetic=False):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(f"Use an empty output directory: {out}")
    df = prepare(data)
    y = df[TARGET].to_numpy()
    reference = near_groups(df, FULL)
    ref_summary = group_summary(y, reference)
    dataset_hash = hashlib.sha256(df.to_csv(index=False).encode()).hexdigest()
    if historical_check:
        actual = (len(data), len(df), int(y.sum()), ref_summary["groups"],
                  ref_summary["largest_group"], ref_summary["mixed_target_groups"])
        expected = (374, 109, 36, 51, 10, 0)
        if actual != expected:
            raise ValueError(f"Day 7 parity check failed: got {actual}, expected {expected}. "
                             "Inspect dataset/algorithm; for an intentional different dataset use --allow-different-data.")
    cache = {}
    # Reuse the reference assignment whenever the group partition is identical.
    ref_splits = (manifest_splits(reference_folds, y, reference, outer_folds) if reference_folds
                  else make_splits(y, reference, outer_folds, seed))
    cache[identity(reference)] = ref_splits

    fold_rows, predictions, summaries, statuses, assignments, stack_audits, parity = [], [], [], [], [], [], []
    with threadpool_limits(limits=1):
        for protocol in protocols:
            for fs in features:
                cols = FEATURES[fs]
                X = df[cols]
                groups = protocol_groups(df, cols, reference, protocol)
                group_info = group_summary(y, groups)
                config = dict(protocol=protocol, feature_set=fs, **group_info)
                try:
                    key = identity(groups)
                    if key not in cache:
                        cache[key] = make_splits(y, groups, outer_folds, seed)
                    splits = cache[key]
                    exposures = [exposure_mask(df, cols, tr, va) for tr, va in splits]
                    if protocol != "D_reference" and any(e.any() for e in exposures):
                        raise RuntimeError("Exact-input exposure in strict protocol")
                except Infeasible as exc:
                    statuses.append(dict(**config, model="ALL", status="INFEASIBLE", reason=str(exc)))
                    print(protocol, fs, "INFEASIBLE:", exc)
                    continue
                for f, ((tr, va), e) in enumerate(zip(splits, exposures), 1):
                    assignments.extend(dict(protocol=protocol, feature_set=fs, profile_id=int(i),
                                            group=int(groups[i]), fold=f, actual=int(y[i]),
                                            exposed=bool(ex)) for i, ex in zip(va, e))
                for name in models:
                    # Fail closed; do not report partial stacking results or use row-level inner CV.
                    if name == "group_stacking":
                        try:
                            for tr, _ in splits:
                                make_splits(y[tr], groups[tr], inner_folds, seed)
                        except Infeasible as exc:
                            statuses.append(dict(**config, model=name, status="INFEASIBLE", reason="Inner: "+str(exc)))
                            continue
                    p_all = np.full(len(df), np.nan)
                    local_rows = []
                    for fold, ((tr, va), exposed) in enumerate(zip(splits, exposures), 1):
                        p, costs, inner = fit_fold(name, cols, X, y, groups, tr, va, seed, inner_folds)
                        p_all[va] = p
                        m = metrics(y[va], p)
                        context = dict(protocol=protocol, feature_set=fs, model=name, fold=fold)
                        local_rows.append(dict(**context, train_n=len(tr), valid_n=len(va),
                                               train_groups=len(set(groups[tr])), valid_groups=len(set(groups[va])),
                                               group_overlap=0, exposed_n=int(exposed.sum()),
                                               **m, **costs, auc_gap=costs["train_auc"]-m["roc_auc"]))
                        predictions.extend(dict(**context, profile_id=int(i), group=int(groups[i]),
                                                actual=int(y[i]), probability=float(prob),
                                                prediction=int(prob >= THRESHOLD), exposed=bool(ex))
                                           for i, prob, ex in zip(va, p, exposed))
                        stack_audits.extend(dict(**context, **a) for a in inner)
                    if not np.isfinite(p_all).all():
                        raise RuntimeError("Incomplete OOF predictions")
                    pooled = metrics(y, p_all)
                    lf = pd.DataFrame(local_rows)
                    summary = dict(**config, model=name, n=len(df), predictors=len(cols), **pooled,
                                   exposure_pct=100*sum(e.sum() for e in exposures)/len(df),
                                   fold_auc_mean=lf.roc_auc.mean(), fold_auc_sd=lf.roc_auc.std(ddof=1),
                                   fold_f1_sd=lf.f1.std(ddof=1), fold_brier_sd=lf.brier.std(ddof=1),
                                   auc_gap_mean=lf.auc_gap.mean())
                    for col in ["fit_s", "batch_ms", "batch_ms_per_profile", "single_ms",
                                "serialized_bytes", "trees", "tree_nodes", "linear_coefficients", "knn_stored_rows"]:
                        summary[col+"_median"] = lf[col].median()
                    summaries.append(summary)
                    fold_rows.extend(local_rows)
                    statuses.append(dict(**config, model=name, status="COMPLETED", reason=""))
                    if historical_check and name == "logistic" and (protocol, fs) in HISTORICAL:
                        expected = HISTORICAL[(protocol, fs)]
                        for metric, prev in zip(("roc_auc", "f1", "brier"), expected):
                            val = pooled[metric]
                            parity.append(dict(protocol=protocol, feature_set=fs, metric=metric,
                                               day7=prev, day8=val, delta=val-prev,
                                               close_to_reported=abs(val-prev) <= .00015))
                    print(f"{protocol:15} {fs:15} {name:18} AUC={pooled['roc_auc']:.4f} F1={pooled['f1']:.4f} Brier={pooled['brier']:.4f}")
    status = pd.DataFrame(statuses)
    status.to_csv(out/"feasibility.csv", index=False)
    assignment = pd.DataFrame(assignments)
    assignment.to_csv(out/"fold_assignments.csv", index=False)
    if not summaries:
        raise Infeasible("No successful configuration; see feasibility.csv")
    summary = pd.DataFrame(summaries)
    summary["pareto"] = False
    for _, group in summary.groupby(["protocol", "feature_set"]):
        summary.loc[group.index, "pareto"] = pareto(group)
    oof = pd.DataFrame(predictions)
    oof.to_csv(out/"oof_predictions.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(out/"fold_metrics.csv", index=False)
    summary.to_csv(out/"model_summary.csv", index=False)
    pd.DataFrame(stack_audits, columns=["protocol", "feature_set", "model", "fold",
                 "inner_fold", "train_n", "valid_n", "group_overlap", "train_groups",
                 "valid_groups"]).to_csv(out/"stacking_inner_audit.csv", index=False)
    compare(summary, oof).to_csv(out/"paired_contrasts.csv", index=False)
    parity_df = pd.DataFrame(parity, columns=["protocol", "feature_set", "metric", "day7", "day8", "delta", "close_to_reported"])
    parity_df.to_csv(out/"day7_parity.csv", index=False)
    if not parity_df.empty and not parity_df.close_to_reported.all():
        print("WARNING: Day 7 logistic metrics differ; inspect day7_parity.csv before claiming exact replication.")
    if not assignment.empty:
        assignment[(assignment.protocol == "D_reference") & (assignment.feature_set == features[0])][
            ["profile_id", "fold"]].to_csv(out/"reference_folds.csv", index=False)
    metadata = dict(dataset_sha256=dataset_hash, source_rows=len(data), profiles=len(df),
                    positives=int(y.sum()), reference_group_summary=ref_summary,
                    seed=seed, outer_folds=outer_folds, inner_folds=inner_folds,
                    features=list(features), protocols=list(protocols), models=list(models),
                    threshold=THRESHOLD, reference_manifest_supplied=bool(reference_folds),
                    historical_check=historical_check, synthetic=synthetic,
                    python=platform.python_version(), sklearn=sklearn.__version__,
                    pandas=pd.__version__, numpy=np.__version__, platform=platform.platform())
    (out/"metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="data/processed/sleep_quality_model_dataset.csv")
    p.add_argument("--out", default="reports/day8")
    p.add_argument("--features", nargs="+", choices=list(FEATURES), default=["full", "reduced", "minimal"])
    p.add_argument("--protocols", nargs="+", choices=PROTOCOLS, default=list(PROTOCOLS))
    p.add_argument("--models", nargs="+", choices=MODEL_NAMES, default=list(MODEL_NAMES))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--outer-folds", type=int, default=5)
    p.add_argument("--inner-folds", type=int, default=3)
    p.add_argument("--reference-folds", help="Optional prior matching profile_id,fold CSV")
    p.add_argument("--allow-different-data", action="store_true")
    p.add_argument("--synthetic", action="store_true", help="Label outputs as synthetic demonstration")
    p.add_argument("--plots", action="store_true")
    a = p.parse_args()
    if a.synthetic and not a.allow_different_data:
        p.error("--synthetic requires --allow-different-data")
    run(pd.read_csv(a.data), a.out, features=tuple(a.features), protocols=tuple(a.protocols),
        models=tuple(a.models), seed=a.seed, outer_folds=a.outer_folds, inner_folds=a.inner_folds,
        reference_folds=a.reference_folds, historical_check=not a.allow_different_data,
        synthetic=a.synthetic)
    if a.plots:
        from .visualize import plot_all
        plot_all(a.out)


if __name__ == "__main__":
    main()
