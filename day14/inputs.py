"""Validate frozen predictions without training or rebuilding splits."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from day12.analyze import load, parity, FAMILIES
from day13.analyze import aligned, sources
from day13.core import cutoff, entropy, metrics
from day13.verify import verify

DIGESTS = dict(
    dataset_sha256="873c591eb4b133181236957c4a338cb6c01eac9b98ae266420380594cafd00c1",
    outer_manifest_sha256="1a201476d5f1adeada9b07dc6843e2192be1626d34dc22482a3e03bbb233324a",
    day9_inner_sha256="28e52070e20c64678ec6265a96d527c8c72e5b74bf26be0e75879b9fc9a00572")
POLICIES = ("all", "entropy", "agreement", "bootstrap_stable", "combined")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def masks(q, agreement):
    issued = q.entropy.to_numpy() <= q.limit.to_numpy()
    stable = ~((q.low.to_numpy() < .5) & (q.high.to_numpy() >= .5))
    return dict(zip(POLICIES, (np.ones(len(q), bool), issued, agreement,
                               stable, issued & agreement & stable)))


def frozen(data, root, synthetic=False):
    X, y, groups, folds, refs, meta = load(data, root, synthetic)
    old, mid = sources(root, meta)
    d = Path(root) / "day13"
    info = json.loads((d / "metadata.json").read_text())
    for key, value in dict(meta, target=.8, bootstrap_seed=13013).items():
        require(info.get(key) == value, "Day 13 metadata mismatch " + key)
    if not synthetic:
        require(all(meta[k] == v for k, v in DIGESTS.items()), "Historical digest")
        require(info["bootstrap_attempts"] == 50, "Historical refits")
    verify(d, synthetic)
    cols = ("p", "entropy", "limit", "low", "high")
    o = pd.read_csv(d / "private_oof.csv", converters=dict.fromkeys(cols, float))
    audit = pd.read_csv(d / "fold_audit.csv").set_index(["family", "outer_fold"])
    summary = pd.read_csv(d / "selective_summary.csv").set_index(["family", "policy"])
    require(set(o.family) == set(FAMILIES) and summary.index.is_unique, "Family or policy")
    require(o[list(cols)].apply(lambda s: s.between(0, 1)).all().all()
            and (o.low <= o.high).all(), "Invalid scores or intervals")
    ids = np.arange(len(y))
    tables = {f: aligned(o[o.family == f], ids, y, groups).reset_index(drop=True)
              for f in FAMILIES}
    agreement = (tables["logistic"].p.to_numpy() >= .5) == (
        tables["gradient_boosting"].p.to_numpy() >= .5)
    predictions = {}
    for fam, q in tables.items():
        p = q.p.to_numpy()
        require(np.array_equal(q.agree, agreement), "Agreement mismatch")
        require(np.allclose(q.entropy, entropy(p), atol=1e-12, rtol=0), "Entropy mismatch")
        for f, (tr, va) in enumerate(folds, 1):
            require(not set(groups[tr]).intersection(groups[va]), "Group overlap")
            require(q.iloc[va].outer_fold.eq(f).all(), "Outer fold mismatch")
            parity(p[va], refs[fam], va)
            prior = aligned(old[(old.family == fam) & (old.outer_fold == f)], va, y, groups)
            require(np.allclose(p[va], prior.p, atol=1e-6, rtol=0) and
                    np.array_equal(p[va] >= .5, prior.p >= .5), "Day 12 mismatch")
            inner = aligned(mid[(mid.family == fam) & (mid.outer_fold == f)], tr, y, groups)
            limit = cutoff(inner.probability)
            row = audit.loc[(fam, f)]
            require(row.candidate == refs[fam]["ids"][f-1], "Candidate mismatch")
            require(np.isclose(row.entropy_limit, limit, atol=1e-12, rtol=0)
                    and np.allclose(q.iloc[va].limit, limit, atol=1e-12, rtol=0),
                    "Entropy cutoff mismatch")
        policies = masks(q, agreement)
        for name, keep in policies.items():
            expected = summary.loc[(fam, name)]
            for k, v in metrics(y, p, groups, keep).items():
                require(np.isclose(v, expected[k], equal_nan=True, atol=1e-12, rtol=0),
                        "Policy mismatch " + k)
        predictions[fam] = (p, policies)
    return X, np.asarray(y), np.asarray(groups), predictions, meta
