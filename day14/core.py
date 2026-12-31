"""Profile rates with paired resampling of whole inferred groups."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from .inputs import require, POLICIES

SEED = 14014
FIELDS = ("Gender", "Age band", "BMI Category", "Occupation", "Gender by age")
RATES = ("coverage", "positive_coverage", "negative_coverage", "detection",
         "sensitivity", "specificity", "fpr", "fnr", "risk", "selection", "brier")


def partitions(x):
    age = x.Age.to_numpy()
    require(np.isfinite(age).all(), "Missing age")
    band = np.where(age < 40, "Under 40", "40 and over")
    labels = {}
    for key in ("Gender", "BMI Category", "Occupation"):
        require(x[key].notna().all(), "Missing category")
        labels[key] = x[key].astype(str).to_numpy()
    labels["Age band"] = band
    labels["Gender by age"] = np.array([f"{s} / {b}" for s, b in zip(labels["Gender"], band)])
    yield "Overall", "All", np.ones(len(x), bool)
    for field in FIELDS:
        for level in np.unique(labels[field]):
            yield field, level, labels[field] == level


def weights(groups, B):
    require(B >= 20, "At least 20 bootstrap draws")
    _, ix = np.unique(groups, return_inverse=True)
    m = int(ix.max()) + 1
    require(m >= 2, "Need multiple groups")
    draws = np.random.default_rng(SEED).multinomial(m, np.full(m, 1/m), size=B)
    return np.vstack([np.ones(m), draws])[:, ix]


def components(y, p, keep):
    require(np.isin(y, [0, 1]).all() and np.isfinite(p).all()
            and ((p >= 0) & (p <= 1)).all(), "Invalid label or probability")
    pos, neg, h = y == 1, y == 0, p >= .5
    all_rows = np.ones(len(y), bool)
    tp, fn = keep & pos & h, keep & pos & ~h
    tn, fp = keep & neg & ~h, keep & neg & h
    counts = dict(n=all_rows, positive=pos, accepted=keep, tp=tp, fn=fn, tn=tn, fp=fp,
                  deferred_positive=pos & ~keep, deferred_negative=neg & ~keep)
    pairs = [(keep, all_rows), (keep & pos, pos), (keep & neg, neg), (tp, pos),
             (tp, keep & pos), (tn, keep & neg), (fp, keep & neg), (fn, keep & pos),
             (fp | fn, keep), (keep & h, all_rows), (keep * (y-p)**2, keep)]
    return counts, np.column_stack([v for pair in pairs for v in pair]).astype(float)


def rates(matrix, mask, groups, w):
    subset = matrix * mask[:, None]
    sums = w @ subset
    a, b = sums[:, ::2], sums[:, 1::2]
    values = np.divide(a, b, out=np.full_like(a, np.nan), where=b > 0)
    support = [len(np.unique(groups[col > 0])) for col in subset[:, 1::2].T]
    return values, b[0].astype(int), np.array(support)


def interval(v, n, g):
    z = v[1:][np.isfinite(v[1:])]
    if not np.isfinite(v[0]):
        status = "undefined"
    elif n < 10 or g < 5:
        status = "sparse"
    elif len(z) < .95 * (len(v)-1):
        status = "few_valid"
    elif np.ptp(z) < 1e-12:
        status = "constant"
    else:
        status = "reported"
    lo, hi = np.quantile(z, [.025, .975]) if status == "reported" else (np.nan, np.nan)
    return dict(estimate=v[0], low=lo, high=hi, valid=len(z), status=status)


def compare(rows, key, kind, left, right=None):
    a, n, g = left
    if right is None:
        values, nn, gg = a, n, g
    else:
        b, nn, gg = right
        values = a - b
    for i, metric in enumerate(RATES):
        rows.append(dict(**key, comparison=kind, metric=metric, denominator=n[i],
                         groups=g[i], reference_n=nn[i] if right is not None else 0,
                         reference_groups=gg[i] if right is not None else 0,
                         **interval(values[:, i], min(n[i], nn[i]), min(g[i], gg[i]))))


def audit(x, y, groups, predictions, B=2000):
    w = weights(groups, B)
    parts = list(partitions(x))
    counts, estimates = [], []
    with threadpool_limits(limits=1):
        for policy in POLICIES:
            inputs = {f: components(y, p, masks[policy]) for f, (p, masks) in predictions.items()}
            for field, level, subset in parts:
                pair = {}
                key = dict(policy=policy, field=field, level=level)
                for family, (c, matrix) in inputs.items():
                    k = dict(**key, family=family)
                    counts.append(dict(**k, groups=len(np.unique(groups[subset])),
                                       **{j: int(v[subset].sum()) for j, v in c.items()}))
                    left = rates(matrix, subset, groups, w)
                    pair[family] = left
                    compare(estimates, k, "rate", left)
                    if field != "Overall":
                        compare(estimates, k, "level_minus_rest", left,
                                rates(matrix, ~subset, groups, w))
                compare(estimates, dict(**key, family="paired"), "gb_minus_lr",
                        pair["gradient_boosting"], pair["logistic"])
    return pd.DataFrame(counts), pd.DataFrame(estimates)
