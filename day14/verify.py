from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import pandas as pd
from .inputs import require, DIGESTS, POLICIES
from .core import FIELDS, RATES, SEED


def verify(out, synthetic=False):
    d = Path(out)
    meta = json.loads((d / "metadata.json").read_text())
    require(meta["synthetic"] is synthetic and meta["seed"] == SEED and meta["threshold"] == .5
            and meta["age_boundary"] == 40 and meta["protocol"] == "F_near_inputs"
            and meta["feature_set"] == "reduced", "Report mode or design")
    for name in ("counts.csv", "estimates.csv", "overall.csv"):
        require(hashlib.sha256((d / name).read_bytes()).hexdigest() == meta["hashes"][name],
                "Report changed " + name)
    c = pd.read_csv(d / "counts.csv")
    e = pd.read_csv(d / "estimates.csv")
    base = c[c.field == "Overall"]
    require(set(c.field) == set(FIELDS) | {"Overall"} and set(c.policy) == set(POLICIES)
            and set(c.family) == {"logistic", "gradient_boosting"}, "Incomplete audit")
    key = ["family", "policy", "field", "level"]
    require(not c.duplicated(key).any() and not e.duplicated(key+["metric","comparison"]).any(),
            "Repeated row")
    require(len(base) == 10 and base.n.eq(meta["profiles"]).all()
            and base.positive.eq(meta["positives"]).all() and base.groups.eq(meta["groups"]).all(),
            "Cohort mismatch")
    require((c.tp+c.fn+c.fp+c.tn == c.accepted).all() and
            (c.tp+c.fn+c.deferred_positive == c.positive).all() and
            (c.accepted+c.deferred_positive+c.deferred_negative == c.n).all(), "Accounting")
    cols = ["n","positive","tp","tn","fp","fn","accepted","deferred_positive","deferred_negative"]
    for field in FIELDS:
        sums = c[c.field == field].groupby(key[:2])[cols].sum()
        require(sums.equals(base.set_index(key[:2])[cols].sort_index()), "Partition " + field)
    require(set(e.metric) == set(RATES) and len(e) == (2*len(c)-10+len(c)//2)*len(RATES),
            "Estimate grid")
    show = e.status == "reported"
    require(e.valid.between(0, meta["draws"]).all() and
            (e.estimate.isna() == (e.status == "undefined")).all() and
            e.loc[~show, ["low","high"]].isna().all().all() and
            (e.loc[show,"low"] <= e.loc[show,"high"]).all(), "Interval accounting")
    if not synthetic:
        require(meta["draws"] == 2000 and all(meta[k] == v for k,v in DIGESTS.items()),
                "Historical metadata")
        for fam, expected in {
            "logistic": [(109,35,1,3),(84,21,0,0),(105,33,1,2),(78,15,0,1),(71,13,0,0)],
            "gradient_boosting": [(109,33,3,3),(91,26,0,1),(105,33,1,2),(70,7,0,0),(70,7,0,0)]
        }.items():
            actual = base[base.family == fam].set_index("policy").loc[list(POLICIES)]
            require(np.array_equal(actual[["accepted","tp","fn","fp"]], expected), "Day 13 totals")
    print("Day 14 report checks passed", "synthetic" if synthetic else "historical")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--out", default="reports/day14")
    a.add_argument("--synthetic", action="store_true")
    args = a.parse_args()
    verify(args.out, args.synthetic)
