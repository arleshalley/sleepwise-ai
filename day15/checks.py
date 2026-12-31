from pathlib import Path
import json
import numpy as np
import pandas as pd
from day9.search import choose
from .runtime import read_model, predict, require, digest, FORMAT
from .develop import grid, SEED


def verify(path, synthetic=False, pin=None):
    d = Path(path)
    meta = json.loads((d/"manifest.json").read_text())
    require(meta["format"]==FORMAT and meta["synthetic"] is synthetic
            and meta["selection_seed"]==SEED and meta["historical_folds"]==5, "Mode or design")
    names = {"model.json","model.sha256","trials.json","probe_expected.json",
             "selection.png","selection_folds.csv","model_card.md"}
    require(set(meta["files"])==names, "Incomplete manifest")
    for name in names:
        require(digest((d/name).read_bytes())==meta["files"][name], "Changed "+name)
    if not synthetic:
        from day14.inputs import DIGESTS
        require((meta["profiles"],meta["groups"],meta["positives"])==(109,51,36)
                and meta["dataset_sha256"]==DIGESTS["dataset_sha256"]
                and meta["outer_sha256"]==DIGESTS["outer_manifest_sha256"], "Historical identity")
    m = read_model(d,synthetic,pin)
    require((d/"model.sha256").read_text().strip()==meta["files"]["model.json"], "Digest")
    f = pd.read_csv(d/"selection_folds.csv")
    require(sorted(f.profile_id)==list(range(meta["profiles"])) and
            f.group.nunique()==meta["groups"] and not f.isna().any().any()
            and set(f.selection_fold)=={1,2,3} and f.groupby("group").selection_fold.nunique().eq(1).all(),
            "Selection partition")
    trials = json.loads((d/"trials.json").read_text())
    require(len(trials)==19 and [t["candidate_id"] for t in trials]==[c.candidate_id for c in grid()]
            and all(0<=r["brier"]<=1 and 0<=r["roc_auc"]<=1 for r in trials), "Candidate grid")
    expected = {k:choose(trials,k)["candidate_id"] for k in ("logistic","gradient_boosting")}
    require(expected==m["winners"]==meta["winners"], "Selection mismatch")
    require(meta["parity"]["decision_mismatches"]==0 and
            max(meta["parity"]["max_delta"].values())<=1e-10, "Parity")
    actual = predict(m,m["probe"])
    ref = json.loads((d/"probe_expected.json").read_text())
    for k in expected:
        require(actual[k]["decision"]==ref[k]["decision"] and
                np.isclose(actual[k]["probability"],ref[k]["probability"],rtol=0,atol=1e-12),
                "Probe mismatch")
    print("Day 15 bundle checks passed", "synthetic" if synthetic else "historical")
    return meta
