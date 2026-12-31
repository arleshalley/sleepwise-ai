"""Fit, export, reload and validate before publishing a new local bundle."""
import argparse
import json
import math
from pathlib import Path
import platform
import subprocess
import tempfile
import numpy as np
import pandas as pd
import sklearn
import scipy
from threadpoolctl import threadpool_limits
from day8.models import positive_probability
from .develop import inputs, select
from .runtime import (CAT, NUM, FIELDS, FORMAT, DEFAULT, predict, digest,
                      read_model, require)


def write(path, obj):
    path.write_text(json.dumps(obj, allow_nan=False, sort_keys=True, indent=2)+"\n",
                    encoding="utf-8", newline="\n")


def export_tree(tree):
    t = tree.tree_
    return [[float(t.value[i,0,0])] if t.children_left[i] == -1 else
            [int(t.feature[i]), float(t.threshold[i]), int(t.children_left[i]),
             int(t.children_right[i])] for i in range(t.node_count)]


def export(X, models, winners, synthetic):
    lr, gb = (models[k]["model"] for k in ("logistic","gradient_boosting"))
    for pipe in models.values():
        require(list(pipe.classes_) == [0,1], "Unexpected class order")
    prep = models["logistic"]["preprocess"].named_transformers_
    sc = prep["numeric"]
    cats = {k:v.tolist() for k,v in zip(CAT,prep["categorical"].categories_,strict=True)}
    bounds = {k:[float(X[k].min()),float(X[k].max())] for k in NUM}
    probe = {k: sum(v)/2 for k,v in bounds.items()}
    probe.update({k:v[0] for k,v in cats.items()})
    prior = float(gb.init_.class_prior_[1])
    return dict(format=FORMAT, synthetic=synthetic, threshold=.5, features=FIELDS,
                target="Low_Sleep_Quality", winners=winners, probe=probe,
                schema=dict(bounds=bounds,categories=cats),
                logistic=dict(mean=sc.mean_.tolist(),scale=sc.scale_.tolist(),
                              coef=lr.coef_[0].tolist(),intercept=float(lr.intercept_[0])),
                gradient_boosting=dict(initial=math.log(prior/(1-prior)),
                                       rate=float(gb.learning_rate),
                                       trees=[export_tree(t) for t in gb.estimators_[:,0]]))


def parity(m, models, X):
    rows = X.to_dict("records") + [m["probe"]]
    for key, levels in m["schema"]["categories"].items():
        rows.extend({**m["probe"],key:v} for v in levels)
    for key, ends in m["schema"]["bounds"].items():
        rows.extend({**m["probe"],key:v} for v in ends)
    frame = pd.DataFrame(rows, columns=FIELDS)
    actual = [predict(m,r) for r in rows]
    gaps = {}
    for fam, pipe in models.items():
        p = positive_probability(pipe, frame)
        q = np.array([r[fam]["probability"] for r in actual])
        gaps[fam] = float(np.max(np.abs(p-q)))
        require(gaps[fam] <= 1e-10 and np.array_equal(p>=.5,q>=.5), "Export parity "+fam)
    return dict(rows=len(rows), max_delta=gaps, decision_mismatches=0)


def plot(trials, winners, path, synthetic):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1,2,figsize=(11,6),layout="constrained")
    for ax, (family,winner) in zip(axes,winners.items()):
        t = sorted([r for r in trials if r["family"]==family],key=lambda r:r["brier"])
        ax.barh([r["candidate_id"] for r in t],[r["brier"] for r in t],
                color=["#08776f" if r["candidate_id"]==winner else "#b9cbd9" for r in t])
        ax.invert_yaxis()
        ax.set_title("L1 logistic regression" if family=="logistic" else "Gradient boosting")
        ax.set_xlabel("Pooled development Brier loss")
    fig.suptitle(("Synthetic" if synthetic else "Historical")+" development search · selected in teal")
    fig.savefig(path,dpi=140)
    plt.close(fig)


def revision():
    try:
        return subprocess.check_output(["git","rev-parse","HEAD"],stderr=subprocess.DEVNULL,
                                       text=True).strip()
    except (OSError,subprocess.CalledProcessError):
        return None


def run(data, root, out, synthetic=False):
    from .checks import verify
    out = Path(out)
    if out.exists():
        raise FileExistsError("Choose a new version directory")
    X,y,g,folds,assignment,meta = inputs(data,root,synthetic)
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp, threadpool_limits(limits=1):
        d = Path(tmp)/"bundle"
        d.mkdir()
        trials,winners,models = select(X,y,folds)
        write(d/"model.json",export(X,models,winners,synthetic))
        pin = digest((d/"model.json").read_bytes())
        (d/"model.sha256").write_text(pin+"\n")
        model = read_model(d,synthetic,pin)
        checks = parity(model,models,X)
        write(d/"probe_expected.json",predict(model,model["probe"]))
        write(d/"trials.json",trials)
        pd.DataFrame(dict(profile_id=np.arange(len(y)),group=g,selection_fold=assignment)
                     ).to_csv(d/"selection_folds.csv",index=False)
        plot(trials,winners,d/"selection.png",synthetic)
        params = {f:p["model"].get_params(deep=False) for f,p in models.items()}
        meta.update(synthetic=synthetic,version=out.name,format=FORMAT,winners=winners,
                    parameters=params,parity=checks,git_head=revision(),
                    runtime=dict(python=platform.python_version(),numpy=np.__version__,
                                 pandas=pd.__version__,sklearn=sklearn.__version__,scipy=scipy.__version__),
                    source={p.name:digest(p.read_bytes()) for p in Path(__file__).parent.glob("*.py")})
        card = f"""# Sleepwise AI | {out.name}

Mode — {'Synthetic demonstration' if synthetic else 'Historical development fit'}.
Research use only. No diagnostic or treatment use.

The primary candidate is {winners['logistic']} and the challenger is {winners['gradient_boosting']}.
Both use all {len(y)} development profiles from {meta['groups']} inferred groups.
The target is the recorded low sleep quality label. Scores are uncalibrated.
A score of 0.5 or higher maps to 1. Invalid or unfamiliar inputs stop inference.
No entropy policy or clinical recommendation is included.

The search reused development data. There is no independent estimate for this fitted artifact.
Prior analyses found sensitivity to missing inputs and unequal deferral across subgroups.
Independent validation and a defined review pathway remain outstanding.

Portable model SHA-256 — {pin}
"""
        (d/"model_card.md").write_text(card,encoding="utf-8")
        meta["files"] = {p.name:digest(p.read_bytes()) for p in d.iterdir()}
        write(d/"manifest.json",meta)
        verify(d,synthetic,pin)
        if out.exists():
            raise FileExistsError(out)
        d.rename(out)
    print("Frozen",out,winners,checks)
    print("Model SHA-256",pin)
    return pin


if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("--data",default="data/processed/sleep_quality_model_dataset.csv")
    a.add_argument("--root",default="reports")
    a.add_argument("--out",default=DEFAULT)
    a.add_argument("--synthetic",action="store_true")
    args=a.parse_args()
    run(args.data,args.root,args.out,args.synthetic)
