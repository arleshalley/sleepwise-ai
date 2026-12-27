"""Conditional paired group bootstrap of fixed outer OOF predictions, NOT refit uncertainty."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, f1_score, brier_score_loss

CONTRASTS=[("logistic_tuned","logistic_fixed"),("gb_tuned","gb_fixed"),
           ("gb_fixed","logistic_fixed"),("gb_tuned","logistic_tuned"),
           ("family_selected","logistic_fixed"),("family_selected","gb_fixed")]


def three(y,p):
    return np.array([roc_auc_score(y,p),f1_score(y,p>=.5,zero_division=0),brier_score_loss(y,p)])


def paired_bootstrap(oof, n_boot=1000, seed=2026):
    if n_boot < 1:
        raise ValueError("n_boot >= 1 required")
    names=sorted(set(oof.model))
    base=oof[oof.model==names[0]].sort_values("profile_id")
    if base.profile_id.duplicated().any():
        raise ValueError("Duplicate profile in OOF")
    keys=["profile_id","group","outer_fold","actual"]
    prob={}
    for name in names:
        d=oof[oof.model==name].sort_values("profile_id")
        if not np.array_equal(base[keys].to_numpy(),d[keys].to_numpy()):
            raise ValueError("Unpaired OOF rows")
        p=d.probability.to_numpy()
        if not np.isfinite(p).all() or np.any((p<0)|(p>1)):
            raise ValueError("Invalid OOF probabilities")
        prob[name]=p
    y=base.actual.to_numpy()
    labels=base.group.to_numpy()
    clusters=[np.flatnonzero(labels==g) for g in np.unique(labels)]
    rng=np.random.default_rng(seed)
    point={name:three(y,p) for name,p in prob.items()}
    samples={name:[] for name in names}
    accepted=0
    # Resample whole reference groups with replacement, applying identical indices to every model.
    for _ in range(n_boot):
        idx=np.concatenate([clusters[j] for j in rng.integers(0,len(clusters),len(clusters))])
        if len(set(y[idx]))<2:
            continue
        accepted+=1
        for name,p in prob.items():
            samples[name].append(three(y[idx],p[idx]))
    if not accepted:
        raise ValueError("No bootstrap replicate contained both classes")
    rows=[]
    for model,ref in CONTRASTS:
        if model not in prob or ref not in prob:
            continue
        delta=point[model]-point[ref]
        dist=np.array(samples[model])-np.array(samples[ref])
        low,high=np.quantile(dist,[.025,.975],axis=0)
        for j,metric in enumerate(["roc_auc","f1","brier"]):
            rows.append(dict(model=model,reference=ref,metric=metric,delta=delta[j],
                             lower_95=low[j],upper_95=high[j],accepted_boot=accepted,
                             requested_boot=n_boot,groups=len(clusters),
                             scope="conditional fixed-OOF group bootstrap"))
    return pd.DataFrame(rows)
