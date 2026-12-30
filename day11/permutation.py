"""Matched-size block permutation inside held-out folds, never across folds."""
from __future__ import annotations
import numpy as np
import pandas as pd
from day8.models import positive_probability

def block_permutation(groups,seed):
    g=np.asarray(groups); rng=np.random.default_rng(seed); donor=np.arange(len(g)); eligible=np.zeros(len(g),bool)
    by={}
    for k in np.unique(g):
        loc=np.flatnonzero(g==k);by.setdefault(len(loc),[]).append(loc)
    for blocks in by.values():
        if len(blocks)<2:continue
        order=rng.permutation(len(blocks))
        for a,b in zip(order,np.roll(order,-1)):
            receiver=blocks[a]; source=blocks[b]
            donor[receiver]=source;eligible[receiver]=True
    if sorted(donor.tolist())!=list(range(len(g))) or np.any(g[donor[eligible]]==g[eligible]):
        raise RuntimeError("Invalid group permutation")
    return donor,eligible

def fold_importance(model,X,y,groups,base,fold,family,repeats=30,seed=2026):
    g=np.asarray(groups);y=np.asarray(y);base=np.asarray(base);loss=(base-y)**2
    if repeats<1 or len(X)!=len(g) or len(y)!=len(g):raise ValueError("Invalid permutation inputs")
    result=[]
    for r in range(repeats):
        donor,eligible=block_permutation(g,seed+1000*fold+r)
        for feature in X.columns:
            h=X.copy(); replacement=X[feature].to_numpy()[donor]; original=X[feature].to_numpy()
            h[feature]=replacement
            delta=(positive_probability(model,h)-y)**2-loss
            changed=eligible&(replacement!=original)
            sums=pd.DataFrame({"group":g,"delta":delta}).groupby("group").delta.mean()
            result.append(dict(family=family,outer_fold=fold,repeat=r+1,feature=feature,n=len(y),groups=len(sums),
                               eligible_profiles=int(eligible.sum()),eligible_groups=len(set(g[eligible])),
                               changed_profiles=int(changed.sum()),delta_brier_sum=float(delta.sum()),
                               eligible_delta_sum=float(delta[eligible].sum()),group_delta_sum=float(sums.sum())))
    return result

def pool_importance(rows):
    d=pd.DataFrame(rows)
    q=d.groupby(["family","feature","repeat"],as_index=False)[["n","groups","eligible_profiles","eligible_groups","changed_profiles","delta_brier_sum","eligible_delta_sum","group_delta_sum"]].sum()
    q["delta_brier"]=q.delta_brier_sum/q.n
    q["eligible_delta_brier"]=q.eligible_delta_sum/q.eligible_profiles.replace(0,np.nan)
    q["group_equal_delta_brier"]=q.group_delta_sum/q.groups
    q["eligible_coverage"]=q.eligible_profiles/q.n
    q["changed_fraction"]=q.changed_profiles/q.n
    s=q.groupby(["family","feature"],as_index=False).agg(delta_brier_mean=("delta_brier","mean"),delta_brier_sd=("delta_brier","std"),
                eligible_delta_brier_mean=("eligible_delta_brier","mean"),group_equal_delta_brier_mean=("group_equal_delta_brier","mean"),
                eligible_coverage=("eligible_coverage","mean"),changed_fraction=("changed_fraction","mean"),repeats=("repeat","size"))
    return q,s
