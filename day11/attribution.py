"""Exact, finite-background interventional SHAP on original feature groups."""
from __future__ import annotations
from itertools import combinations
from math import comb,exp
import numpy as np
import pandas as pd
from scipy.special import expit
from day8.models import positive_probability

INCREMENTS={"Age":10.,"Sleep Duration":1.,"Physical Activity Level":10.,
            "Stress Level":1.,"Systolic_BP":10.,"Heart Rate":10.}
ZERO_TOL=1e-8

def score(model,X):
    # Both verified families have binary decision scores in positive-class log odds.
    if list(model.classes_)!=[0,1]:raise ValueError("Expected binary 0/1 classifier")
    z=np.asarray(model.decision_function(X),dtype=float).reshape(-1)
    if len(z)!=len(X) or not np.isfinite(z).all():raise ValueError("Invalid logit scores")
    return z

def background_indices(groups,train,n_groups=12,seed=42):
    """Sample distinct training groups, then one profile per sampled group."""
    g=np.asarray(groups); tr=np.asarray(train,dtype=int)
    if n_groups<1 or len(set(tr))!=len(tr) or not len(tr):raise ValueError("Invalid background")
    rng=np.random.default_rng(seed); ug=np.unique(g[tr])
    pick=rng.choice(ug,size=min(n_groups,len(ug)),replace=False)
    return np.array([rng.choice(tr[g[tr]==k]) for k in sorted(pick)],dtype=int)

def shap_from_values(values,m):
    v=np.asarray(values,dtype=float)
    if m<1 or len(v)!=2**m or not np.isfinite(v).all():raise ValueError("Invalid coalitions")
    phi=np.zeros(m)
    for mask in range(2**m):
        k=mask.bit_count()
        if k==m:continue
        w=1/(m*comb(m-1,k))
        for j in range(m):
            if not mask&(1<<j):phi[j]+=w*(v[mask|(1<<j)]-v[mask])
    if not np.isclose(v[0]+phi.sum(),v[-1],rtol=1e-9,atol=1e-9):
        raise RuntimeError("SHAP additivity failed")
    return phi

def exact_shap(model,x,background):
    """Exact enumeration for a finite training-group background, in log-odds units."""
    features=list(background.columns); m=len(features); b=len(background)
    if m>10 or m<1 or b<1 or list(x.index)!=features:
        raise ValueError("Require 1–10 aligned raw features and nonempty background")
    masks=np.arange(2**m,dtype=np.int64)
    # All one-hot levels of a categorical source variable stay together because
    # the coalition is built in raw feature space before the fitted pipeline.
    h=background.iloc[np.tile(np.arange(b),len(masks))].reset_index(drop=True).copy()
    for j,c in enumerate(features):
        present=np.repeat((masks&(1<<j))!=0,b)
        h.loc[present,c]=x[c]
    v=score(model,h).reshape(len(masks),b).mean(axis=1)
    phi=shap_from_values(v,m)
    one=pd.DataFrame([x],columns=features)
    actual=float(score(model,one)[0]); prob=float(positive_probability(model,one)[0])
    if not np.isclose(v[-1],actual,rtol=1e-9,atol=1e-9) or not np.isclose(expit(actual),prob,atol=1e-9):
        raise RuntimeError("Decision score/probability parity failure")
    return float(v[0]),phi,actual,prob

def linear_coefficients(model,fold):
    """Numeric raw-unit contrasts and all pairwise observed category contrasts."""
    pre=model.named_steps["preprocess"]; est=model.named_steps["model"]
    beta=np.asarray(est.coef_,dtype=float).reshape(-1)
    if list(est.classes_)!=[0,1] or not np.isfinite(beta).all():raise ValueError("Bad linear coefficients")
    rows=[]; sparse=[]
    for name,transformer,cols in pre.transformers_:
        if name=="remainder":continue
        idx=pre.output_indices_[name]
        vs=beta[idx]
        if name=="numeric":
            if not hasattr(transformer,"scale_") or len(cols)!=len(vs):raise ValueError("Expected train-only scaler")
            for j,c in enumerate(cols):
                inc=INCREMENTS[c]; raw=vs[j]/transformer.scale_[j]; delta=raw*inc
                rows.append(dict(outer_fold=fold,feature=c,contrast=f"+{inc:g} original units",
                                 reference="",level="",coefficient_standardized=float(vs[j]),coefficient_raw_unit=float(raw),
                                 delta_log_odds=float(delta),odds_ratio=exp(delta)))
                sparse.append(dict(outer_fold=fold,feature=c,encoded_count=1,nonzero_count=int(abs(vs[j])>ZERO_TOL)))
        elif name=="categorical":
            offset=0
            for c,levels in zip(cols,transformer.categories_):
                if len(levels)<1:raise ValueError("Empty categories")
                v=vs[offset:offset+len(levels)];offset+=len(levels)
                sparse.append(dict(outer_fold=fold,feature=c,encoded_count=len(v),nonzero_count=int((np.abs(v)>ZERO_TOL).sum())))
                # Full one-hot coefficients have no fixed omitted reference.
                # Compare explicit pairs, not exp(dummy coefficient).
                pairs=sorted(zip(map(str,levels),v),key=lambda t:t[0])
                for (a,ba),(b,bb) in combinations(pairs,2):
                    d=float(bb-ba)
                    rows.append(dict(outer_fold=fold,feature=c,contrast=f"{b} vs {a}",reference=a,level=b,
                                     coefficient_standardized=np.nan,coefficient_raw_unit=np.nan,
                                     delta_log_odds=d,odds_ratio=exp(d)))
            if offset!=len(vs):raise ValueError("Unexpected encoder dimensionality")
        else:raise ValueError("Unexpected transformer")
    if sum(r["encoded_count"] for r in sparse)!=len(beta):raise ValueError("Coefficient coverage mismatch")
    return rows,sparse

def coefficient_summary(rows):
    d=pd.DataFrame(rows); result=[]
    for (feature,contrast),q in d.groupby(["feature","contrast"],sort=True):
        v=q.delta_log_odds.to_numpy(); nz=np.abs(v)>ZERO_TOL
        pos=int((v>ZERO_TOL).sum());neg=int((v < -ZERO_TOL).sum())
        result.append(dict(feature=feature,contrast=contrast,folds_present=q.outer_fold.nunique(),
                           folds_positive=pos,folds_negative=neg,folds_zero=int((~nz).sum()),
                           sign_agreement_nonzero=max(pos,neg)/int(nz.sum()) if nz.any() else np.nan,
                           median_delta_log_odds=float(np.median(v)),min_delta_log_odds=float(v.min()),
                           max_delta_log_odds=float(v.max()),median_odds_ratio=float(np.median(q.odds_ratio)),
                           min_odds_ratio=float(q.odds_ratio.min()),max_odds_ratio=float(q.odds_ratio.max())))
    return pd.DataFrame(result)

def summarize_shap(rows):
    d=pd.DataFrame(rows).assign(abs_shap=lambda z:z.shap_log_odds.abs())
    fold=d.groupby(["family","outer_fold","feature"],as_index=False).agg(mean_abs_shap=("abs_shap","mean"),mean_signed_shap=("shap_log_odds","mean"),n=("profile_id","size"))
    fold["rank"]=fold.groupby(["family","outer_fold"]).mean_abs_shap.rank(ascending=False,method="average")
    summary=d.groupby(["family","feature"],as_index=False).agg(mean_abs_shap=("abs_shap","mean"),mean_signed_shap=("shap_log_odds","mean"),n=("profile_id","size"))
    # Equal-group weighted summary guards against high frequency groups dominating.
    group=d.groupby(["family","feature","group"],as_index=False).abs_shap.mean()
    means=group.groupby(["family","feature"]).abs_shap.mean().rename("group_equal_mean_abs_shap").reset_index()
    stability=fold.groupby(["family","feature"],as_index=False).agg(fold_mean_abs_sd=("mean_abs_shap","std"),median_rank=("rank","median"),min_rank=("rank","min"),max_rank=("rank","max"))
    return fold,summary.merge(means).merge(stability)
