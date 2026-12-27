"""Reuse Day 8 duplicate checks and exact Day 9 outer/inner memberships."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from day8.validation import audit_splits, make_splits, Infeasible, exposure_mask, FEATURES
from day9.validation import load_verified, data_digest, manifest_digest, FEATURE_SET, SEED

INNER_DIGEST = "28e52070e20c64678ec6265a96d527c8c72e5b74bf26be0e75879b9fc9a00572"
DATA_DIGEST = "873c591eb4b133181236957c4a338cb6c01eac9b98ae266420380594cafd00c1"

def inner_digest(m):
    cols=["outer_fold","inner_fold","profile_id","group","actual"]
    rows=m.sort_values(["outer_fold","profile_id"])[cols].astype(int).values.tolist()
    return hashlib.sha256(json.dumps(rows,separators=(",",":")).encode()).hexdigest()

def original_inner(m, membership, y, groups, outer):
    cols=["outer_fold","inner_fold","profile_id","group","actual"]
    if not set(cols)<=set(membership): raise ValueError("Missing Day 9 inner columns")
    a=membership[cols].copy()
    for c in cols:
        v=pd.to_numeric(a[c],errors="raise").to_numpy(dtype=float,copy=True)
        if not np.isfinite(v).all() or not np.equal(v,np.floor(v)).all():
            raise ValueError("Invalid inner assignment integer")
        a[c]=v.astype(int)
    if a.duplicated(["outer_fold","profile_id"]).any() or set(a.outer_fold)!=set(range(1,6)):
        raise ValueError("Invalid inner membership")
    result=[]
    for f,(tr,va) in enumerate(outer,1):
        z=a[a.outer_fold==f].sort_values("profile_id")
        if z.profile_id.tolist()!=sorted(tr.tolist()) or set(z.inner_fold)!={1,2,3}:
            raise ValueError("Day 9 inner coverage or fold mismatch")
        if not np.array_equal(z.group.to_numpy(),groups[z.profile_id]) or not np.array_equal(z.actual.to_numpy(),y[z.profile_id]):
            raise ValueError("Day 9 inner group/label mismatch")
        # local positions then map back to global profile IDs
        local=[(np.flatnonzero(z.inner_fold.to_numpy()!=k),np.flatnonzero(z.inner_fold.to_numpy()==k)) for k in (1,2,3)]
        audit_splits(y[tr],groups[tr],local,3)
        result.append([(tr[t],tr[v]) for t,v in local])
    return result,a

def load_inputs(raw, day8_manifest, day8_meta, day9_dir, synthetic=False):
    df,y,g,outer,m=load_verified(raw,day8_manifest,day8_meta,synthetic)
    d=Path(day9_dir)
    meta=json.loads((d/"metadata.json").read_text())
    if meta.get("synthetic") is not bool(synthetic) or meta.get("normalized_dataset_sha256")!=data_digest(df) or meta.get("verified_manifest_sha256")!=manifest_digest(m):
        raise ValueError("Day 9 dataset or manifest identity mismatch")
    if not synthetic and data_digest(df)!=DATA_DIGEST:
        raise ValueError("Dataset differs from actual audited Day 9 dataset")
    if (meta.get("protocol"),meta.get("feature_set"),meta.get("outer_folds"),meta.get("inner_folds"),meta.get("seed"),meta.get("search"),meta.get("threshold"))!=("F_near_inputs","reduced",5,3,42,"grid",.5):
        raise ValueError("Require original Day 9 grid run")
    from day9.validation import select_manifest
    prior_m=select_manifest(pd.read_csv(d/"outer_assignments.csv"))
    if manifest_digest(prior_m)!=manifest_digest(m):
        raise ValueError("Day 9 outer manifest differs from Day 8")
    middle,a=original_inner(m,pd.read_csv(d/"inner_assignments.csv"),y,g,outer)
    if not synthetic and inner_digest(a)!=INNER_DIGEST:
        raise ValueError("Day 9 inner manifest differs from audited assignment")
    selected=pd.read_csv(d/"selected_candidates.csv")
    selected=selected[selected.model.isin(["logistic_tuned","gb_tuned"])]
    if len(selected)!=10 or selected.duplicated(["outer_fold","model"]).any() or set(selected.outer_fold)!=set(range(1,6)):
        raise ValueError("Missing/duplicate Day 9 tuned selection")
    prior=pd.read_csv(d/"oof_predictions.csv")
    prior=prior[prior.model.isin(["logistic_tuned","gb_tuned"])]
    for name in ("logistic_tuned","gb_tuned"):
        q=prior[prior.model==name].sort_values("profile_id")
        if len(q)!=len(m) or not np.array_equal(q[["profile_id","group","outer_fold","actual"]].to_numpy(),m[["profile_id","group","fold","actual"]].to_numpy()):
            raise ValueError("Historical OOF membership mismatch")
        p=q.probability.to_numpy()
        if not np.isfinite(p).all() or np.any((p<0)|(p>1)): raise ValueError("Invalid historical OOF")
    return df,y,g,outer,m,middle,a,selected,prior

def feasible_splits(y,g,idx,n):
    """First feasible deterministic seed, checked only for group/class support."""
    idx=np.asarray(idx)
    for seed in range(SEED,SEED+64):
        try:
            splits=make_splits(y[idx],g[idx],n,seed)
            return [(idx[t],idx[v]) for t,v in splits],seed
        except Infeasible:
            continue
    raise Infeasible(f"No {n}-fold grouped split with both classes on {len(idx)} profiles; no row-level fallback")

def plan(y,g,outer,middle,df=None):
    """Preflight all nested splits, using labels/groups for feasibility only."""
    result=[]; audit=[]; membership=[]
    def check(scope,f,j,k,train,valid,forbidden,seed):
        train=np.asarray(train); valid=np.asarray(valid); forbidden=np.asarray(forbidden)
        if set(train)&set(valid) or (set(train)|set(valid))&set(forbidden):
            raise ValueError("Nested row overlap")
        if set(g[train])&set(g[valid]) or (set(g[train])|set(g[valid]))&set(g[forbidden]):
            raise ValueError("Nested group overlap")
        if set(y[train])!={0,1} or set(y[valid])!={0,1}: raise Infeasible("Missing class")
        if df is not None and exposure_mask(df,FEATURES[FEATURE_SET],train,valid).any():
            raise ValueError("Nested exact input exposure")
        audit.append(dict(scope=scope,outer_fold=f,middle_fold=j,calibration_fold=k,seed=seed,
                          train_n=len(train),valid_n=len(valid),train_groups=len(set(g[train])),
                          valid_groups=len(set(g[valid])),train_positives=int(y[train].sum()),
                          valid_positives=int(y[valid].sum()),group_overlap=0,forbidden_overlap=0))
        audit_id=len(audit)
        audit[-1]["audit_id"]=audit_id
        for role,rows in (("train",train),("valid",valid)):
            membership.extend(dict(audit_id=audit_id,role=role,profile_id=int(i),group=int(g[i]),actual=int(y[i])) for i in rows)
    for f,((ot,ov),parts) in enumerate(zip(outer,middle),1):
        check("outer",f,0,0,ot,ov,np.array([],dtype=int),42)
        stages=[]
        for j,(dt,dv) in enumerate(parts,1):
            check("middle",f,j,0,dt,dv,ov,42)
            cal,seed=feasible_splits(y,g,dt,3)
            sub=[]
            for k,(ct,cv) in enumerate(cal,1):
                check("calibration",f,j,k,ct,cv,np.r_[ov,dv],seed)
                tune,tseed=feasible_splits(y,g,ct,2)
                for l,(tt,tv) in enumerate(tune,1):
                    check("subtune",f,j,k,tt,tv,np.r_[ov,dv,cv],tseed)
                    audit[-1]["tuning_fold"]=l
                sub.append(tune)
            stages.append((cal,sub))
        result.append(stages)
    return result,pd.DataFrame(audit),pd.DataFrame(membership)
