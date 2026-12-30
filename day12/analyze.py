"""Frozen, paired, duplicate-aware robustness analysis."""
import argparse
import json
import platform
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from threadpoolctl import threadpool_limits
from day8.validation import REDUCED,exposure_mask
from day8.models import positive_probability
from day9.validation import data_digest,manifest_digest,select_manifest
from day9.search import candidates,fit_model
from day10.validation import original_inner,inner_digest
from day11.validation import verified_inputs,canonical_oof,FAMILIES
from .scenarios import cases,Novelty,GRID,S,T,SCALE,shifted
from .metrics import scores,intervals,check

def load(data,root,synthetic):
    d8,d9,d10,d11=[Path(root)/f"day{i}" for i in range(8,12)]
    read=lambda d:json.loads((d/"metadata.json").read_text())
    df,y,g,folds,m,_,ia,refs=verified_inputs(pd.read_csv(data),
        pd.read_csv(d8/"fold_assignments.csv"),read(d8),d9,d10,synthetic)
    expected=dict(dataset_sha256=data_digest(df),outer_manifest_sha256=manifest_digest(m),
                  day9_inner_sha256=inner_digest(ia),threshold=.5,synthetic=synthetic,
                  protocol="F_near_inputs",feature_set="reduced",profiles=len(y),groups=len(set(g)),
                  positives=int(y.sum()))
    meta=read(d11)
    for key,value in expected.items():
        if meta.get(key)!=value:
            raise ValueError("Day 11 metadata mismatch: "+key)
    if manifest_digest(select_manifest(pd.read_csv(d11/"outer_assignments.csv")))!=manifest_digest(m):
        raise ValueError("Day 11 outer mismatch")
    _,stored=original_inner(m,pd.read_csv(d11/"day9_inner_assignments.csv"),y,g,folds)
    if inner_digest(stored)!=inner_digest(ia):
        raise ValueError("Day 11 inner mismatch")
    prior=pd.read_csv(d11/"oof_predictions.csv")
    if len(prior)!=2*len(y) or set(prior.family)!=set(FAMILIES):
        raise ValueError("Incomplete Day 11 predictions")
    for fam in FAMILIES:
        q=canonical_oof(prior[prior.family==fam],m)
        if not q.candidate_id.equals(refs[fam]['day9'].candidate_id):
            raise ValueError("Candidate mismatch")
        if not np.array_equal(q.prediction,(q.probability>=.5).astype(int)):
            raise ValueError("Threshold mismatch")
        refs[fam]["day11"]=q
    return df[REDUCED],y,g,folds,refs,expected

def parity(p,ref,va):
    p=check(p)
    result={}
    for stage in ("day9","day10","day11"):
        q=ref[stage].iloc[va]
        gap=np.max(abs(p-q.probability.to_numpy()))
        if gap>1e-6 or not np.array_equal(p>=.5,q.prediction.to_numpy()):
            raise ValueError(f"{stage} clean prediction mismatch")
        result[stage+"_max_delta"]=gap
    return result

def envelope(model,x,p):
    a=np.stack([positive_probability(model,shifted(x,{S:s,T:t})) for s,t in GRID])
    if not np.allclose(a[4],p,atol=1e-10,rtol=0):
        raise ValueError("Grid center mismatch")
    return a.min(0),a.max(0)

def summarize(rows,n_boot):
    reps=[]
    ci=[]
    for name,d in rows.groupby("scenario"):
        effects={}
        for fam,z in d.groupby("family"):
            for r,q in z.groupby("repeat"):
                reps.append(dict(family=fam,scenario=name,repeat=r,
                    **scores(q.actual,q.p,q.clean,q.group),flag_rate=q.flag.mean(),
                    unseen_rate=q.unseen.mean(),changed_rate=q.changed.mean(),
                    masked_fraction=q.masked.mean(),train_match_rate=q.match.mean()))
            v=z.assign(delta=(z.p-z.actual)**2-(z.clean-z.actual)**2)
            e=v.groupby("profile_id").agg(group=("group","first"),effect=("delta","mean"))
            effects[fam]=e
        a,b=[effects[f] for f in FAMILIES]
        if not a.group.equals(b.group):
            raise ValueError("Unpaired profiles")
        av,bv=a.effect.to_numpy(),b.effect.to_numpy()
        for rec in intervals(a.group,dict(LR=av,GB=bv,GB_minus_LR=bv-av),n_boot):
            ci.append(dict(scenario=name,**rec))
    rep=pd.DataFrame(reps)
    keys=["family","scenario"]
    summary=rep.groupby(keys).mean(numeric_only=True).drop(columns="repeat")
    summary["repetitions"]=rep.groupby(keys).size()
    summary["delta_repeat_sd"]=rep.groupby(keys).delta_brier.std()
    return rep,summary.reset_index(),pd.DataFrame(ci)

def run(data,root,out,*,synthetic=False,repeats=30,n_boot=1000,plots=True):
    out=Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Choose an empty output directory")
    if repeats<1 or n_boot<2:
        raise ValueError("Invalid experiment counts")
    X,y,g,folds,refs,meta=load(data,root,synthetic)
    lookup={c.candidate_id:c for c in candidates("grid")}
    audit,records,bounds=[],[],[]
    with threadpool_limits(limits=1):
        for f,(tr,va) in enumerate(folds,1):
            train=X.iloc[tr].reset_index(drop=True)
            x=X.iloc[va].reset_index(drop=True)
            if set(g[tr])&set(g[va]) or exposure_mask(X,REDUCED,tr,va).any():
                raise ValueError("Clean split exposure")
            novelty=Novelty(train,g[tr])
            models={}
            train_index=pd.MultiIndex.from_frame(train)
            for fam in FAMILIES:
                cid=refs[fam]["ids"][f-1]
                c=lookup[cid]
                if not synthetic and fam=="logistic" and c.params.get("regularization")!="l1":
                    raise ValueError("Expected L1")
                model,_=fit_model(c,X,y,tr)
                p=positive_probability(model,x)
                gaps=parity(p,refs[fam],va)
                models[fam]=(model,p)
                audit.append(dict(family=fam,outer_fold=f,candidate_id=cid,train_n=len(tr),
                    valid_n=len(va),valid_groups=len(set(g[va])),group_overlap=0,
                    exact_exposure=0,novelty_cut=novelty.cut,**gaps))
            for fam,(model,p) in models.items():
                low,high=envelope(model,x,p)
                bounds.append(pd.DataFrame(dict(family=fam,profile_id=va,group=g[va],outer_fold=f,
                    clean=p,low=low,high=high,max_change=np.maximum(high-p,p-low),
                    can_flip=(low<.5)&(high>=.5))))
            for name,r,z,mask in cases(train,x,f,repeats):
                dist,unseen,flag=novelty.score(z)
                changed=z.ne(x).any(axis=1).to_numpy()
                match=pd.MultiIndex.from_frame(z).isin(train_index)
                for fam,(model,p) in models.items():
                    prob=check(positive_probability(model,z))
                    records.append(pd.DataFrame(dict(scenario=name,repeat=r,family=fam,
                        outer_fold=f,profile_id=va,group=g[va],actual=y[va],clean=p,p=prob,
                        distance=dist,unseen=unseen,flag=flag,changed=changed,masked=mask,match=match)))
            print(f"Verified and stressed fold {f}",flush=True)
    rows=pd.concat(records,ignore_index=True)
    keys=["scenario","repeat","family"]
    if rows.duplicated(keys+["profile_id"]).any() or not rows.groupby(keys).size().eq(len(y)).all():
        raise ValueError("OOF coverage failure")
    rep,summary,ci=summarize(rows,n_boot)
    grid=pd.concat(bounds,ignore_index=True)
    grid_summary=grid.groupby("family",as_index=False).agg(n=("can_flip","size"),
        vulnerable=("can_flip","sum"),flip_fraction=("can_flip","mean"),
        mean_max_change=("max_change","mean"),largest_change=("max_change","max"))
    mix=[]
    for fam,z in rows[rows.scenario=="clean"].groupby("family"):
        a=X.iloc[z.profile_id.to_numpy()]["Age"].to_numpy()
        for label,w in [("observed",np.ones(len(a))),("age_ge40_double",np.where(a>=40,2.,1.)),
                        ("age_lt40_double",np.where(a<40,2.,1.))]:
            metrics=scores(z.actual,z.p,z.clean,z.group,w)
            mix.append(dict(family=fam,mix=label,**{k:metrics[k] for k in
                ["brier","roc_auc","sensitivity","specificity","prevalence","effective_n"]}))
    tables=dict(parity=pd.DataFrame(audit),scenario_summary=summary,repeat_metrics=rep,
                paired_bootstrap=ci,case_mix=pd.DataFrame(mix),grid_summary=grid_summary,
                private_grid=grid,private_predictions=rows)
    out.mkdir(parents=True,exist_ok=True)
    for name,q in tables.items():
        q.to_csv(out/(name+".csv"),index=False)
    meta.update(repeats=repeats,bootstrap=n_boot,seed=12042,bootstrap_seed=12043,
                scales=SCALE,grid=GRID,python=platform.python_version(),sklearn=sklearn.__version__,
                pandas=pd.__version__,numpy=np.__version__,scope="Simulated input stress, fixed labels")
    (out/"metadata.json").write_text(json.dumps(meta,indent=2))
    if plots:
        from .visualize import plot_all
        plot_all(out)
    print(summary[summary.scenario=="clean"].to_string(index=False))
    return tables

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",default="data/processed/sleep_quality_model_dataset.csv")
    parser.add_argument("--root",default="reports")
    parser.add_argument("--out",default="reports/day12")
    parser.add_argument("--synthetic",action="store_true")
    parser.add_argument("--no-plots",action="store_true")
    a=parser.parse_args()
    run(a.data,a.root,a.out,synthetic=a.synthetic,plots=not a.no_plots)
