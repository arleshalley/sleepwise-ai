"""Day 13. Run from the original Sleepwise repository root."""
from pathlib import Path
import argparse,json,platform
import numpy as np
import pandas as pd
import sklearn
from threadpoolctl import threadpool_limits
from day12.analyze import load,parity,FAMILIES
from day12.scenarios import S,T,cases
from day9.search import candidates,fit_model
from day8.models import positive_probability
from .core import (check,entropy,cutoff,metrics,bootstrap,conformal,gate,day12_mask)

def aligned(q,ids,y,g):
    q=q.sort_values("profile_id")
    if not np.array_equal(q.profile_id,ids) or not np.array_equal(q.actual,y[ids]) or not np.array_equal(q.group,g[ids]):
        raise ValueError("Profile, outcome or group mismatch")
    return q

def sources(root,meta):
    d=Path(root)/"day12"
    info=json.loads((d/"metadata.json").read_text())
    for k,v in dict(meta,seed=12042,repeats=30).items():
        if info.get(k)!=v:
            raise ValueError("Day 12 metadata mismatch "+k)
    old=pd.read_csv(d/"private_predictions.csv")
    old=old[old.scenario=="clean"]
    mid=pd.read_csv(Path(root)/"day10/middle_oof.csv")
    mid=mid[mid.method=="raw"]
    for q in (old,mid):
        if set(q.family)!=set(FAMILIES) or set(q.outer_fold)!=set(range(1,6)):
            raise ValueError("Missing historical fold or family")
    return old,mid

def replay(train,x,f):
    """Mask before scoring. Complete-case policy rejects every missing field."""
    for name,r,z,_ in cases(train,x,f,30):
        if name.startswith("mcar"):
            mask=day12_mask(x,f,r,.1 if name=="mcar_10%" else .3)
            z=x.mask(mask)
        elif name.startswith("missing_"):
            z=x.copy()
            z[name[len("missing_"):]]=np.nan
        yield name,r,z

def stress_table(d):
    # Pool the five disjoint folds first. Then average each run's counts.
    keys=["family","scenario","repeat"]
    a=d.groupby(keys).sum(numeric_only=True).reset_index()
    a["coverage"]=a.accepted/a.n
    a["risk"]=a.errors/a.accepted.replace(0,np.nan)
    a["positive_coverage"]=a.accepted_positive/a.positive
    q=a.groupby(keys[:2]).mean(numeric_only=True).drop(columns="repeat")
    q["scored_repeats"]=a.groupby(keys[:2]).risk.count()
    q["repetitions"]=a.groupby(keys[:2]).size()
    return q.reset_index(),a

def run(data,root,out,*,synthetic=False,B=50,plots=True):
    out=Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Choose an empty output directory")
    X,y,g,folds,refs,meta=load(data,root,synthetic)
    old,mid=sources(root,meta)
    lookup={c.candidate_id:c for c in candidates("grid")}
    records,audits,sets,stress=[],[],[],[]
    with threadpool_limits(limits=1):
        for f,(tr,va) in enumerate(folds,1):
            if set(g[tr])&set(g[va]):
                raise ValueError("Outer group overlap")
            x=X.iloc[va].reset_index(drop=True)
            train=X.iloc[tr].reset_index(drop=True)
            models={}
            for fam in FAMILIES:
                cid=refs[fam]["ids"][f-1]
                c=lookup[cid]
                if not synthetic and fam=="logistic" and c.params.get("regularization")!="l1":
                    raise ValueError("Expected L1 reference")
                inner=aligned(mid[(mid.family==fam)&(mid.outer_fold==f)],tr,y,g)
                limit=cutoff(inner.probability)
                model,_=fit_model(c,X,y,tr)
                p=check(positive_probability(model,x))
                gaps=parity(p,refs[fam],va)
                z=aligned(old[(old.family==fam)&(old.outer_fold==f)],va,y,g)
                for key in ("p","clean"):
                    a=check(z[key])
                    if np.max(abs(p-a))>1e-6 or not np.array_equal(p>=.5,a>=.5):
                        raise ValueError("Day 12 parity failure")
                sd,quant,log=bootstrap(c,X,y,g,tr,va,f,B)
                audits.append(dict(family=fam,outer_fold=f,candidate=cid,train_n=len(tr),valid_n=len(va),
                    valid_groups=len(set(g[va])),group_overlap=0,day12_max_delta=max(abs(p-z.p.to_numpy())),
                    entropy_limit=limit,inner_coverage=(entropy(inner.probability)<=limit).mean(),**log,**gaps))
                records.append(pd.DataFrame(dict(family=fam,outer_fold=f,profile_id=va,group=g[va],
                    actual=y[va],p=p,entropy=entropy(p),margin=abs(p-.5),bootstrap_sd=sd,
                    low=quant[0],high=quant[1],limit=limit)))
                models[fam]=(model,limit)
                fixed=lookup["lr_04" if fam=="logistic" else "gb_09"]
                sets.append(conformal(fixed,X,y,g,tr,va,f))
            for name,r,z in replay(train,x,f):
                for fam,(model,limit) in models.items():
                    result=gate(z,model,limit)
                    ok=result.status.eq("accepted").to_numpy()
                    pred=result.issued_probability.to_numpy()[ok]>=.5
                    stress.append(dict(family=fam,scenario=name,repeat=r,n=len(va),
                        positive=int(y[va].sum()),accepted=int(ok.sum()),
                        accepted_positive=int(y[va][ok].sum()),errors=int((pred!=y[va][ok]).sum()),
                        fn=int((~pred&(y[va][ok]==1)).sum()),
                        **{k:int(result.status.eq(k).sum()) for k in ("critical_missing","other_missing","uncertain")}))
            print("Completed fold",f,flush=True)
    rows=pd.concat(records,ignore_index=True)
    if rows.duplicated(["family","profile_id"]).any() or len(rows)!=2*len(y):
        raise ValueError("Invalid prediction coverage")
    probs=rows.pivot(index="profile_id",columns="family",values="p")
    diff=(probs.logistic-probs.gradient_boosting).abs()
    agree=(probs.logistic>=.5)==(probs.gradient_boosting>=.5)
    rows["gap"]=rows.profile_id.map(diff)
    rows["agree"]=rows.profile_id.map(agree)
    rows["issued"]=rows.entropy<=rows.limit
    policies,curve,diagnostics=[],[],[]
    for fam,q in rows.groupby("family"):
        accepted=q.issued.to_numpy()
        agree=q.agree.to_numpy()
        stable=~((q.low<.5)&(q.high>=.5)).to_numpy()
        def evaluate(keep):
            return metrics(q.actual,q.p,q.group,keep)
        for name,keep in dict(all=np.ones(len(q),bool),entropy=accepted,agreement=agree,
                              bootstrap_stable=stable,combined=accepted&agree&stable).items():
            policies.append(dict(family=fam,policy=name,**evaluate(keep)))
        for score in ("entropy","bootstrap_sd","gap"):
            for t in sorted(q[score].unique()):
                curve.append(dict(family=fam,score=score,cut=t,**evaluate(q[score]<=t)))
        diagnostics.append(dict(family=fam,mean_entropy=q.entropy.mean(),mean_margin=q.margin.mean(),
            mean_bootstrap_sd=q.bootstrap_sd.mean(),straddles=int((~stable).sum()),
            disagreement=int((~agree).sum()),mean_gap=q.gap.mean()))
    summary,reps=stress_table(pd.DataFrame(stress))
    tables=dict(fold_audit=pd.DataFrame(audits),selective_summary=pd.DataFrame(policies),
        uncertainty_summary=pd.DataFrame(diagnostics),risk_coverage=pd.DataFrame(curve),
        conformal_folds=pd.DataFrame(sets),stress_summary=summary,stress_repeats=reps,
        private_oof=rows)
    out.mkdir(parents=True,exist_ok=True)
    for name,q in tables.items():
        q.to_csv(out/(name+".csv"),index=False)
    meta.update(bootstrap_attempts=B,bootstrap_seed=13013,split_seed=13014,target=.8,alpha=.1,
        python=platform.python_version(),sklearn=sklearn.__version__,numpy=np.__version__,pandas=pd.__version__)
    (out/"metadata.json").write_text(json.dumps(meta,indent=2))
    from .verify import verify
    verify(out,synthetic)
    if plots:
        from .visualize import plot
        plot(out)
    print(tables["selective_summary"][["family","policy","accepted","risk","fn","deferred_positive"]].to_string(index=False))
    return tables

if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("--root",default="reports")
    a.add_argument("--data",default="data/processed/sleep_quality_model_dataset.csv")
    a.add_argument("--out",default="reports/day13")
    a.add_argument("--synthetic",action="store_true")
    a.add_argument("--no-plots",action="store_true")
    args=a.parse_args()
    run(args.data,args.root,args.out,synthetic=args.synthetic,plots=not args.no_plots)
