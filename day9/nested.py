"""Day 9 nested group CV. Run from SLEEPWISE-AI repo root."""
from __future__ import annotations
import argparse
import json
import pickle
import platform
import time
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from threadpoolctl import threadpool_limits
from day8.benchmark import metrics
from day8.models import positive_probability, structure
from day8.validation import FEATURES, group_summary
from .validation import (PROTOCOL, FEATURE_SET, SEED, OUTER_FOLDS, INNER_FOLDS,
                         load_verified, make_inner, data_digest, manifest_digest)
from .search import candidates, choose, evaluate_candidate, fit_model, CandidateNonConvergence
from .uncertainty import paired_bootstrap

METHODS=("logistic_fixed","gb_fixed","logistic_tuned","gb_tuned","family_selected")
HISTORICAL={"logistic_fixed":(.9715,.9014,.0592),"gb_fixed":(.9749,.9041,.0610)}


def fit_outer(c,X,y,tr,va):
    model,fit_s=fit_model(c,X,y,tr)
    xv=X.iloc[va]
    p=positive_probability(model,xv)
    times=[]
    for _ in range(5):
        start=time.perf_counter()
        positive_probability(model,xv.iloc[:1])
        times.append((time.perf_counter()-start)*1000)
    return p,dict(fit_s=fit_s,single_ms=float(np.median(times)),
                  serialized_bytes=len(pickle.dumps(model,protocol=pickle.HIGHEST_PROTOCOL)),
                  **structure(model))


def run(data, manifest, metadata, out, *, search="grid", random_n=6,
        n_boot=1000, synthetic=False):
    out=Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Use a new/empty output directory")
    df,y,groups,splits,m=load_verified(data,manifest,metadata,synthetic)
    X=df[FEATURES[FEATURE_SET]]
    # Preflight all inner splits before fitting; never silently relax rules.
    inner_splits=[make_inner(df,y,groups,tr,va) for tr,va in splits]
    cand=candidates(search,random_n)
    lookup={c.candidate_id:c for c in cand}
    # Only create output after preflight succeeds.
    out.mkdir(parents=True,exist_ok=True)
    trial_rows,inner_rows,inner_assignment,inner_audit,chosen,outer_rows,records=[],[],[],[],[],[],[]
    with threadpool_limits(limits=1):
        for fold,((tr,va),inner) in enumerate(zip(splits,inner_splits),1):
            # Persist full inner validation memberships; train set is the other inner folds.
            for j,(it,iv) in enumerate(inner,1):
                inner_assignment.extend(dict(outer_fold=fold,inner_fold=j,profile_id=int(ix),
                                             group=int(groups[ix]),actual=int(y[ix])) for ix in iv)
                inner_audit.append(dict(outer_fold=fold,inner_fold=j,train_n=len(it),valid_n=len(iv),
                                        train_groups=len(set(groups[it])),valid_groups=len(set(groups[iv])),
                                        group_overlap=len(set(groups[it])&set(groups[iv])),
                                        outer_test_overlap=len(set(va)&(set(it)|set(iv))),
                                        train_positives=int(y[it].sum()),valid_positives=int(y[iv].sum())))
            # Pass ONLY outer-training data to the tuning routine.
            X_inner=X.iloc[tr].reset_index(drop=True)
            y_inner=y[tr]
            index_map={int(ix):j for j,ix in enumerate(tr)}
            inner_local=[(np.array([index_map[int(ix)] for ix in it]),
                          np.array([index_map[int(ix)] for ix in iv])) for it,iv in inner]
            inner_train_all=np.arange(len(tr))
            local=[]
            for c in cand:
                try:
                    r,rr=evaluate_candidate(c,X_inner,y_inner,inner_local,inner_train_all,fold)
                except CandidateNonConvergence as exc:
                    r=dict(outer_fold=fold,family=c.family,candidate_id=c.candidate_id,
                           params=c.params_json(),baseline=c.baseline,status="INFEASIBLE",reason=str(exc))
                    rr=[]
                local.append(r); trial_rows.append(r); inner_rows.extend(rr)
            # Completely determine all choices before looking at any outer validation score.
            best_lr=choose(local,"logistic")
            best_gb=choose(local,"gradient_boosting")
            best_joint=choose([best_lr,best_gb])
            selections={
                "logistic_fixed":lookup["lr_day8_fixed"],
                "gb_fixed":lookup["gb_day8_fixed"],
                "logistic_tuned":lookup[best_lr["candidate_id"]],
                "gb_tuned":lookup[best_gb["candidate_id"]],
                "family_selected":lookup[best_joint["candidate_id"]],
            }
            local_by_id={r["candidate_id"]:r for r in local}
            scores_cache={}
            for method,c in selections.items():
                r=local_by_id[c.candidate_id]
                if r["status"]!="COMPLETED":
                    raise RuntimeError("Fixed or chosen candidate is infeasible")
                chosen.append(dict(outer_fold=fold,model=method,family=c.family,candidate_id=c.candidate_id,
                                   params=c.params_json(),inner_brier=r["brier"],inner_auc=r["roc_auc"],
                                   inner_fit_s=r["inner_fit_s"]))
                reused=c.candidate_id in scores_cache
                if not reused:
                    scores_cache[c.candidate_id]=fit_outer(c,X,y,tr,va)
                p,cost=scores_cache[c.candidate_id]
                score=metrics(y[va],p)
                outer_rows.append(dict(outer_fold=fold,model=method,family=c.family,candidate_id=c.candidate_id,
                                       train_n=len(tr),valid_n=len(va),fit_reused=reused,**score,**cost))
                records.extend(dict(outer_fold=fold,model=method,family=c.family,candidate_id=c.candidate_id,
                                    profile_id=int(k),group=int(groups[k]),actual=int(y[k]),probability=float(v),
                                    prediction=int(v>=.5)) for k,v in zip(va,p))
            print(f"Outer fold {fold}: LR={best_lr['candidate_id']} GB={best_gb['candidate_id']} "
                  f"selected={best_joint['candidate_id']}",flush=True)
    oof=pd.DataFrame(records)
    outer=pd.DataFrame(outer_rows)
    sums=[]
    for name,d in oof.groupby("model",sort=False):
        d=d.sort_values("profile_id")
        if not np.array_equal(d.profile_id.to_numpy(),np.arange(len(df))):
            raise RuntimeError("Incomplete/duplicate outer OOF")
        if not np.array_equal(d.outer_fold.to_numpy(),m.fold.to_numpy()):
            raise RuntimeError("Outer assignment modified")
        q=outer[outer.model==name]
        sums.append(dict(model=name,n=len(d),groups=len(set(groups)),
                         **metrics(d.actual,d.probability),
                         fold_auc_mean=q.roc_auc.mean(),fold_auc_sd=q.roc_auc.std(ddof=1),
                         fold_f1_sd=q.f1.std(ddof=1),fold_brier_sd=q.brier.std(ddof=1),
                         fit_s_median=q.fit_s.median(),single_ms_median=q.single_ms.median(),
                         serialized_bytes_median=q.serialized_bytes.median()))
    summary=pd.DataFrame(sums)
    for _,r in summary.iterrows():
        print(f"{r.model:18} AUC={r.roc_auc:.4f} F1={r.f1:.4f} Brier={r.brier:.4f}")
    compare=paired_bootstrap(oof,n_boot)
    parity=[]
    if not synthetic:
        for name,prev in HISTORICAL.items():
            r=summary[summary.model==name].iloc[0]
            for metric,b in zip(("roc_auc","f1","brier"),prev):
                v=r[metric]
                parity.append(dict(model=name,metric=metric,day8=b,day9=v,delta=v-b,
                                   close_to_reported=abs(v-b)<=0.00015))
    pd.DataFrame(parity,columns=["model","metric","day8","day9","delta","close_to_reported"]).to_csv(out/"day8_parity.csv",index=False)
    if parity and not all(r["close_to_reported"] for r in parity):
        print("WARNING: Day 8 fixed-model metrics differ; investigate library or source changes before comparisons.")
    m.to_csv(out/"outer_assignments.csv",index=False)
    pd.DataFrame(inner_assignment).to_csv(out/"inner_assignments.csv",index=False)
    pd.DataFrame(inner_audit).to_csv(out/"inner_audit.csv",index=False)
    trials=pd.DataFrame(trial_rows)
    trials.to_csv(out/"inner_trial_scores.csv",index=False)
    pd.DataFrame(inner_rows).to_csv(out/"inner_fold_metrics.csv",index=False)
    pd.DataFrame(chosen).to_csv(out/"selected_candidates.csv",index=False)
    outer.to_csv(out/"outer_fold_metrics.csv",index=False)
    oof.to_csv(out/"oof_predictions.csv",index=False)
    summary.to_csv(out/"model_summary.csv",index=False)
    compare.to_csv(out/"paired_bootstrap.csv",index=False)
    # Search effort separately from fit time of the selected outer model.
    effort=(trials.groupby(["outer_fold","family"],as_index=False).agg(
        trials=("candidate_id","size"),completed=("status",lambda x:int((x=="COMPLETED").sum())),
        completed_inner_fit_s=("inner_fit_s","sum")))
    effort.to_csv(out/"search_effort.csv",index=False)
    info=dict(protocol=PROTOCOL,feature_set=FEATURE_SET,synthetic=synthetic,
              normalized_dataset_sha256=data_digest(df),verified_manifest_sha256=manifest_digest(m),
              source_rows=len(data),profiles=len(df),positives=int(y.sum()),groups=group_summary(y,groups),
              outer_folds=OUTER_FOLDS,inner_folds=INNER_FOLDS,seed=SEED,
              selection="min pooled inner Brier; max pooled inner AUC tie-break; fixed baseline then candidate ID",
              threshold=.5,search=search,random_n=random_n,bootstrap_n=n_boot,
              bootstrap_seed=2026,bootstrap_scope="conditional fixed-OOF group bootstrap; no refitting",
              candidates=[dict(family=c.family,id=c.candidate_id,params=c.params,baseline=c.baseline) for c in cand],
              python=platform.python_version(),sklearn=sklearn.__version__,pandas=pd.__version__,
              numpy=np.__version__,platform=platform.platform())
    (out/"metadata.json").write_text(json.dumps(info,indent=2),encoding="utf-8")
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",default="data/processed/sleep_quality_model_dataset.csv")
    p.add_argument("--manifest",default="reports/day8/fold_assignments.csv")
    p.add_argument("--day8-metadata",default="reports/day8/metadata.json")
    p.add_argument("--out",default="reports/day9")
    p.add_argument("--search",choices=["grid","random"],default="grid")
    p.add_argument("--random-n",type=int,default=6)
    p.add_argument("--bootstrap-n",type=int,default=1000)
    p.add_argument("--synthetic",action="store_true")
    p.add_argument("--plots",action="store_true")
    a=p.parse_args()
    meta=json.loads(Path(a.day8_metadata).read_text())
    run(pd.read_csv(a.data),pd.read_csv(a.manifest),meta,a.out,search=a.search,
        random_n=a.random_n,n_boot=a.bootstrap_n,synthetic=a.synthetic)
    if a.plots:
        from .visualize import plot_all
        plot_all(a.out)


if __name__=="__main__":
    main()
