"""Leakage-resistant nested cross-fitting and exploratory clinical utility."""
from __future__ import annotations
import argparse,json,platform,time
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
from day8.validation import FEATURES
from day8.models import positive_probability
from day9.validation import FEATURE_SET,manifest_digest,data_digest
from day9.search import candidates,fit_model,choose,CandidateNonConvergence,FAMILIES
from .validation import load_inputs,plan,inner_digest
from .calibration import METHODS,Calibrator,choose_calibration,select_threshold,GRID
from .metrics import probability_metrics,classification,reliability,calibration_regression,decision_curve,bootstrap

PROCEDURES=("raw_05","sigmoid_05","isotonic_05","selected_05","selected_adaptive")
PRIOR={"logistic":"logistic_tuned","gradient_boosting":"gb_tuned"}

def tune_fit(X,y,ids,splits,family,context,trials,refits):
    """Only sliced training data goes to candidate evaluation and refit."""
    ids=np.asarray(ids)
    x=X.iloc[ids].reset_index(drop=True); yy=y[ids]
    loc={int(ix):i for i,ix in enumerate(ids)}
    folds=[(np.array([loc[int(i)] for i in tr]),np.array([loc[int(i)] for i in va])) for tr,va in splits]
    local=[]; lookup={}
    for c in candidates("grid"):
        if c.family!=family: continue
        lookup[c.candidate_id]=c
        row=dict(**context,family=family,candidate_id=c.candidate_id,baseline=c.baseline,params=c.params_json())
        p=np.full(len(ids),np.nan); fit_s=0.; attempts=0
        try:
            for tr,va in folds:
                attempts+=1
                mod,t=fit_model(c,x,yy,tr); fit_s+=t
                p[va]=positive_probability(mod,x.iloc[va])
            if not np.isfinite(p).all(): raise RuntimeError("Incomplete tuning OOF")
            row.update(status="COMPLETED",brier=float(np.mean((p-yy)**2)),roc_auc=roc_auc_score(yy,p),reason="")
        except CandidateNonConvergence as e:
            row.update(status="INFEASIBLE",brier=np.nan,roc_auc=np.nan,reason=str(e))
        row.update(fit_s=fit_s,fit_attempts=attempts)
        local.append(row); trials.append(row)
    w=choose(local,family); c=lookup[w["candidate_id"]]
    model,t=fit_model(c,x,yy,np.arange(len(ids)))
    refits.append(dict(**context,family=family,candidate_id=c.candidate_id,params=c.params_json(),
                       inner_brier=w["brier"],inner_auc=w["roc_auc"],refit_s=t,train_n=len(ids)))
    return model,c.candidate_id

def run(raw,manifest,meta,day9_dir,out,*,synthetic=False,n_boot=1000):
    out=Path(out)
    if out.exists() and any(out.iterdir()): raise FileExistsError("Use a new empty output directory")
    df,y,g,outer,m,middle,ia,previous,prior=load_inputs(raw,manifest,meta,day9_dir,synthetic)
    tree,audit,members=plan(y,g,outer,middle,df)
    X=df[FEATURES[FEATURE_SET]]
    out.mkdir(parents=True,exist_ok=True)
    audit.to_csv(out/"split_audit.csv",index=False); members.to_csv(out/"split_membership.csv",index=False)
    m.to_csv(out/"outer_assignments.csv",index=False); ia.to_csv(out/"day9_inner_assignments.csv",index=False)
    records=[]; trials=[]; refits=[]; choices=[]; cal_rows=[]; threshold_rows=[]; crossfit=[]; parity=[]; calibration_fits=[]
    start=time.perf_counter()
    with threadpool_limits(limits=1):
        for f,((ot,ov),parts,stages) in enumerate(zip(outer,middle,tree),1):
            for family in FAMILIES:
                # Each validation probability is produced by a complete model + calibrator
                # procedure that has not seen that middle validation profile or group.
                mid={name:np.full(len(y),np.nan) for name in METHODS}
                for j,((dt,dv),(cal,sub)) in enumerate(zip(parts,stages),1):
                    cp=np.full(len(y),np.nan)
                    for k,((ct,cv),tuning) in enumerate(zip(cal,sub),1):
                        model,_=tune_fit(X,y,ct,tuning,family,
                                         dict(outer_fold=f,middle_fold=j,calibration_fold=k,scope="subtune"),trials,refits)
                        cp[cv]=positive_probability(model,X.iloc[cv])
                    if not np.isfinite(cp[dt]).all(): raise RuntimeError("Missing calibration training crossfit")
                    base,_=tune_fit(X,y,dt,cal,family,
                                    dict(outer_fold=f,middle_fold=j,calibration_fold=0,scope="middle"),trials,refits)
                    pv=positive_probability(base,X.iloc[dv])
                    for name in METHODS:
                        calibrator=Calibrator(name).fit(cp[dt],y[dt])
                        mid[name][dv]=calibrator.predict(pv)
                        calibration_fits.append(dict(outer_fold=f,middle_fold=j,family=family,method=name,
                                                     n=len(dt),parameters=json.dumps(calibrator.parameters())))
                if any(not np.isfinite(p[ot]).all() for p in mid.values()): raise RuntimeError("Missing middle OOF")
                method,score_rows=choose_calibration(y[ot],{name:mid[name][ot] for name in METHODS})
                threshold,trows=select_threshold(y[ot],mid[method][ot])
                for row in score_rows: cal_rows.append(dict(outer_fold=f,family=family,**row,selected=row["method"]==method))
                for row in trows: threshold_rows.append(dict(outer_fold=f,family=family,method=method,**row,selected=row["threshold"]==threshold))
                # Final calibrator trains on raw predictions of independently tuned middle models.
                # Final base tuning uses the EXACT original Day 9 inner membership.
                base,cid=tune_fit(X,y,ot,parts,family,dict(outer_fold=f,middle_fold=0,calibration_fold=0,scope="outer"),trials,refits)
                ref=previous[(previous.outer_fold==f)&(previous.model==PRIOR[family])].iloc[0]
                if cid!=ref.candidate_id:
                    raise RuntimeError(f"Day 9 tuned candidate mismatch: fold {f} {family}, {cid} vs {ref.candidate_id}")
                raw_p=positive_probability(base,X.iloc[ov])
                old=prior[(prior.model==PRIOR[family])&(prior.outer_fold==f)].sort_values("profile_id").probability.to_numpy()
                maxerr=float(np.max(np.abs(raw_p-old)))
                parity.append(dict(outer_fold=f,family=family,candidate_id=cid,max_abs_probability_delta=maxerr,
                                   close=bool(maxerr<=1e-6)))
                if maxerr>1e-6:
                    pd.DataFrame(parity).to_csv(out/"day9_parity.csv",index=False)
                    raise RuntimeError(f"Day 9 raw OOF parity failure: {family} fold {f}: {maxerr:.6g}")
                final={}
                for name in METHODS:
                    c=Calibrator(name).fit(mid["raw"][ot],y[ot])
                    final[name]=c.predict(raw_p)
                    calibration_fits.append(dict(outer_fold=f,middle_fold=0,family=family,method=name,n=len(ot),
                                                 parameters=json.dumps(c.parameters())))
                    for i in ot:
                        crossfit.append(dict(outer_fold=f,family=family,method=name,profile_id=int(i),
                                             group=int(g[i]),actual=int(y[i]),probability=mid[name][i]))
                choices.append(dict(outer_fold=f,family=family,candidate_id=cid,selected_calibration=method,
                                    selected_threshold=threshold,inner_brier=next(r["brier"] for r in score_rows if r["method"]==method)))
                for procedure,name,t in [("raw_05","raw",.5),("sigmoid_05","sigmoid",.5),("isotonic_05","isotonic",.5),
                                         ("selected_05",method,.5),("selected_adaptive",method,threshold)]:
                    for i,p in zip(ov,final[name]):
                        records.append(dict(outer_fold=f,family=family,procedure=procedure,calibration=name,
                                            candidate_id=cid,profile_id=int(i),group=int(g[i]),actual=int(y[i]),
                                            probability=float(p),threshold=t,prediction=int(p>=t)))
                print(f"Outer {f} {family}: {cid}; calibration={method}; threshold={threshold:.2f}; Day9 max |delta|={maxerr:.3g}",flush=True)
    oof=pd.DataFrame(records); summaries=[]; folds=[]; bins=[]; curves=[]
    for (family,procedure),z in oof.groupby(["family","procedure"],sort=False):
        z=z.sort_values("profile_id")
        if not np.array_equal(z[["profile_id","group","outer_fold","actual"]].values,m[["profile_id","group","fold","actual"]].values):
            raise RuntimeError("Incomplete or altered OOF")
        yy,p,h=z.actual.to_numpy(),z.probability.to_numpy(),z.prediction.to_numpy()
        summaries.append(dict(family=family,procedure=procedure,n=len(z),groups=len(set(g)),
                              **probability_metrics(yy,p),**classification(yy,h),**calibration_regression(yy,p)))
        for k,q in z.groupby("outer_fold"):
            folds.append(dict(family=family,procedure=procedure,outer_fold=k,n=len(q),
                              **probability_metrics(q.actual,q.probability),**classification(q.actual,q.prediction)))
        # Adaptive uses same probabilities as selected_05; only threshold decisions differ.
        if procedure!="selected_adaptive":
            bins.append(reliability(yy,p).assign(family=family,procedure=procedure))
            curves.append(decision_curve(yy,p).assign(family=family,procedure=procedure))
    summary=pd.DataFrame(summaries)
    for name,obj in [("oof_predictions",oof),("summary",summary),("outer_fold_metrics",pd.DataFrame(folds)),
                     ("reliability",pd.concat(bins,ignore_index=True)),("decision_curve",pd.concat(curves,ignore_index=True)),
                     ("selected_procedures",pd.DataFrame(choices)),("calibration_trials",pd.DataFrame(cal_rows)),
                     ("threshold_trials",pd.DataFrame(threshold_rows)),("candidate_trials",pd.DataFrame(trials)),
                     ("base_refits",pd.DataFrame(refits)),("calibrator_fits",pd.DataFrame(calibration_fits)),
                     ("middle_oof",pd.DataFrame(crossfit)),("day9_parity",pd.DataFrame(parity)),
                     ("paired_bootstrap",bootstrap(oof,n_boot))]:
        obj.to_csv(out/(name+".csv"),index=False)
    metadata=dict(synthetic=synthetic,protocol="F_near_inputs",feature_set="reduced",
                  dataset_sha256=data_digest(df),outer_manifest_sha256=manifest_digest(m),day9_inner_sha256=inner_digest(ia),
                  groups=len(set(g)),profiles=len(y),positives=int(y.sum()),outer_folds=5,middle_folds=3,
                  calibration_folds=3,subtune_folds=2,seed=42,seed_retry_limit=64,
                  method_selection="minimum middle OOF Brier, raw then sigmoid then isotonic on exact tie",
                  threshold_selection="maximum balanced accuracy on middle OOF, grid .10:.05:.90, ties nearest .5 then smaller",
                  sigmoid="fixed nonnegative slope; mean log loss + .01*slope^2/2",
                  probability_clip_epsilon=1e-6,threshold_grid=GRID.tolist(),bootstrap_n=n_boot,bootstrap_seed=2026,
                  candidate_trials=len(trials),completed_trials=sum(t["status"]=="COMPLETED" for t in trials),
                  fit_attempts=sum(t["fit_attempts"] for t in trials),base_refits=len(refits),
                  fit_seconds=time.perf_counter()-start,python=platform.python_version(),sklearn=sklearn.__version__,
                  pandas=pd.__version__,numpy=np.__version__,scope="exploratory retrospective profile-level research, not clinical validation")
    (out/"metadata.json").write_text(json.dumps(metadata,indent=2))
    print(summary[["family","procedure","roc_auc","brier","ece","f1","sensitivity","specificity"]].to_string(index=False))
    return summary

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",default="data/processed/sleep_quality_model_dataset.csv")
    p.add_argument("--manifest",default="reports/day8/fold_assignments.csv")
    p.add_argument("--day8-metadata",default="reports/day8/metadata.json")
    p.add_argument("--day9-dir",default="reports/day9")
    p.add_argument("--out",default="reports/day10")
    p.add_argument("--bootstrap-n",type=int,default=1000)
    p.add_argument("--synthetic",action="store_true"); p.add_argument("--plots",action="store_true")
    a=p.parse_args()
    run(pd.read_csv(a.data),pd.read_csv(a.manifest),json.loads(Path(a.day8_metadata).read_text()),a.day9_dir,a.out,
        synthetic=a.synthetic,n_boot=a.bootstrap_n)
    if a.plots:
        from .visualize import plot_all
        plot_all(a.out)

if __name__=="__main__": main()
