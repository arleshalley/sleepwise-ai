"""Day 11 fixed-model explanation, no new model/threshold selection."""
from __future__ import annotations
import argparse,json,platform,time
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from threadpoolctl import threadpool_limits
from day8.validation import FEATURES,exposure_mask
from day8.models import positive_probability
from day9.search import candidates,fit_model
from day9.validation import data_digest,manifest_digest,FEATURE_SET
from day10.validation import inner_digest
from .validation import verified_inputs,FAMILIES
from .attribution import background_indices,exact_shap,linear_coefficients,coefficient_summary,summarize_shap
from .permutation import fold_importance,pool_importance
from .errors import error_tables,bootstrap,classify

def run(raw,manifest,meta,day9_dir,day10_dir,out,*,synthetic=False,n_boot=1000,permutation_repeats=30,background_groups=12):
    out=Path(out)
    if out.exists() and any(out.iterdir()):raise FileExistsError("Use a new/empty output directory")
    if n_boot<1 or permutation_repeats<1 or background_groups<1:raise ValueError("Positive experiment counts required")
    df,y,g,outer,m,middle,ia,ref=verified_inputs(raw,manifest,meta,day9_dir,day10_dir,synthetic)
    X=df[FEATURES[FEATURE_SET]]
    lookup={c.candidate_id:c for c in candidates("grid")}
    # No tuning search here: only the original Day 9 selected candidate is fit.
    parity=[];oof=[];shap=[];local=[];background=[];perm=[];coefs=[];sparse=[];audit=[];fold_metrics=[]
    start=time.perf_counter()
    with threadpool_limits(limits=1):
        for f,(tr,va) in enumerate(outer,1):
            overlap=len(set(g[tr])&set(g[va]));exposure=int(exposure_mask(df,FEATURES[FEATURE_SET],tr,va).sum())
            if overlap or exposure:raise RuntimeError("Historical split exposure")
            bg=background_indices(g,tr,background_groups,42+f)
            if set(bg)&set(va) or set(g[bg])&set(g[va]):raise RuntimeError("Background leakage")
            audit.append(dict(outer_fold=f,train_n=len(tr),valid_n=len(va),train_groups=len(set(g[tr])),
                              valid_groups=len(set(g[va])),group_overlap=overlap,exact_exposure=exposure,
                              background_n=len(bg),background_groups=len(set(g[bg])),background_valid_group_overlap=0))
            background.extend(dict(outer_fold=f,profile_id=int(i),group=int(g[i])) for i in bg)
            for family in FAMILIES:
                cid=ref[family]["ids"][f-1];c=lookup[cid]
                model,fit_s=fit_model(c,X,y,tr)
                p=positive_probability(model,X.iloc[va])
                e9=float(np.max(np.abs(p-ref[family]["day9"].iloc[va].probability.to_numpy())))
                e10=float(np.max(np.abs(p-ref[family]["day10"].iloc[va].probability.to_numpy())))
                if max(e9,e10)>1e-6:raise RuntimeError(f"Reference probability parity failed {family} fold {f}: {e9:.6g}, {e10:.6g}")
                if not np.array_equal((p>=.5).astype(int),ref[family]["day10"].iloc[va].prediction.to_numpy()):
                    raise RuntimeError("Fixed-threshold prediction parity failed")
                parity.append(dict(family=family,outer_fold=f,candidate_id=cid,day9_max_abs_delta=e9,day10_max_abs_delta=e10,close=True,fit_s=fit_s))
                fold_metrics.append(dict(family=family,outer_fold=f,groups=len(set(g[va])),**classify(y[va],p)))
                if family=="logistic":
                    rows,sp=linear_coefficients(model,f);coefs.extend(rows);sparse.extend(sp)
                perm.extend(fold_importance(model,X.iloc[va],y[va],g[va],p,f,family,permutation_repeats))
                for idx,prob in zip(va,p):
                    idx=int(idx);outcome=int(y[idx]);h=int(prob>=.5)
                    oof.append(dict(family=family,outer_fold=f,candidate_id=cid,profile_id=idx,group=int(g[idx]),
                                    actual=outcome,probability=float(prob),prediction=h))
                    base,phi,z,prob2=exact_shap(model,X.iloc[idx],X.iloc[bg])
                    reconstruction=abs(base+phi.sum()-z)
                    if not np.isclose(prob,prob2,atol=1e-9,rtol=1e-9):raise RuntimeError("Local score mismatch")
                    local.append(dict(family=family,outer_fold=f,profile_id=idx,group=int(g[idx]),actual=outcome,
                                      probability=prob2,prediction=h,base_log_odds=base,predicted_log_odds=z,
                                      sum_shap_log_odds=float(phi.sum()),additivity_abs_error=reconstruction))
                    shap.extend(dict(family=family,outer_fold=f,profile_id=idx,group=int(g[idx]),feature=cname,
                                     feature_value=str(X.iloc[idx][cname]),shap_log_odds=float(val)) for cname,val in zip(X.columns,phi))
                print(f"Fold {f} {family}: {cid}; parity Day9/10={e9:.3g}/{e10:.3g}; explained {len(va)} profiles",flush=True)
    oof=pd.DataFrame(oof);sframe=pd.DataFrame(shap);loc=pd.DataFrame(local)
    for fam,z in oof.groupby("family"):
        z=z.sort_values("profile_id")
        if not np.array_equal(z[["profile_id","group","outer_fold","actual"]].values,m[["profile_id","group","fold","actual"]].values):
            raise RuntimeError("OOF membership mismatch")
    sf,ss=summarize_shap(sframe);pr,ps=pool_importance(perm);err=error_tables(oof,df)
    out.mkdir(parents=True,exist_ok=True)
    tabs=dict(parity=pd.DataFrame(parity),split_audit=pd.DataFrame(audit),outer_assignments=m,day9_inner_assignments=ia,
              background_membership=pd.DataFrame(background),fold_metrics=pd.DataFrame(fold_metrics),oof_predictions=oof,
              coefficients=pd.DataFrame(coefs),coefficient_stability=coefficient_summary(coefs),sparsity=pd.DataFrame(sparse),
              shap_values=sframe,shap_fold_importance=sf,shap_importance=ss,local_additivity=loc,
              permutation_fold=pd.DataFrame(perm),permutation_repeats=pr,permutation_importance=ps,
              paired_bootstrap=bootstrap(oof,n_boot),**err)
    # Error-sliced SHAP summaries for descriptive inspection only.
    a=sframe.merge(err["oof_errors"][["family","profile_id","outcome"]],on=["family","profile_id"],validate="many_to_one")
    a["abs_shap"]=a.shap_log_odds.abs()
    tabs["error_attribution"]=a.groupby(["family","outcome","feature"],as_index=False).agg(n=("profile_id","size"),
                                  mean_shap=("shap_log_odds","mean"),mean_abs_shap=("abs_shap","mean"))
    for name,table in tabs.items():table.to_csv(out/(name+".csv"),index=False)
    info=dict(synthetic=bool(synthetic),protocol="F_near_inputs",feature_set=FEATURE_SET,profiles=len(y),positives=int(y.sum()),groups=len(set(g)),
              dataset_sha256=data_digest(df),outer_manifest_sha256=manifest_digest(m),day9_inner_sha256=inner_digest(ia),
              model_selection="reuse historical per-fold candidates; no search",threshold=.5,
              explanation="exact 2^9 source-feature coalitions; positive log odds; empirical train-group background",
              background_groups=background_groups,background_seed="42+outer_fold",permutation_repeats=permutation_repeats,
              permutation="matched-size block cycle within held-out fold; seed 2026+1000*fold+repeat_index; unmatched fixed",
              bootstrap_n=n_boot,bootstrap_seed=2026,coefficient_zero_tolerance=1e-8,subgroup_support=">=5 groups, >=5 positive and negative profiles, >=3 groups with each class",
              elapsed_seconds=time.perf_counter()-start,python=platform.python_version(),sklearn=sklearn.__version__,
              pandas=pd.__version__,numpy=np.__version__,scope="retrospective descriptive explanation; not causal or clinical validation")
    (out/"metadata.json").write_text(json.dumps(info,indent=2))
    print(tabs["summary"][["family","roc_auc","brier","f1","groups_with_error","group_equal_brier"]].to_string(index=False))
    return tabs

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",default="data/processed/sleep_quality_model_dataset.csv")
    p.add_argument("--manifest",default="reports/day8/fold_assignments.csv")
    p.add_argument("--day8-metadata",default="reports/day8/metadata.json")
    p.add_argument("--day9-dir",default="reports/day9");p.add_argument("--day10-dir",default="reports/day10")
    p.add_argument("--out",default="reports/day11")
    p.add_argument("--bootstrap-n",type=int,default=1000);p.add_argument("--permutation-repeats",type=int,default=30)
    p.add_argument("--background-groups",type=int,default=12);p.add_argument("--synthetic",action="store_true");p.add_argument("--plots",action="store_true")
    a=p.parse_args()
    run(pd.read_csv(a.data),pd.read_csv(a.manifest),json.loads(Path(a.day8_metadata).read_text()),a.day9_dir,a.day10_dir,a.out,
        synthetic=a.synthetic,n_boot=a.bootstrap_n,permutation_repeats=a.permutation_repeats,background_groups=a.background_groups)
    if a.plots:
        from .visualize import plot_all
        plot_all(a.out)
if __name__=="__main__":main()
