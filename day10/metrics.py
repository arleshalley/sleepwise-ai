"""Probability, calibration, and hypothetical decision utility diagnostics."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score,average_precision_score,log_loss,f1_score
from .calibration import validate,check_prob,logits,GRID

def reliability(y,p,n_bins=5):
    y,p=validate(y,p)
    if n_bins<2: raise ValueError("Need at least two bins")
    idx=np.minimum((p*n_bins).astype(int),n_bins-1)
    rows=[]
    for b in range(n_bins):
        mask=idx==b
        rows.append(dict(bin=b,lower=b/n_bins,upper=(b+1)/n_bins,n=int(mask.sum()),
                         positives=int(y[mask].sum()),mean_p=float(p[mask].mean()) if mask.any() else np.nan,
                         observed=float(y[mask].mean()) if mask.any() else np.nan))
    return pd.DataFrame(rows)

def probability_metrics(y,p):
    y,p=validate(y,p); b=reliability(y,p); b=b[b.n>0]
    w=b.n.to_numpy()/len(y); q=b.mean_p.to_numpy(); o=b.observed.to_numpy()
    prevalence=float(y.mean())
    rel=float(np.sum(w*(q-o)**2)); res=float(np.sum(w*(o-prevalence)**2)); unc=prevalence*(1-prevalence)
    binned=rel-res+unc
    bs=float(np.mean((p-y)**2))
    # Descriptive fixed-bin decomposition of bin-mean predictions, not exact raw BS decomposition.
    return dict(roc_auc=roc_auc_score(y,p),average_precision=average_precision_score(y,p),brier=bs,
                log_loss=log_loss(y,p,labels=[0,1]),ece=float(np.sum(w*np.abs(q-o))),
                mean_p=float(p.mean()),prevalence=prevalence,calibration_gap=float(p.mean()-prevalence),
                reliability=rel,resolution=res,uncertainty=unc,binned_brier=binned,
                binning_residual=bs-binned)

def classification(y,h):
    y=np.asarray(y); h=np.asarray(h)
    if y.shape!=h.shape or set(y)!={0,1} or not set(h)<={0,1}: raise ValueError("Invalid decisions")
    tp=int(np.sum((y==1)&(h==1))); tn=int(np.sum((y==0)&(h==0)))
    fp=int(np.sum((y==0)&(h==1))); fn=int(np.sum((y==1)&(h==0)))
    sens=tp/(tp+fn); spec=tn/(tn+fp)
    return dict(tp=tp,tn=tn,fp=fp,fn=fn,sensitivity=sens,specificity=spec,
                accuracy=(tp+tn)/len(y),balanced_accuracy=(sens+spec)/2,
                precision=tp/(tp+fp) if tp+fp else 0.,f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.)

def calibration_regression(y,p):
    """Unpenalized descriptive intercept and slope; separation -> NaN, no fabricated values."""
    from scipy.optimize import brentq, minimize
    from scipy.special import expit
    y,p=validate(y,p); z=logits(p)
    prev=y.mean()
    citl=brentq(lambda a: np.mean(expit(a+z))-prev,-100,100)
    if np.ptp(z)<1e-10:
        return dict(calibration_intercept=float(citl),calibration_slope=np.nan,joint_intercept=np.nan,slope_status="constant score")
    # One-dimensional complete/quasi separation (including touching endpoints).
    if z[y==0].max()<=z[y==1].min() or z[y==1].max()<=z[y==0].min():
        return dict(calibration_intercept=float(citl),calibration_slope=np.nan,joint_intercept=np.nan,slope_status="separation")
    def obj(w):
        a,b=w; t=a+b*z; e=expit(t)-y
        return np.mean(np.logaddexp(0,t)-y*t),np.array([e.mean(),np.mean(e*z)])
    r=minimize(obj,[0.,1.],method="BFGS",jac=True,options={"gtol":1e-8,"maxiter":1000})
    ok=r.success and np.isfinite(r.x).all()
    return dict(calibration_intercept=float(citl),calibration_slope=float(r.x[1]) if ok else np.nan,
                joint_intercept=float(r.x[0]) if ok else np.nan,slope_status="ok" if ok else "fit failure")

def decision_curve(y,p,thresholds=GRID):
    y,p=validate(y,p); prevalence=y.mean(); rows=[]
    for t in thresholds:
        if not 0<t<1: raise ValueError("Net-benefit thresholds must be in (0,1)")
        h=p>=t; tp=np.sum(h&(y==1)); fp=np.sum(h&(y==0)); w=t/(1-t)
        rows.append(dict(risk_threshold=float(t),net_benefit=float((tp-w*fp)/len(y)),
                         treat_all=float(prevalence-(1-prevalence)*w),treat_none=0.))
    return pd.DataFrame(rows)

def bootstrap(oof,n_boot=1000,seed=2026):
    """Pair fixed OOF scores AND decisions; no refitting or threshold reselection."""
    if n_boot<1: raise ValueError("bootstrap-n must be positive")
    pairs=[("selected_05","raw_05"),("selected_adaptive","selected_05")]
    rows=[]; rng=np.random.default_rng(seed)
    for family,f in oof.groupby("family",sort=True):
        base=f[f.procedure=="raw_05"].sort_values("profile_id")
        if base.profile_id.duplicated().any(): raise ValueError("Duplicate OOF rows")
        keys=["profile_id","group","outer_fold","actual"]
        arr={}
        for method,z in f.groupby("procedure"):
            z=z.sort_values("profile_id")
            if not np.array_equal(base[keys].values,z[keys].values): raise ValueError("Unpaired OOF")
            arr[method]=(check_prob(z.probability),z.prediction.to_numpy())
        y=base.actual.to_numpy(); g=base.group.to_numpy()
        clusters=[np.flatnonzero(g==k) for k in np.unique(g)]
        def score(i,method):
            p,h=arr[method]; yy=y[i]; h=h[i]
            # All replicate classes checked ahead of this function.
            return np.array([np.mean((p[i]-yy)**2),f1_score(yy,h,zero_division=0),
                             classification(yy,h)["balanced_accuracy"]])
        idx=np.arange(len(y))
        reps=[]; names=set(sum(([a,b] for a,b in pairs),[]))
        for _ in range(n_boot):
            i=np.concatenate([clusters[k] for k in rng.integers(len(clusters),size=len(clusters))])
            if len(set(y[i]))==2: reps.append({m:score(i,m) for m in names})
        if not reps: raise ValueError("No valid bootstrap replicates")
        for a,b in pairs:
            point=score(idx,a)-score(idx,b); draws=np.array([s[a]-s[b] for s in reps])
            lo,hi=np.quantile(draws,[.025,.975],axis=0)
            for j,metric in enumerate(("brier","f1","balanced_accuracy")):
                rows.append(dict(family=family,procedure=a,reference=b,metric=metric,delta=point[j],
                                 lower_95=lo[j],upper_95=hi[j],accepted=len(reps),requested=n_boot,
                                 scope="conditional fixed-OOF probabilities and decisions; no refits"))
    return pd.DataFrame(rows)
