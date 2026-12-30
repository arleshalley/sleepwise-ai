"""Descriptive profile/group error analysis and conditional paired uncertainty."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score,average_precision_score,log_loss

def classify(y,p):
    y=np.asarray(y);p=np.asarray(p,dtype=float)
    if y.shape!=p.shape or y.ndim!=1 or not len(y) or not set(y)<={0,1} or not np.isfinite(p).all() or np.any((p<0)|(p>1)):
        raise ValueError("Invalid prediction data")
    h=p>=.5;tp=int(((y==1)&h).sum());tn=int(((y==0)&~h).sum());fp=int(((y==0)&h).sum());fn=int(((y==1)&~h).sum())
    se=tp/(tp+fn) if tp+fn else np.nan;sp=tn/(tn+fp) if tn+fp else np.nan
    both=set(y)=={0,1}
    return dict(n=len(y),positives=int(y.sum()),tp=tp,tn=tn,fp=fp,fn=fn,accuracy=(tp+tn)/len(y),
                sensitivity=se,specificity=sp,balanced_accuracy=(se+sp)/2,
                f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,
                brier=float(np.mean((p-y)**2)),log_loss=log_loss(y,p,labels=[0,1]),
                roc_auc=roc_auc_score(y,p) if both else np.nan,
                average_precision=average_precision_score(y,p) if both else np.nan)

def paired_rows(oof):
    keys=["profile_id","outer_fold","group","actual"]
    a=oof[oof.family=="logistic"].sort_values("profile_id").reset_index(drop=True)
    b=oof[oof.family=="gradient_boosting"].sort_values("profile_id").reset_index(drop=True)
    if not len(a) or a.profile_id.duplicated().any() or not np.array_equal(a[keys].values,b[keys].values):
        raise ValueError("Unpaired OOF rows")
    return a,b

def error_tables(oof,df):
    a,b=paired_rows(oof)
    z=oof.copy();z["squared_error"]=(z.probability-z.actual)**2
    z["error"]=z.prediction!=z.actual
    z["outcome"]=np.select([(z.actual==1)&(z.prediction==1),(z.actual==0)&(z.prediction==0),z.actual==0],["TP","TN","FP"],default="FN")
    z["absolute_margin"]=(z.probability-.5).abs()
    summaries=[]; group_rows=[]; subgroup=[]; local=[]; error_outcomes=[]
    for fam,q in z.groupby("family",sort=True):
        q=q.sort_values("profile_id")
        group_loss=q.groupby("group").squared_error.mean()
        groups_error=int(q.groupby("group").error.any().sum())
        summaries.append(dict(family=fam,groups=q.group.nunique(),groups_with_error=groups_error,
                              group_equal_brier=float(group_loss.mean()),**classify(q.actual,q.probability)))
        for (fold,g),r in q.groupby(["outer_fold","group"]):
            group_rows.append(dict(family=fam,outer_fold=fold,group=g,**classify(r.actual,r.probability)))
        for outcome,r in q.groupby("outcome"):
            error_outcomes.append(dict(family=fam,outcome=outcome,n=len(r),groups=r.group.nunique(),
                                       mean_probability=r.probability.mean(),mean_squared_error=r.squared_error.mean()))
        # Selection of examples is post-hoc descriptive only, never used to fit or tune.
        wrong=q[q.error].sort_values(["squared_error","profile_id"],ascending=[False,True])
        correct=q[~q.error].sort_values(["absolute_margin","profile_id"])
        picks=[("highest_loss_error",wrong),("nearest_threshold_correct",correct)]
        for reason,t in picks:
            if len(t):local.append(dict(family=fam,reason=reason,profile_id=int(t.iloc[0].profile_id)))
        x=df.iloc[q.profile_id.to_numpy()].reset_index(drop=True)
        dimensions={"Gender":x["Gender"].astype(str),"BMI Category":x["BMI Category"].astype(str),
                    "Age (illustrative split)":pd.Series(np.where(x["Age"]<40,"<40",">=40")),
                    "Occupation":x["Occupation"].astype(str)}
        for dim,levels in dimensions.items():
            for level in sorted(levels.unique()):
                mask=levels.to_numpy()==level; r=q.iloc[np.flatnonzero(mask)]
                ns=len(r);ng=r.group.nunique();pos=int(r.actual.sum());neg=ns-pos
                pg=r[r.actual==1].group.nunique();ng0=r[r.actual==0].group.nunique()
                sufficient=ng>=5 and pos>=5 and neg>=5 and pg>=3 and ng0>=3
                row=dict(family=fam,subgroup=dim,level=level,n=ns,groups=ng,positives=pos,negatives=neg,
                         positive_groups=pg,negative_groups=ng0,status="descriptive" if sufficient else "insufficient support")
                if sufficient:row.update({k:v for k,v in classify(r.actual,r.probability).items() if k not in ("n","positives")})
                subgroup.append(row)
    # Paired error overlap, by whole OOF population.
    ae=a.prediction!=a.actual;be=b.prediction!=b.actual
    paired=pd.DataFrame([dict(category=k,profiles=int(mask.sum()),groups=a.loc[mask,"group"].nunique()) for k,mask in
                        [("both_correct",~ae&~be),("LR_only_error",ae&~be),("GB_only_error",~ae&be),("both_error",ae&be)]])
    return dict(oof_errors=z,summary=pd.DataFrame(summaries),group_errors=pd.DataFrame(group_rows),
                subgroup_metrics=pd.DataFrame(subgroup),local_examples=pd.DataFrame(local),
                error_outcomes=pd.DataFrame(error_outcomes),paired_errors=paired)

def bootstrap(oof,n_boot=1000,seed=2026):
    """Conditional, paired group resampling of fixed held-out predictions."""
    if n_boot<1:raise ValueError("Positive bootstrap count required")
    a,b=paired_rows(oof);y=a.actual.to_numpy();g=a.group.to_numpy();pa=a.probability.to_numpy();pb=b.probability.to_numpy()
    clusters=[np.flatnonzero(g==k) for k in np.unique(g)];rng=np.random.default_rng(seed)
    def stats(idx,p):
        yy=y[idx];pp=p[idx];h=pp>=.5
        tp=((yy==1)&h).sum();tn=((yy==0)&~h).sum();fp=((yy==0)&h).sum();fn=((yy==1)&~h).sum()
        return np.array([np.mean((pp-yy)**2),roc_auc_score(yy,pp),2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0,(tp/(tp+fn)+tn/(tn+fp))/2])
    full=np.arange(len(y));base_a=stats(full,pa);base_b=stats(full,pb);draw_a=[];draw_b=[]
    for _ in range(n_boot):
        ix=np.concatenate([clusters[j] for j in rng.integers(len(clusters),size=len(clusters))])
        if len(set(y[ix]))==2:draw_a.append(stats(ix,pa));draw_b.append(stats(ix,pb))
    if not draw_a:raise ValueError("No two-class bootstrap draw")
    a1=np.asarray(draw_a);b1=np.asarray(draw_b);rows=[]
    for name,point,draw in [("logistic",base_a,a1),("gradient_boosting",base_b,b1),("GB_minus_LR",base_b-base_a,b1-a1)]:
        lo,hi=np.quantile(draw,[.025,.975],axis=0)
        for j,k in enumerate(("brier","roc_auc","f1","balanced_accuracy")):
            rows.append(dict(comparison=name,metric=k,estimate=point[j],lower_95=lo[j],upper_95=hi[j],
                             accepted=len(draw),requested=n_boot,scope="conditional fixed OOF group bootstrap; no refits"))
    return pd.DataFrame(rows)
