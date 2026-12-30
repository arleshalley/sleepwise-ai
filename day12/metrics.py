import numpy as np
from sklearn.metrics import roc_auc_score

def check(p):
    p=np.asarray(p,float)
    if p.ndim!=1 or not len(p) or not np.isfinite(p).all() or ((p<0)|(p>1)).any():
        raise ValueError("Invalid probability vector")
    return p

def scores(y,p,base,g,w=None):
    p,base=check(p),check(base)
    y=np.asarray(y)
    if set(y)!={0,1} or len(y)!=len(p) or len(g)!=len(y) or len(base)!=len(y):
        raise ValueError("Expected aligned two-class sample")
    w=np.ones(len(y)) if w is None else np.asarray(w,float)
    if w.shape!=y.shape or not np.isfinite(w).all() or (w<=0).any():
        raise ValueError("Invalid weights")
    _,idx=np.unique(g,return_inverse=True)
    gw=w/np.bincount(idx,weights=w)[idx]
    avg=lambda v:float(np.average(v,weights=w))
    group=lambda v:float(np.average(v,weights=gw))
    h=p>=.5
    b=base>=.5
    loss=(p-y)**2
    diff=loss-(base-y)**2
    return dict(brier=avg(loss),delta_brier=avg(diff),group_brier=group(loss),
                group_delta_brier=group(diff),roc_auc=roc_auc_score(y,p,sample_weight=w),
                sensitivity=avg(h&(y==1))/avg(y),specificity=avg(~h&(y==0))/avg(1-y),
                mean_abs_change=avg(abs(p-base)),flip=avg(h!=b),group_flip=group(h!=b),
                new_error=avg((b==y)&(h!=y)),corrected=avg((b!=y)&(h==y)),
                prevalence=avg(y),effective_n=w.sum()**2/(w@w))

def intervals(groups,arrays,n=1000):
    """Resample complete groups jointly. Inputs are per-profile loss differences."""
    _,i=np.unique(groups,return_inverse=True)
    size=np.bincount(i)
    k=len(size)
    if k<2 or n<2:
        raise ValueError("Insufficient resampling support")
    draws=np.random.default_rng(12043).integers(k,size=(n,k))
    for name,v in arrays.items():
        total=np.bincount(i,weights=v)
        for scale,values,point in [
            ("profile",total[draws].sum(1)/size[draws].sum(1),np.mean(v)),
            ("equal_group",(total/size)[draws].mean(1),(total/size).mean())]:
            lo,hi=np.quantile(values,[.025,.975])
            yield dict(comparison=name,weighting=scale,estimate=point,lower95=lo,upper95=hi,draws=n)
