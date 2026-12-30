"""Binary selective prediction and group-level diagnostics."""
import math
import numpy as np
import pandas as pd
from scipy.special import xlogy
from day12.metrics import check
from day12.scenarios import S,T,SCALE
from day8.models import positive_probability
from day9.search import fit_model,CandidateNonConvergence

def entropy(p):
    p=check(p)
    return -(xlogy(p,p)+xlogy(1-p,1-p))/np.log(2)

def cutoff(p,target=.8):
    """Smallest entropy limit covering at least target of training OOF profiles."""
    if not 0<target<=1:
        raise ValueError("Invalid coverage target")
    h=np.sort(entropy(p))
    return float(h[math.ceil(len(h)*target)-1])

def critical_missing(x):
    return x[[S,T]].isna().any(axis=1).to_numpy()

def gate(x,model,limit):
    """One-family gate for raw inputs. Other missing values require completion too."""
    if not 0<=limit<=1:
        raise ValueError("Bad entropy cutoff")
    missing=critical_missing(x)
    complete=~x.isna().any(axis=1).to_numpy()
    reason=np.where(missing,"critical_missing","other_missing").astype(object)
    output=np.full(len(x),np.nan)
    ix=np.flatnonzero(complete)
    if len(ix):
        p=check(positive_probability(model,x.iloc[ix]))
        ok=entropy(p)<=limit
        reason[ix]=np.where(ok,"accepted","uncertain")
        output[ix[ok]]=p[ok]
    return pd.DataFrame(dict(status=reason,issued_probability=output))

def day12_mask(x,f,r,rate):
    """Reproduce Day 12 masks BEFORE any median/mode replacement."""
    rng=np.random.default_rng([12042,f,r])
    for _ in SCALE:
        rng.normal(size=len(x))
    return rng.random(x.shape)<rate

def metrics(y,p,g,keep):
    y=np.asarray(y)
    p=check(p)
    keep=np.asarray(keep,bool)
    if len(y)!=len(p) or len(g)!=len(y) or keep.shape!=y.shape or not set(y)<={0,1}:
        raise ValueError("Invalid selective inputs")
    _,idx=np.unique(g,return_inverse=True)
    weights=1/np.bincount(idx)[idx]
    h=p>=.5
    bad=h!=y
    ratio=lambda a,b:float(a/b) if b else np.nan
    return dict(n=len(y),accepted=int(keep.sum()),deferred=int((~keep).sum()),
        coverage=keep.mean(),risk=ratio((keep&bad).sum(),keep.sum()),
        group_coverage=np.average(keep,weights=weights),
        group_risk=ratio(weights[keep&bad].sum(),weights[keep].sum()),
        brier=np.mean((p[keep]-y[keep])**2) if keep.any() else np.nan,
        fn=int((keep&~h&(y==1)).sum()),fp=int((keep&h&(y==0)).sum()),
        positive_coverage=ratio((keep&(y==1)).sum(),y.sum()),
        negative_coverage=ratio((keep&(y==0)).sum(),(y==0).sum()),
        deferred_positive=int((~keep&(y==1)).sum()),
        deferred_baseline_errors=int((~keep&bad).sum()),
        detected_fraction_all_positive=ratio((keep&h&(y==1)).sum(),y.sum()))

def bootstrap(c,X,y,g,tr,va,f,B):
    """Resample training groups with replacement, refit full pipeline."""
    if B<2:
        raise ValueError("At least two draws")
    clusters=[tr[g[tr]==v] for v in np.unique(g[tr])]
    rng=np.random.default_rng([13013,f])
    pred=[]
    one=failed=0
    for _ in range(B):
        ix=np.concatenate([clusters[j] for j in rng.integers(len(clusters),size=len(clusters))])
        if len(np.unique(y[ix]))<2:
            one+=1
            continue
        try:
            m,_=fit_model(c,X,y,ix)
        except CandidateNonConvergence:
            failed+=1
            continue
        pred.append(check(positive_probability(m,X.iloc[va])))
    if len(pred)<2:
        raise ValueError("Insufficient valid bootstrap refits")
    a=np.stack(pred)
    return a.std(0,ddof=1),np.quantile(a,[.025,.975],axis=0),dict(
        requested=B,valid=len(a),one_class=one,nonconverged=failed)

def group_quantile(scores,alpha=.1):
    v=check(scores)
    if not 0<alpha<1:
        raise ValueError("Invalid alpha")
    k=math.ceil((len(v)+1)*(1-alpha))
    return (float(np.sort(v)[k-1]) if k<=len(v) else 1.),k

def conformal(c,X,y,g,tr,va,f):
    """Separate fixed-candidate split-conformal feasibility experiment."""
    groups=np.unique(g[tr])
    if len(groups)<3:
        raise ValueError("Insufficient proper-training groups")
    cal=np.random.default_rng([13014,f]).permutation(groups)[:min(12,len(groups)-2)]
    mask=np.isin(g[tr],cal)
    proper,ca=tr[~mask],tr[mask]
    if set(g[tr])&set(g[va]) or set(g[proper])&set(g[ca]):
        raise ValueError("Group overlap")
    info=dict(outer_fold=f,family=c.family,fixed_candidate=c.candidate_id,
              proper_groups=len(groups)-len(cal),cal_groups=len(cal),test_groups=len(set(g[va])))
    if len(set(y[proper]))!=2:
        return dict(**info,status="one_class")
    try:
        m,_=fit_model(c,X,y,proper)
    except CandidateNonConvergence:
        return dict(**info,status="nonconvergence")
    pc=check(positive_probability(m,X.iloc[ca]))
    losses=np.abs(y[ca]-pc)
    q,k=group_quantile([losses[g[ca]==v].max() for v in cal])
    p=check(positive_probability(m,X.iloc[va]))
    size=(p<=q).astype(int)+(1-p<=q).astype(int)
    covered=np.abs(y[va]-p)<=q
    return dict(**info,status="ok" if k<=len(cal) else "full_set_fallback",
                rank=k,q=q,n=len(p),covered=int(covered.sum()),
                groups_covered=sum(bool(covered[g[va]==v].all()) for v in np.unique(g[va])),
                empty=int((size==0).sum()),singleton=int((size==1).sum()),both=int((size==2).sum()))
