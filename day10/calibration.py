"""Monotone calibrated probabilities and prespecified threshold selection."""
from __future__ import annotations
import numpy as np
from scipy.special import expit, logit
from scipy.optimize import minimize
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score
METHODS=("raw","sigmoid","isotonic")
GRID=np.round(np.arange(.10,.901,.05),2)
EPS=1e-6
L2=.01

def check_prob(p):
    p=np.asarray(p,dtype=float)
    if p.ndim!=1 or not len(p) or not np.isfinite(p).all() or np.any((p<0)|(p>1)):
        raise ValueError("Invalid probabilities")
    return p

def validate(y,p):
    p=check_prob(p); y=np.asarray(y)
    if y.shape!=p.shape or set(y)!={0,1}: raise ValueError("Require matched binary labels with both classes")
    return y,p

def logits(p):
    return logit(np.clip(check_prob(p),EPS,1-EPS))

def logistic_fit(y,p,penalty=L2,monotone=True):
    """Fit logit(p) -> logistic intercept/slope; fixed mean-loss ridge on slope."""
    y,p=validate(y,p); z=logits(p)
    def obj(w):
        a,b=w; q=a+b*z
        loss=np.mean(np.logaddexp(0,q)-y*q)+penalty*b*b/2
        e=expit(q)-y
        return loss,np.array([e.mean(),np.mean(e*z)+penalty*b])
    result=minimize(obj,[0.,1.],jac=True,method="L-BFGS-B",
                    bounds=[(None,None),(0,None) if monotone else (None,None)],
                    options={"maxiter":2000,"ftol":1e-11,"gtol":1e-8})
    if not result.success or not np.isfinite(result.x).all(): raise RuntimeError("Sigmoid fit failed: "+str(result.message))
    return float(result.x[0]),float(result.x[1])

class Calibrator:
    def __init__(self,method):
        if method not in METHODS: raise ValueError("Unknown calibration method")
        self.method=method
    def fit(self,p,y):
        y,p=validate(y,p)
        if self.method=="sigmoid": self.a,self.b=logistic_fit(y,p)
        elif self.method=="isotonic":
            self.iso=IsotonicRegression(increasing=True,out_of_bounds="clip",y_min=0,y_max=1).fit(p,y)
        self.fitted=True
        return self
    def predict(self,p):
        if not getattr(self,"fitted",False): raise RuntimeError("Calibrator not fitted")
        p=check_prob(p)
        if self.method=="raw": return p.copy()
        if self.method=="sigmoid": return expit(self.a+self.b*logits(p))
        return check_prob(self.iso.predict(p))
    def parameters(self):
        if self.method=="sigmoid": return {"intercept":self.a,"slope":self.b,"penalty":L2}
        if self.method=="isotonic": return {"knots":int(len(self.iso.X_thresholds_))}
        return {}

def choose_calibration(y,probabilities):
    scores=[]
    for method in METHODS:
        yy,p=validate(y,probabilities[method])
        scores.append(dict(method=method,brier=float(np.mean((p-yy)**2)),roc_auc=roc_auc_score(yy,p)))
    return min(scores,key=lambda q:(q["brier"],METHODS.index(q["method"])))["method"],scores

def threshold_scores(y,p,t):
    y,p=validate(y,p); h=p>=t
    tp=int(np.sum(h&(y==1))); tn=int(np.sum(~h&(y==0)))
    fp=int(np.sum(h&(y==0))); fn=int(np.sum(~h&(y==1)))
    sens=tp/(tp+fn); spec=tn/(tn+fp)
    return dict(threshold=float(t),tp=tp,tn=tn,fp=fp,fn=fn,sensitivity=sens,specificity=spec,
                balanced_accuracy=(sens+spec)/2,f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.)

def select_threshold(y,p):
    rows=[threshold_scores(y,p,t) for t in GRID]
    # Fixed research objective, not a clinically optimized action threshold.
    best=min(rows,key=lambda r:(-round(r["balanced_accuracy"],12),round(abs(r["threshold"]-.5),12),r["threshold"]))
    return best["threshold"],rows
