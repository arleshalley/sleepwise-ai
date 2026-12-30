"""Fixed perturbations, all in original units. No outcome argument."""
from itertools import product
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from day8.validation import REDUCED,CATEGORICAL

S,T="Sleep Duration","Stress Level"
SCALE={S:.25,T:1.,"Physical Activity Level":5.,"Systolic_BP":5.,"Heart Rate":3.}
NUM=[c for c in REDUCED if c not in CATEGORICAL]
GRID=list(product((-.5,0.,.5),(-1.,0.,1.)))

def numeric_copy(x):
    return x.astype({c:float for c in NUM}).reset_index(drop=True)

def shifted(x,offsets):
    z=numeric_copy(x)
    for c,d in offsets.items():
        if c not in NUM:
            raise ValueError("Unexpected offset feature")
        z[c]=z[c]+d
        if c==T:
            z[c]=z[c].clip(1,10)
        elif c==S:
            z[c]=z[c].clip(0,24)
        else:
            z[c]=z[c].clip(lower=0)
    return z

def impute(train,x,mask):
    z=numeric_copy(x)
    if mask.shape!=z.shape or mask.dtype!=bool:
        raise ValueError("Invalid mask")
    for j,c in enumerate(z):
        fill=train[c].mode().iloc[0] if c in CATEGORICAL else float(train[c].median())
        z.loc[mask[:,j],c]=fill
    return z

def cases(train,x,fold,repeats):
    x=numeric_copy(x)
    yield "clean",0,x,0.
    for c,step in SCALE.items():
        for sign in (-1,1):
            yield f"bias_{c}_{sign*step:+g}",0,shifted(x,{c:sign*step}),0.
    for c in (S,T):
        mask=np.zeros(x.shape,bool)
        mask[:,x.columns.get_loc(c)]=True
        yield "missing_"+c,0,impute(train,x,mask),mask.mean(axis=1)
    z=x.copy()
    z["Occupation"]="__DAY12_UNSEEN__"
    if z["Occupation"].iloc[0] in set(train["Occupation"]):
        raise ValueError("Unknown category sentinel collision")
    yield "unseen_occupation",0,z,0.
    for r in range(repeats):
        rng=np.random.default_rng([12042,fold,r])
        noise={c:rng.normal(size=len(x))*step for c,step in SCALE.items()}
        u=rng.random(x.shape)
        for level in (1,2):
            yield f"noise_{level}x",r,shifted(x,{c:v*level for c,v in noise.items()}),0.
        for rate in (.1,.3):
            mask=u<rate
            yield f"mcar_{rate:.0%}",r,impute(train,x,mask),mask.mean(axis=1)

class Novelty:
    """Nearest training profile using mean mixed-feature distance."""
    def __init__(self,train,groups):
        self.x=train.reset_index(drop=True).copy()
        self.sd=self.x[NUM].std(ddof=0).replace(0,1)
        g=np.asarray(groups)
        if len(g)!=len(train) or len(np.unique(g))<2:
            raise ValueError("Need at least two training groups")
        d=self.distance(self.x)
        d[g[:,None]==g[None,:]]=np.inf
        self.cut=float(np.quantile(d.min(axis=1),.95))
    def distance(self,z):
        d=cdist(z[NUM]/self.sd,self.x[NUM]/self.sd,metric="cityblock")
        for c in CATEGORICAL:
            d+=(z[c].to_numpy()[:,None]!=self.x[c].to_numpy()[None,:])
        return d/len(REDUCED)
    def score(self,z):
        dist=self.distance(z).min(axis=1)
        unseen=np.logical_or.reduce([~z[c].isin(self.x[c]).to_numpy() for c in CATEGORICAL])
        return dist,unseen,(dist>self.cut)|unseen
