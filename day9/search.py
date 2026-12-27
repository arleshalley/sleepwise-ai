"""Fixed, reproducible grids; selection solely on grouped inner OOF Brier then AUC."""
from __future__ import annotations
import inspect
import itertools
import json
import time
import warnings
from dataclasses import dataclass
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from day8.models import build_model, build_preprocessor, positive_probability
from day8.benchmark import metrics
from day8.validation import FEATURES
from .validation import FEATURE_SET, SEED

FAMILIES=("logistic","gradient_boosting")


@dataclass(frozen=True)
class Candidate:
    family: str
    candidate_id: str
    params: dict
    baseline: bool=False

    def params_json(self):
        return json.dumps(self.params,sort_keys=True,separators=(",",":"))


def candidates(search="grid",random_n=6):
    """Always include each exact Day 8 fixed candidate; sample extras without replacement."""
    if search not in ("grid","random"):
        raise ValueError("search must be grid or random")
    if random_n < 1:
        raise ValueError("random_n must be >=1")
    result=[]
    for family in FAMILIES:
        prefix="lr" if family=="logistic" else "gb"
        base=Candidate(family,prefix+"_day8_fixed",{},True)
        if family=="logistic":
            grid=[{"C_equivalent":c,"regularization":reg}
                  for c,reg in itertools.product([.1,1.0,10.0],["l2","l1"])]
        else:
            # 16 fixed candidates; learning-rate/stage/depth/leaf tradeoffs.
            grid=[{"n_estimators":n,"learning_rate":lr,"max_depth":d,"min_samples_leaf":leaf}
                  for n,lr,d,leaf in itertools.product([40,80],[.03,.05],[1,2],[3,5])]
            # Exact existing setting is already included as fixed candidate.
            grid=[p for p in grid if p!={"n_estimators":80,"learning_rate":.05,"max_depth":2,"min_samples_leaf":3}]
        extras=[Candidate(family,f"{prefix}_{j:02d}",p) for j,p in enumerate(grid,1)]
        if search=="random":
            rng=np.random.default_rng(SEED+(family=="gradient_boosting"))
            idx=sorted(rng.choice(len(extras),min(random_n,len(extras)),replace=False).tolist())
            extras=[extras[j] for j in idx]
        result.extend([base]+extras)
    return result


def build_candidate(c):
    features=FEATURES[FEATURE_SET]
    if c.baseline:
        return build_model(c.family,features,SEED)
    if c.family=="logistic":
        sig=inspect.signature(LogisticRegression).parameters
        opts=dict(solver="saga",max_iter=10000,tol=1e-4,random_state=SEED)
        # Modern sklearn may expose alpha rather than C; map the same intended strength.
        if "alpha" in sig:
            opts["alpha"]=1.0/c.params["C_equivalent"]
        elif "C" in sig:
            opts["C"]=c.params["C_equivalent"]
        else:
            raise RuntimeError("Unsupported LogisticRegression regularization API")
        penalty=c.params["regularization"]
        if "penalty" not in sig or sig["penalty"].default=="deprecated":
            if "l1_ratio" not in sig:
                raise RuntimeError("Unsupported LogisticRegression penalty API")
            opts["l1_ratio"]=1.0 if penalty=="l1" else 0.0
        else:
            opts["penalty"]=penalty
        model=LogisticRegression(**opts)
    elif c.family=="gradient_boosting":
        model=GradientBoostingClassifier(**c.params,random_state=SEED)
    else:
        raise ValueError("Unknown family")
    return Pipeline([("preprocess",build_preprocessor(features,scale=c.family=="logistic")),
                     ("model",model)])


class CandidateNonConvergence(RuntimeError):
    pass


def fit_model(c,X,y,train):
    model=build_candidate(c)
    start=time.perf_counter()
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always",ConvergenceWarning)
        model.fit(X.iloc[train],y[train])
    if any(issubclass(w.category,ConvergenceWarning) for w in captured):
        raise CandidateNonConvergence(c.candidate_id+" did not converge")
    return model,time.perf_counter()-start


def evaluate_candidate(c,X,y,inner,outer_train,outer_fold):
    """Does not receive outer validation labels or indices for scoring."""
    oof=np.full(len(y),np.nan)
    rows=[]
    total_fit=0.
    for inner_fold,(tr,va) in enumerate(inner,1):
        model,fit_s=fit_model(c,X,y,tr)
        total_fit+=fit_s
        p=positive_probability(model,X.iloc[va])
        oof[va]=p
        rows.append(dict(outer_fold=outer_fold,inner_fold=inner_fold,family=c.family,
                         candidate_id=c.candidate_id,params=c.params_json(),fit_s=fit_s,
                         **metrics(y[va],p)))
    if not np.isfinite(oof[outer_train]).all():
        raise RuntimeError("Incomplete candidate inner OOF")
    result=dict(outer_fold=outer_fold,family=c.family,candidate_id=c.candidate_id,
                params=c.params_json(),baseline=c.baseline,status="COMPLETED",reason="",
                inner_fit_s=total_fit,fold_auc_mean=float(np.mean([r["roc_auc"] for r in rows])),
                **metrics(y[outer_train],oof[outer_train]))
    return result,rows


def choose(rows,family=None):
    """Minimize pooled inner Brier, then maximize AUC; prefer fixed baseline on exact ties."""
    valid=[r for r in rows if r["status"]=="COMPLETED" and (family is None or r["family"]==family)]
    if not valid:
        raise RuntimeError("No valid inner trials")
    return min(valid,key=lambda r:(r["brier"],-r["roc_auc"],not r["baseline"],r["candidate_id"]))
