from pathlib import Path
import json
import numpy as np
import pandas as pd
from .core import metrics,entropy

def verify(out,synthetic=False):
    d=Path(out)
    def read(name):
        # Preserve exact float boundaries for decisions and entropy ties.
        converters = dict.fromkeys(
            ("p", "entropy", "limit", "low", "high"), float
        ) if name == "private_oof" else None

        return pd.read_csv(
            d / (name + ".csv"),
            converters=converters
        )
    meta=json.loads((d/"metadata.json").read_text())
    def require(ok,why):
        if not ok:
            raise ValueError(why)
    n=meta['profiles']
    require(meta['synthetic'] is synthetic and meta['threshold']==.5 and meta['target']==.8,"Run mode")
    if not synthetic:
        require((n,meta["groups"],meta["positives"])==(109,51,36),"Historical counts")
    a=read("fold_audit")
    require(len(a)==10 and not a.duplicated(["family","outer_fold"]).any() and
        (a.filter(like="_max_delta")<=1e-6).all().all() and a.group_overlap.eq(0).all(),"Historical parity")
    require((a.valid+a.one_class+a.nonconverged==a.requested).all() and
            a.requested.eq(meta["bootstrap_attempts"]).all() and a.valid.ge(2).all() and
            a.inner_coverage.ge(.8).all(),"Refits or threshold")
    o=read("private_oof")
    s=read("selective_summary")
    r=read("stress_repeats")
    require(len(o)==2*n and len(s)==10 and len(r)==268 and len(read("stress_summary"))==36,"Counts")
    require((r.accepted+r.critical_missing+r.other_missing+r.uncertain==n).all(),"Gate accounting")
    missing=r[r.scenario.str.startswith("missing_")]
    require(len(missing)==4 and missing.accepted.eq(0).all() and missing.risk.isna().all(),"Outage")
    for fam,q in o.groupby("family"):
        require(sorted(q.profile_id)==list(range(n)) and q.actual.sum()==meta["positives"],"OOF ids")
        require(np.allclose(entropy(q.p),q.entropy) and np.array_equal(q.issued,q.entropy<=q.limit),"Entropy")
        t=s[s.family==fam].set_index("policy")
        stable=~((q.low<.5)&(q.high>=.5))
        for k,mask in dict(all=np.ones(n,bool),entropy=q.issued,agreement=q.agree,
                bootstrap_stable=stable,combined=q.issued&q.agree&stable).items():
            m=metrics(q.actual,q.p,q.group,mask)
            require(all(np.isclose(t.loc[k,j],v,equal_nan=True) for j,v in m.items()),"Policy metrics")
        clean=r[(r.family==fam)&(r.scenario=="clean")].iloc[0]
        require(clean.accepted==t.loc["entropy","accepted"] and clean.errors==t.loc["entropy","fp"]+t.loc["entropy","fn"],"Clean gate")
        if not synthetic:
            expected=.03659709716243745 if fam=="logistic" else .041584015158950736
            require(abs(t.loc["all","brier"]-expected)<2e-6,"Historical Brier")
    cf=read("conformal_folds")
    require(len(cf)==10,"Feasibility rows")
    good=cf[cf.status.isin(["ok","full_set_fallback"])]
    if len(good):
        require((good.singleton+good.both+good["empty"]==good.n).all(),"Set counts")
    print("Day 13 report checks passed", "synthetic" if synthetic else "historical")

if __name__=="__main__":
    import argparse
    a=argparse.ArgumentParser()
    a.add_argument("--out",default="reports/day13")
    a.add_argument("--synthetic",action="store_true")
    args=a.parse_args()
    verify(args.out,args.synthetic)
