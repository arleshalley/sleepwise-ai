"""Post-run consistency checks. Run against the completed actual report directory."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

def verify(out,synthetic=False):
    out=Path(out)
    meta=json.loads((out/"metadata.json").read_text())
    def require(ok,msg):
        if not ok:
            raise ValueError(msg)
    require(meta["synthetic"] is synthetic and meta["threshold"]==.5,"Wrong run mode")
    n=meta["profiles"]
    read=lambda name:pd.read_csv(out/(name+".csv"))
    a=read("parity")
    require(len(a)==10 and a.filter(like="max_delta").max().max()<=1e-6,"Parity")
    require((a[["group_overlap","exact_exposure"]]==0).all().all(),"Exposure")
    s=read("scenario_summary")
    require(len(s)==36 and np.allclose(s.flip,s.new_error+s.corrected),"Flip accounting")
    require(len(read("private_predictions"))==2*n*(14+4*meta["repeats"]),"Row count")
    require(len(read("private_grid"))==2*n and len(read("case_mix"))==6,"Grid or mix")
    b=read("paired_bootstrap")
    require(len(b)==108 and b.draws.eq(meta["bootstrap"]).all(),"Bootstrap coverage")
    for weighting,col in [("profile","delta_brier"),("equal_group","group_delta_brier")]:
        d=s.pivot(index="scenario",columns="family",values=col)
        p=b[b.weighting==weighting].pivot(index="scenario",columns="comparison",values="estimate")
        require(d.index.equals(p.index) and np.allclose(p.GB_minus_LR,d.gradient_boosting-d.logistic)
                and np.allclose(p.LR,d.logistic) and np.allclose(p.GB,d.gradient_boosting),"Paired estimates")
    if not synthetic:
        require(n==109 and meta["groups"]==51 and meta["positives"]==36,"Cohort")
        clean=s[s.scenario=="clean"].set_index("family")
        for fam,ref in [("logistic",.03659709716243745),("gradient_boosting",.041584015158950736)]:
            require(abs(clean.loc[fam,"brier"]-ref)<2e-6,"Historical Brier")
    print("Day 12 report checks passed", "synthetic" if synthetic else "historical")

if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",default="reports/day12")
    parser.add_argument("--synthetic",action="store_true")
    args=parser.parse_args()
    verify(args.out,args.synthetic)
