"""Regenerate figures from aggregate exports without refitting."""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

def plot_all(out):
    out=Path(out)
    dest=out/"figures"
    dest.mkdir(exist_ok=True)
    read=lambda n:pd.read_csv(out/(n+".csv"))
    meta=json.loads((out/"metadata.json").read_text())
    scope="SYNTHETIC DEMO" if meta["synthetic"] else "Historical F/reduced cohort"
    colors=["#007b78","#b65025"]
    def finish(fig,name):
        fig.text(.5,.014,scope+"  |  Fixed threshold 0.5  |  Simulated stress",ha="center",fontsize=9)
        fig.tight_layout(rect=(0,.055,1,.98))
        fig.savefig(dest/(name+".png"),dpi=155,bbox_inches="tight")
        plt.close(fig)
    def bars(df,key,metric,title,xlabel,name):
        q=df.pivot(index=key,columns="family",values=metric)[["logistic","gradient_boosting"]]
        q.columns=["Logistic regression","Gradient boosting"]
        q.index=[s.replace("_"," ") for s in q.index]
        fig,ax=plt.subplots(figsize=(10,max(4,len(q)*.41+2)))
        q.plot.barh(ax=ax,color=colors,width=.76)
        ax.set(xlabel=xlabel,ylabel="",title=title)
        ax.axvline(0,color="#333",lw=.7)
        ax.legend(loc="upper center",bbox_to_anchor=(.5,-.23 if len(q)<5 else -.10),ncol=2,frameon=False)
        finish(fig,name)
    d=read("scenario_summary")
    for k,title,label in [("delta_brier","Change in Brier loss","Stressed minus clean"),
                          ("flip","Classification changes","Fraction of profiles"),
                          ("mean_abs_change","Probability sensitivity","Mean absolute change")]:
        bars(d,"scenario",k,title,label,k)
    bars(read("case_mix"),"mix","brier","Age composition scenarios","Weighted Brier loss","case_mix")
    q=d[d.family=="logistic"].set_index("scenario")[["flag_rate","unseen_rate","train_match_rate"]]
    q.columns=["Novelty flag","Unseen category","Exact training match"]
    fig,ax=plt.subplots(figsize=(10,9))
    q.plot.barh(ax=ax,color=colors+["#7661a4"])
    ax.set(xlabel="Fraction of profiles",ylabel="",title="Input checks shared by both models")
    ax.legend(loc="upper center",bbox_to_anchor=(.5,-.08),ncol=3,frameon=False)
    finish(fig,"novelty")
    q=read("paired_bootstrap").query("comparison=='GB_minus_LR' and weighting=='profile'")
    fig,ax=plt.subplots(figsize=(10,8))
    ax.hlines(q.scenario,q.lower95,q.upper95,color="#456477",lw=2)
    ax.scatter(q.estimate,q.scenario,color=colors[0])
    ax.axvline(0,color="black",ls="--",lw=1)
    ax.set(title="Difference in Brier degradation with paired 95% group intervals",
           xlabel="Gradient boosting minus logistic regression")
    finish(fig,"paired")
    return dest

if __name__=="__main__":
    import sys
    print(plot_all(sys.argv[1]))
