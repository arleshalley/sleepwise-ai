from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def plot(out):
    d=Path(out)
    dest=d/"figures"
    dest.mkdir(exist_ok=True)
    read=lambda n:pd.read_csv(d/(n+".csv"))
    scope="Synthetic demonstration" if json.loads((d/"metadata.json").read_text())["synthetic"] else "Historical grouped OOF"
    colors=["#147b80","#b55229","#6762a4"]
    def save(fig,name):
        fig.text(.5,.012,scope+"  •  research threshold 0.5",ha="center",fontsize=9)
        fig.tight_layout(rect=(0,.05,1,.98))
        fig.savefig(dest/(name+".png"),dpi=150,bbox_inches="tight")
        plt.close(fig)
    curves=read("risk_coverage")
    fig,axes=plt.subplots(1,2,figsize=(11,4.6),sharey=True)
    for ax,(fam,q) in zip(axes,curves.groupby("family")):
        for col,(k,z) in zip(colors,q.groupby("score")):
            ax.step(z.coverage,z.risk,where="post",label=k.replace("_"," "),color=col)
        ax.set(title=fam.replace("_"," "),xlabel="Accepted fraction",ylabel="Error among accepted",xlim=(0,1),ylim=(0,None))
        ax.legend(fontsize=8)
    save(fig,"01_risk_coverage")
    s=read("selective_summary")
    for i,(fields,title) in enumerate([(["coverage","positive_coverage","negative_coverage"],"Fraction scored"),
                                      (["fn","fp","deferred_positive"],"Profile counts")],2):
        fig,axes=plt.subplots(1,2,figsize=(12,5),sharex=True)
        for ax,(fam,q) in zip(axes,s.groupby("family")):
            q.set_index("policy")[fields].plot.barh(ax=ax,color=colors,width=.8)
            ax.set(title=fam.replace("_"," "),xlabel=title,ylabel="")
            ax.legend(loc="upper center",bbox_to_anchor=(.5,-.13),fontsize=8,ncol=2)
        save(fig,f"0{i}_"+fields[0])
    q=read("stress_summary")
    fig,ax=plt.subplots(figsize=(10,8))
    q.pivot(index="scenario",columns="family",values="coverage").plot.barh(ax=ax,color=colors)
    ax.set(xlim=(0,1),xlabel="Mean fraction issued after completeness and entropy checks",ylabel="")
    ax.legend(loc="upper center",bbox_to_anchor=(.5,-.08),ncol=2)
    save(fig,"04_stress_coverage")
    q=read("conformal_folds")
    fig,ax=plt.subplots(figsize=(10,5))
    ok=q[q.status.isin(["ok","full_set_fallback"])].copy()
    if len(ok):
        ok.index=ok.family+" / fold "+ok.outer_fold.astype(str)
        ok[["empty","singleton","both"]].plot.barh(stacked=True,ax=ax,color=colors)
        ax.legend(loc="upper center",bbox_to_anchor=(.5,-.12),ncol=3)
    else:
        ax.text(.5,.5,"No feasible folds",ha="center")
    ax.set(title="Separate fixed models • prediction set sizes",xlabel="Profiles")
    save(fig,"05_sets")
    return dest

if __name__=="__main__":
    import sys
    plot(sys.argv[1] if len(sys.argv)>1 else "reports/day13")
