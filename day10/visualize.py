"""Regenerate report figures from saved CSVs only."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

LABELS={"raw_05":"Raw","sigmoid_05":"Sigmoid","isotonic_05":"Isotonic","selected_05":"Selected","selected_adaptive":"Selected + threshold"}
COLORS={"raw_05":"#64748b","sigmoid_05":"#0891b2","isotonic_05":"#d97706","selected_05":"#0d9488","selected_adaptive":"#7c3aed"}
FAMS=("logistic","gradient_boosting")
NAMES=("Logistic Regression","Gradient Boosting")

def plot_all(out):
    out=Path(out); dest=out/"figures"; dest.mkdir(exist_ok=True)
    metadata=json.loads((out/"metadata.json").read_text())
    mode="SYNTHETIC — not actual SLEEPWISE results" if metadata["synthetic"] else "Actual retrospective profiles — not clinical validation"
    s=pd.read_csv(out/"summary.csv"); r=pd.read_csv(out/"reliability.csv")
    d=pd.read_csv(out/"decision_curve.csv"); c=pd.read_csv(out/"selected_procedures.csv")
    b=pd.read_csv(out/"paired_bootstrap.csv"); f=pd.read_csv(out/"outer_fold_metrics.csv")
    def finish(fig,title,file):
        fig.suptitle(title,fontsize=15,fontweight="bold")
        fig.text(.5,.015,mode,ha="center",fontsize=9,color="#475569")
        fig.tight_layout(rect=(0,.05,1,.94)); fig.savefig(dest/file,dpi=160,bbox_inches="tight"); plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(11,4.8),sharex=True,sharey=True)
    for ax,fam,title in zip(axs,FAMS,NAMES):
        ax.plot([0,1],[0,1],"--",color="#94a3b8",label="Ideal")
        for name in ("raw_05","sigmoid_05","isotonic_05","selected_05"):
            q=r[(r.family==fam)&(r.procedure==name)&(r.n>0)]
            ax.plot(q.mean_p,q.observed,"o-",label=LABELS[name],color=COLORS[name])
            if name=="selected_05":
                for row in q.itertuples(): ax.annotate(f"n={row.n}",(row.mean_p,row.observed),xytext=(4,-11),textcoords="offset points",fontsize=7)
        ax.set(title=title,xlabel="Mean predicted probability",xlim=(-.025,1.025),ylim=(-.025,1.025)); ax.grid(alpha=.2)
    axs[0].set_ylabel("Observed positive fraction"); axs[1].legend(fontsize=8,loc="upper left")
    finish(fig,"Day 10 | reliability (5 fixed-width bins)","01_reliability.png")
    fig,axs=plt.subplots(1,3,figsize=(13,5))
    for ax,metric in zip(axs,("brier","log_loss","ece")):
        for k,fam in enumerate(FAMS):
            q=s[(s.family==fam)&(s.procedure!="selected_adaptive")].set_index("procedure").loc[list(LABELS)[:4]]
            ax.barh(np.arange(4)+(.17 if k else -.17),q[metric],height=.3,label=NAMES[k],color=["#0d9488","#d97706"][k])
        ax.set_yticks(np.arange(4),list(LABELS.values())[:4]); ax.invert_yaxis();ax.set_title(metric.replace("_"," ").title()+" ↓");ax.grid(axis="x",alpha=.2)
    axs[-1].legend(fontsize=8);finish(fig,"Day 10 | probability quality","02_probability_metrics.png")
    fig,axs=plt.subplots(1,2,figsize=(11,4.5),sharey=True)
    for ax,fam,title in zip(axs,FAMS,NAMES):
        q=c[c.family==fam].sort_values("outer_fold")
        ax.plot(q.outer_fold,q.selected_threshold,"o-",color="#7c3aed",label="Selected threshold");ax.axhline(.5,color="#64748b",ls="--",label="Fixed 0.5")
        for row in q.itertuples(): ax.annotate(row.selected_calibration,(row.outer_fold,row.selected_threshold),xytext=(0,9),textcoords="offset points",ha="center",fontsize=9)
        ax.set(title=title,xlabel="Outer fold",xticks=range(1,6),ylim=(0,1));ax.grid(alpha=.2);ax.legend(fontsize=8)
    axs[0].set_ylabel("Threshold");finish(fig,"Day 10 | training-side calibration and threshold selection","03_selection.png")
    fig,axs=plt.subplots(1,2,figsize=(11,4.5),sharey=True)
    for ax,fam,title in zip(axs,FAMS,NAMES):
        for name in ("raw_05","selected_05","selected_adaptive"):
            q=f[(f.family==fam)&(f.procedure==name)]
            ax.plot(q.outer_fold,q.balanced_accuracy,"o-",color=COLORS[name],label=LABELS[name])
        ax.set(title=title,xlabel="Outer fold",xticks=range(1,6),ylim=(0,1.06));ax.grid(alpha=.2);ax.legend(fontsize=8)
    axs[0].set_ylabel("Balanced accuracy");finish(fig,"Day 10 | held-out classification by fold","04_threshold_performance.png")
    fig,axs=plt.subplots(1,2,figsize=(11,4.5),sharey=True)
    for ax,fam,title in zip(axs,FAMS,NAMES):
        for name in ("raw_05","sigmoid_05","isotonic_05","selected_05"):
            q=d[(d.family==fam)&(d.procedure==name)]
            ax.plot(q.risk_threshold,q.net_benefit,label=LABELS[name],color=COLORS[name])
        ax.plot(q.risk_threshold,q.treat_all,"--",label="Act on all",color="#94a3b8");ax.axhline(0,ls=":",color="#334155",label="Act on none")
        ax.set(title=title,xlabel="Hypothetical risk threshold");ax.grid(alpha=.2)
    # Zoom to probability-procedure range; preserve full act-all values in CSV.
    lo=min(0.,float(d.net_benefit.min())); hi=max(0.,float(d.net_benefit.max()))
    pad=max(.025,(hi-lo)*.12)
    axs[0].set_ylim(lo-pad,hi+pad)
    axs[0].set_ylabel("Net benefit");axs[1].legend(fontsize=8,loc="lower left")
    finish(fig,"Day 10 | hypothetical decision curves — model-range zoom (act-all may extend below)","05_decision_curve.png")
    fig,axs=plt.subplots(1,3,figsize=(13,4.7),sharey=True)
    for ax,metric in zip(axs,("brier","f1","balanced_accuracy")):
        q=b[b.metric==metric].reset_index(drop=True)
        labels=[("LR" if t.family=="logistic" else "GB")+(" calibration" if t.procedure=="selected_05" else " threshold") for t in q.itertuples()]
        for i,t in enumerate(q.itertuples()):
            ax.hlines(i,t.lower_95,t.upper_95,color="#64748b",linewidth=2);ax.plot(t.delta,i,"o",color="#0d9488")
        ax.axvline(0,ls="--",color="#94a3b8");ax.set_yticks(range(len(q)),labels);ax.xaxis.set_major_locator(MaxNLocator(5));ax.set_title("Δ "+metric.replace("_"," "));ax.grid(axis="x",alpha=.2)
    axs[0].invert_yaxis()
    finish(fig,"Day 10 | conditional paired group bootstrap (not refitting)","06_paired_uncertainty.png")
    print(f"Figures saved to {dest}")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",default="reports/day10")
    plot_all(p.parse_args().out)
