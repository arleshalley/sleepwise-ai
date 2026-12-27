"""Visualize only saved outer OOF and inner search summaries; never refit."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

LABELS={"logistic_fixed":"LR fixed","gb_fixed":"GB fixed","logistic_tuned":"LR tuned",
        "gb_tuned":"GB tuned","family_selected":"Nested selection"}


def plot_all(out):
    out=Path(out)
    dest=out/"figures";dest.mkdir(exist_ok=True)
    meta=json.loads((out/"metadata.json").read_text())
    tag="SYNTHETIC — not actual SLEEPWISE results" if meta["synthetic"] else "Development experiment • fixed Day 8 outer folds • not clinical validation"
    summary=pd.read_csv(out/"model_summary.csv")
    folds=pd.read_csv(out/"outer_fold_metrics.csv")
    trial=pd.read_csv(out/"inner_trial_scores.csv")
    chosen=pd.read_csv(out/"selected_candidates.csv")
    boot=pd.read_csv(out/"paired_bootstrap.csv")
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                         "axes.facecolor":"#f8fafc"})
    colors=dict(zip(LABELS,["#64748b","#94a3b8","#087f8c","#d97706","#7c3aed"]))
    names=list(summary.model)
    def save(fig,filename,title):
        fig.suptitle(title,fontsize=15,fontweight="bold")
        fig.text(.5,.012,tag,ha="center",fontsize=9,color="#475569")
        fig.tight_layout(rect=(0,.05,1,.94))
        fig.savefig(dest/filename,dpi=160,bbox_inches="tight");plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(12,4.5),sharey=True)
    for ax,col,label in zip(axes,["roc_auc","f1","brier"],["ROC AUC ↑","F1 ↑","Brier ↓"]):
        ax.barh([LABELS[n] for n in names],summary[col],color=[colors[n] for n in names])
        ax.set_xlim(0,1.12);ax.set_title(label)
        for j,v in enumerate(summary[col]):ax.text(v+.012,j,f"{v:.3f}",va="center",fontsize=9)
    axes[0].invert_yaxis(); save(fig,"01_performance.png","Day 9 | pooled outer OOF performance")
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    for name,q in folds.groupby("model",sort=False):
        axes[0].plot(q.outer_fold,q.roc_auc,"o-",label=LABELS[name],color=colors[name])
        axes[1].plot(q.outer_fold,q.brier,"o-",label=LABELS[name],color=colors[name])
    for ax,metric in zip(axes,["ROC AUC ↑","Brier ↓"]):
        ax.set(xlabel="Outer fold",ylabel=metric,xticks=range(1,6))
    axes[1].legend(fontsize=8);save(fig,"02_outer_folds.png","Day 9 | held-out fold behavior")
    fig,axes=plt.subplots(1,2,figsize=(12,4.5),sharey=True)
    for ax,family in zip(axes,["logistic","gradient_boosting"]):
        q=trial[(trial.family==family)&(trial.status=="COMPLETED")]
        for fold,s in q.groupby("outer_fold"):
            ax.scatter(np.repeat(fold,len(s)),s.brier,color="#94a3b8",alpha=.65,s=18)
        winner=chosen[chosen.model==("logistic_tuned" if family=="logistic" else "gb_tuned")]
        ax.scatter(winner.outer_fold,winner.inner_brier,color="#0d9488",marker="D",s=55,label="Selected")
        ax.set(title=family.replace("_"," ").title(),xlabel="Outer fold (inner scores)",xticks=range(1,6))
    axes[0].set_ylabel("Pooled inner Brier ↓");axes[1].legend()
    save(fig,"03_inner_search.png","Day 9 | inner-only candidate search")
    chosen_joint=chosen[chosen.model=="family_selected"]
    fig,ax=plt.subplots(figsize=(10,4.5))
    cols=["outer_fold","family","candidate_id","inner_brier"]
    cells=[[str(r.outer_fold),r.family.replace("_"," "),r.candidate_id,f"{r.inner_brier:.4f}"] for r in chosen_joint.itertuples()]
    ax.axis("off");table=ax.table(cellText=cells,colLabels=["Outer fold","Selected family","Candidate","Inner Brier"],loc="center",cellLoc="center")
    table.auto_set_font_size(False);table.set_fontsize(10);table.scale(1,1.7)
    for (row,col),cell in table.get_celld().items():
        if row==0: cell.set_facecolor("#e2e8f0");cell.set_text_props(weight="bold")
    save(fig,"04_selection.png","Day 9 | family choice learned within each outer train partition")
    fig,axes=plt.subplots(1,3,figsize=(13,5.5),sharey=True)
    labels=[f"{LABELS[r.model]} vs {LABELS[r.reference]}" for r in boot[boot.metric=="roc_auc"].itertuples()]
    for ax,metric in zip(axes,["roc_auc","f1","brier"]):
        q=boot[boot.metric==metric]
        iy=np.arange(len(q))
        ax.hlines(iy,q.lower_95,q.upper_95,color="#64748b")
        ax.scatter(q.delta,iy,color="#087f8c",zorder=3)
        ax.axvline(0,color="#94a3b8",ls="--");ax.set_title("Δ "+metric.replace("_"," "))
        ax.set_xlabel("Candidate minus reference")
    axes[0].set_yticks(np.arange(len(labels)),labels);axes[0].invert_yaxis()
    save(fig,"05_paired_uncertainty.png","Day 9 | conditional paired group-bootstrap intervals")
    print("Figures saved to",dest)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",default="reports/day9")
    plot_all(p.parse_args().out)
