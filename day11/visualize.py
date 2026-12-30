"""Reproduce figures from completed Day 11 reports, without any model fitting."""
from pathlib import Path
import argparse,json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NAMES={"logistic":"L1 Logistic Regression","gradient_boosting":"Gradient Boosting"}
COLORS={"logistic":"#147d92","gradient_boosting":"#bd643f"}

def plot_all(out):
    out=Path(out); meta=json.loads((out/"metadata.json").read_text())
    figures=out/"figures"; figures.mkdir(exist_ok=True)
    names=dict(NAMES)
    if meta["synthetic"]:names["logistic"]="Tuned Logistic Regression (synthetic)"
    def read(name):return pd.read_csv(out/(name+".csv"))
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,"figure.dpi":140})
    footer="SYNTHETIC DEMONSTRATION — not dataset findings" if meta["synthetic"] else "Historical F/reduced OOF • descriptive research, not clinical validation"
    def finish(fig,name):
        fig.text(.5,.012,footer,ha="center",fontsize=8,color="#666666")
        fig.tight_layout(rect=(0,.035,1,.96));fig.savefig(figures/(name+".png"),dpi=180,bbox_inches="tight",facecolor="white");plt.close(fig)
    s=read("shap_importance")
    fig,axs=plt.subplots(1,2,figsize=(13,5.7),sharex=True)
    for ax,(family,label) in zip(axs,names.items()):
        q=s[s.family==family].sort_values("mean_abs_shap")
        i=np.arange(len(q));ax.barh(i-.18,q.mean_abs_shap,height=.34,color=COLORS[family],label="Profile-weighted")
        ax.barh(i+.18,q.group_equal_mean_abs_shap,height=.34,color="#8999ad",label="Equal-group")
        ax.set_yticks(i,q.feature);ax.set_title(label);ax.set_xlabel("Mean |SHAP| (log odds)");ax.legend(fontsize=8)
    fig.suptitle("Global exact SHAP — source-feature attribution",fontweight="bold");finish(fig,"01_global_shap")
    p=read("permutation_importance")
    fig,axs=plt.subplots(1,2,figsize=(13,5.7))
    for ax,(family,label) in zip(axs,names.items()):
        q=p[p.family==family].sort_values("delta_brier_mean");i=np.arange(len(q))
        ax.barh(i-.18,q.delta_brier_mean,height=.34,color=COLORS[family],label="All profiles")
        ax.barh(i+.18,q.eligible_delta_brier_mean,height=.34,color="#8999ad",label="Eligible only")
        ax.axvline(0,color="#333",lw=.8);ax.set_yticks(i,q.feature);ax.set_xlabel("Increase in Brier loss");ax.set_title(f"{label}\nEligible: {q.eligible_coverage.iloc[0]:.1%}")
        ax.legend(fontsize=8)
    fig.suptitle("Group-block permutation importance",fontweight="bold");finish(fig,"02_permutation")
    c=read("coefficient_stability");q=c[c.contrast.str.startswith("+")].sort_values("median_delta_log_odds")
    fig,ax=plt.subplots(figsize=(9,5));i=np.arange(len(q))
    ax.hlines(i,q.min_delta_log_odds,q.max_delta_log_odds,color="#8999ad",lw=3);ax.scatter(q.median_delta_log_odds,i,color=COLORS["logistic"],zorder=3)
    ax.set_yticks(i,[f"{f} ({v})" for f,v in zip(q.feature,q.contrast)]);ax.axvline(0,color="#333",ls="--");ax.set_xlabel("Log-odds contrast (median and observed fold range)")
    ax.set_title("Logistic coefficient stability — raw-unit contrasts, not confidence intervals");finish(fig,"03_coefficient_stability")
    e=read("local_examples");a=read("shap_values");l=read("local_additivity")
    fig,axs=plt.subplots(1,2,figsize=(13,5.7))
    for ax,(family,label) in zip(axs,names.items()):
        q=e[e.family==family]
        if q.empty:ax.axis("off");continue
        row=q[q.reason=="highest_loss_error"];pid=int((row if len(row) else q).iloc[0].profile_id)
        t=a[(a.family==family)&(a.profile_id==pid)].sort_values("shap_log_odds")
        z=l[(l.family==family)&(l.profile_id==pid)].iloc[0]
        ax.barh(t.feature,t.shap_log_odds,color=np.where(t.shap_log_odds>=0,"#bd643f","#147d92"))
        ax.axvline(0,color="#333",lw=.8);ax.set_xlabel("Signed SHAP (log odds)")
        ax.set_title(f"{label}\nActual={int(z.actual)}, predicted={int(z.prediction)}, p={z.probability:.3f}\nBase={z.base_log_odds:.2f}; final logit={z.predicted_log_odds:.2f}",fontsize=10)
    fig.suptitle("Local explanations — highest-loss error (or nearest correct if none)",fontweight="bold");finish(fig,"04_local_explanation")
    d=read("summary");fig,axs=plt.subplots(1,2,figsize=(9,4.5))
    for ax,(family,label) in zip(axs,names.items()):
        z=d[d.family==family].iloc[0];m=np.array([[z.tn,z.fp],[z.fn,z.tp]],dtype=int)
        ax.imshow(m,cmap="Blues",vmin=0,vmax=max(d.tn.max(),d.tp.max(),d.fp.max(),d.fn.max()))
        for j in range(2):
            for k in range(2):ax.text(k,j,str(m[j,k]),ha="center",va="center",color="black",bbox={"facecolor":"white","alpha":.6,"edgecolor":"none"})
        ax.set_xticks([0,1],["0","1"]);ax.set_yticks([0,1],["0","1"]);ax.set_xlabel("Prediction");ax.set_ylabel("Actual");ax.set_title(label)
    fig.suptitle("OOF errors at fixed threshold 0.5",fontweight="bold");finish(fig,"05_confusion")
    q=read("subgroup_metrics");q=q[q.family=="logistic"].copy();q["label"]=q.subgroup+" · "+q.level.astype(str);q=q.sort_values(["subgroup","level"])
    fig,ax=plt.subplots(figsize=(10,max(4,.36*len(q)+2)));i=np.arange(len(q))
    ax.barh(i,q.groups,color=np.where(q.status=="descriptive","#147d92","#b8b8b8"));ax.set_yticks(i,q.label);ax.set_xlabel("Distinct groups")
    for j,(_,r) in enumerate(q.iterrows()):ax.text(r.groups+.15,j,"reported" if r.status=="descriptive" else "insufficient",va="center",fontsize=8)
    ax.set_xlim(0,max(q.groups)*1.35+2);ax.set_title("Subgroup support — performance suppressed when under-supported");finish(fig,"06_subgroup_support")
    r=read("shap_fold_importance");fig,axs=plt.subplots(1,2,figsize=(12,5.8))
    for ax,(family,label) in zip(axs,names.items()):
        q=r[r.family==family].pivot(index="feature",columns="outer_fold",values="rank")
        im=ax.imshow(q.to_numpy(),cmap="viridis_r",vmin=1,vmax=len(q),aspect="auto")
        ax.set_yticks(range(len(q)),q.index);ax.set_xticks(range(len(q.columns)),q.columns);ax.set_xlabel("Verified outer fold");ax.set_title(label)
        for j in range(len(q)):
            for k in range(len(q.columns)):ax.text(k,j,f"{q.iloc[j,k]:g}",ha="center",va="center",color="white" if q.iloc[j,k]>len(q)/2 else "black",fontsize=8)
    fig.suptitle("SHAP importance rank stability (1 = highest)",fontweight="bold");finish(fig,"07_rank_stability")
    return figures

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",default="reports/day11");a=p.parse_args();print(plot_all(a.out))
