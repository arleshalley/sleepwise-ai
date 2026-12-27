"""Reproduce figures exclusively from previously evaluated OOF outputs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve, roc_curve


def plot_all(out):
    out = Path(out)
    s = pd.read_csv(out/"model_summary.csv")
    oof = pd.read_csv(out/"oof_predictions.csv")
    f = pd.read_csv(out/"fold_metrics.csv")
    status = pd.read_csv(out/"feasibility.csv")
    meta = json.loads((out/"metadata.json").read_text())
    tag = "SYNTHETIC DEMONSTRATION — not Sleepwise results" if meta["synthetic"] else "Exploratory grouped OOF • not clinical validation"
    dest = out/"figures"
    dest.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "figure.facecolor": "#ffffff", "axes.facecolor": "#f9fafb"})
    colors = dict(zip(s.model.unique(), plt.get_cmap("tab10").colors))

    def save(fig, path, title):
        fig.suptitle(title, fontsize=15, fontweight="bold")
        fig.text(.5, .012, tag, ha="center", color="#555555", fontsize=9)
        fig.tight_layout(rect=(0,.04,1,.94))
        fig.savefig(path, dpi=160, bbox_inches="tight")
        plt.close(fig)

    # One overview for feasibility; collapse duplicate model status per protocol.
    configs = status.groupby(["protocol", "feature_set"], sort=False).agg(
        groups=("groups", "first"), completed=("status", lambda x: (x=="COMPLETED").sum()),
        infeasible=("status", lambda x: (x=="INFEASIBLE").sum())).reset_index()
    names = configs.protocol + " / " + configs.feature_set
    fig, ax = plt.subplots(figsize=(11, max(4, .48*len(names)+1.5)))
    bars = ax.barh(names, configs.groups, color=np.where(configs.completed>0,"#297d85","#b7b7b7"))
    ax.bar_label(bars, labels=[f"{g} groups | {c} models completed" for g,c in zip(configs.groups,configs.completed)], padding=5)
    ax.set_xlim(0, max(configs.groups)*1.6)
    ax.invert_yaxis()
    ax.set_xlabel("Number of connected groups")
    save(fig, dest/"00_group_feasibility.png", "Validation feasibility")

    for (protocol, fs), g in s.groupby(["protocol", "feature_set"], sort=False):
        folder = dest/f"{protocol}__{fs}"
        folder.mkdir(exist_ok=True)
        pred = oof[(oof.protocol==protocol)&(oof.feature_set==fs)]
        fold = f[(f.protocol==protocol)&(f.feature_set==fs)]
        order = g.sort_values("roc_auc", ascending=False)
        title = f"{protocol} / {fs}"
        fig, axes = plt.subplots(1,3, figsize=(13,5), sharey=True)
        for ax, metric, label in zip(axes,["roc_auc","f1","brier"],["ROC AUC ↑","F1 ↑","Brier ↓"]):
            ax.barh(order.model, order[metric],color=[colors[n] for n in order.model])
            ax.set_xlim(0,1.09); ax.set_title(label)
            for i,v in enumerate(order[metric]):
                ax.text(v+.012,i,f"{v:.3f}", va="center",fontsize=8)
        axes[0].invert_yaxis()
        save(fig,folder/"01_performance.png",title+" • pooled performance")

        fig, axes = plt.subplots(1,2, figsize=(12,5))
        for name, q in pred.groupby("model",sort=False):
            fpr,tpr,_ = roc_curve(q.actual,q.probability)
            prec,rec,_ = precision_recall_curve(q.actual,q.probability)
            axes[0].plot(fpr,tpr,label=name,color=colors[name])
            axes[1].plot(rec,prec,label=name,color=colors[name])
        axes[0].plot([0,1],[0,1],"--",color="gray"); axes[1].axhline(pred.actual.mean(),ls="--",color="gray")
        axes[0].set(xlabel="False positive rate",ylabel="True positive rate",title="ROC")
        axes[1].set(xlabel="Recall",ylabel="Precision",title="Precision–recall")
        axes[1].legend(fontsize=8,loc="best")
        save(fig,folder/"02_roc_pr.png",title+" • discrimination")

        fig, ax = plt.subplots(figsize=(8,5.5))
        for name, q in pred.groupby("model",sort=False):
            frac,mean = calibration_curve(q.actual,q.probability,n_bins=5,strategy="quantile")
            ax.plot(mean,frac,"o-",label=name,color=colors[name],markersize=4)
        ax.plot([0,1],[0,1],"--",color="gray")
        ax.set(xlim=(0,1),ylim=(0,1),xlabel="Mean predicted probability",ylabel="Observed positive fraction")
        ax.legend(fontsize=8)
        save(fig,folder/"03_calibration.png",title+" • reliability (5 quantile bins)")

        fig, axes = plt.subplots(1,2, figsize=(13,5.5))
        for _,r in g.iterrows():
            for ax,xlabel,xval in [(axes[0],"Median pickle bytes",r.serialized_bytes_median),
                                   (axes[1],"Median single-profile prediction (ms)",r.single_ms_median)]:
                ax.scatter(xval,r.roc_auc,color=colors[r.model],s=65,marker="D" if r.pareto else "o",label=r.model)
                ax.set_xscale("log"); ax.set_xlabel(xlabel); ax.set_ylabel("Pooled ROC AUC")
        axes[1].legend(fontsize=8,loc="best")
        save(fig,folder/"04_complexity.png",title+" • discrimination vs cost (diamond = 3-objective Pareto)")

        fig, axes = plt.subplots(1,2,figsize=(12,5),sharey=True)
        names = list(order.model)
        for j,name in enumerate(names):
            q=fold[fold.model==name]
            axes[0].scatter(q.roc_auc,[j]*len(q),color=colors[name],alpha=.8)
            axes[1].scatter(q.auc_gap,[j]*len(q),color=colors[name],alpha=.8)
        axes[0].set_yticks(range(len(names)),names)
        axes[0].invert_yaxis(); axes[0].set_xlabel("Validation fold ROC AUC")
        axes[1].axvline(0,color="gray",ls="--"); axes[1].set_xlabel("Train AUC − validation AUC")
        save(fig,folder/"05_fold_stability.png",title+" • variability and apparent overfit")

        n=len(order); cols=3; rows=int(np.ceil(n/cols))
        fig, axes=plt.subplots(rows,cols,figsize=(10,3*rows),squeeze=False)
        for ax,(_,r) in zip(axes.flat,order.iterrows()):
            cm=np.array([[r.tn,r.fp],[r.fn,r.tp]],int)
            ax.imshow(cm,cmap="Blues",vmin=0,vmax=max(1,cm.max()))
            for i in range(2):
                for j in range(2):
                    ax.text(j,i,str(cm[i,j]),ha="center",va="center",color="white" if cm[i,j]>.55*cm.max() else "black")
            ax.set(xticks=[0,1],yticks=[0,1],xlabel="Predicted",ylabel="Actual",title=r.model)
        for ax in list(axes.flat)[n:]: ax.axis("off")
        save(fig,folder/"06_confusion.png",title+" • confusion matrices at 0.5")
    print(f"Figures saved to {dest}")


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",default="reports/day8")
    plot_all(p.parse_args().out)
