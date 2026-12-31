import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS = ["#08776f", "#bb4e23"]
MODELS = ["logistic", "gradient_boosting"]
NAMES = ["L1 logistic regression", "Gradient boosting"]


def plot(out, counts, e, synthetic):
    dest = out / "figures"
    dest.mkdir(exist_ok=True)
    tag = "SYNTHETIC DEMO" if synthetic else "Historical grouped predictions"
    fields = ["Gender", "Age band", "BMI Category"]
    sel = counts[counts.field.isin(fields) & (counts.policy == "entropy")]
    for name, title, fieldset, policy, comparison, metric in [
        ("01_sensitivity", "Sensitivity with all predictions issued", fields, "all", "rate", "sensitivity"),
        ("02_deferral", "Positive coverage under entropy screening", fields, "entropy", "rate", "positive_coverage"),
        ("03_gaps", "Positive detection gap against all other profiles", fields, "entropy", "level_minus_rest", "detection"),
        ("04_occupation", "Coverage by recorded occupation", ["Occupation"], "entropy", "rate", "coverage"),
        ("05_intersections", "Positive detection by gender and age", ["Gender by age"], "entropy", "rate", "detection")]:
        q = e[e.field.isin(fieldset) & (e.policy == policy) & (e.comparison == comparison)
              & (e.metric == metric)]
        fig, ax = plt.subplots(figsize=(11, max(5, len(q)*.28+2.5)))
        for i, fam in enumerate(MODELS):
            t = q[q.family == fam]
            yy = np.arange(len(t)) + (i-.5)*.32
            for j, (_, r) in enumerate(t.iterrows()):
                y = yy[j]
                if r.status == "undefined":
                    ax.text(.01, y, "undefined", color=COLORS[i], va="center", fontsize=8)
                else:
                    if r.status == "reported":
                        ax.hlines(y, r.low*100, r.high*100, color=COLORS[i], lw=2)
                    ax.scatter(r.estimate*100, y, s=44, edgecolors=COLORS[i],
                               facecolors=COLORS[i] if r.status == "reported" else "white", zorder=3)
            ax.scatter([], [], color=COLORS[i], label=NAMES[i])
        ax.set_yticks(np.arange(len(t)), [f"{r.level}  (n={r.denominator})" for _, r in t.iterrows()])
        ax.invert_yaxis()
        gap = comparison == "level_minus_rest"
        ax.set_xlim((-104,104) if gap else (-4,104))
        if gap:
            ax.axvline(0, color="#64748b", linestyle="--", lw=1)
        ax.set_xlabel("Percentage points" if gap else "Percent")
        ax.grid(axis="x", alpha=.22)
        ax.set_title(title, loc="left", fontsize=15, pad=17)
        fig.legend(loc="lower center", ncol=2, bbox_to_anchor=(.5,.067), frameon=False)
        fig.text(.5,.035,tag+"   •   n = denominator   •   Lines show 95% group bootstrap intervals   •   Open circles omit intervals",
                 ha="center", fontsize=9)
        fig.tight_layout(rect=(0,.15,1,1))
        fig.savefig(dest/(name+".png"), dpi=150)
        plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12,6), sharey=True)
    for ax, fam, title in zip(axes, MODELS, NAMES):
        t = sel[sel.family == fam]
        left = np.zeros(len(t))
        for col, label, color in zip(["tp","fn","deferred_positive"], ["Detected","Missed","Deferred"],
                                     ["#08776f","#b53b27","#b1b5d7"]):
            ax.barh(np.arange(len(t)), t[col], left=left, color=color, label=label)
            left += t[col].to_numpy()
        ax.set_yticks(np.arange(len(t)), t.level)
        ax.set_title(title)
        ax.set_xlabel("Positive profiles")
    axes[0].invert_yaxis()
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
    fig.suptitle(tag+"   •   Outcomes among positive profiles under entropy screening")
    fig.tight_layout(rect=(0,.08,1,1))
    fig.savefig(dest/"06_positive_outcomes.png", dpi=150)
    plt.close(fig)
