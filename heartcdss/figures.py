"""Recomputed counterparts of the manuscript figures (outputs/figures/*.png)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

from .models import LABELS, ORDER  # noqa: E402

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e4e4e4"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "savefig.dpi": 220, "savefig.bbox": "tight",
})


def _save(fig, run, name):
    d = run.out / "figures"
    d.mkdir(exist_ok=True)
    fig.savefig(d / f"{name}.png")
    plt.close(fig)


def cv_violin(run):
    f = pd.read_csv(run.out / "tables" / "cv_folds_all_seeds.csv")
    order = f.groupby("model").accuracy.mean().sort_values(ascending=False).index
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    data = [f[f.model == k].accuracy.values * 100 for k in order]
    vp = ax.violinplot(data, showmedians=True, widths=0.8)
    for b in vp["bodies"]:
        b.set_facecolor(BLUE), b.set_edgecolor(BLUE), b.set_alpha(0.35)
    for k in ("cmedians", "cmins", "cmaxes", "cbars"):
        vp[k].set_color(BLUE), vp[k].set_linewidth(1.2)
    ax.set_xticks(range(1, len(order) + 1), [LABELS[k] for k in order], rotation=30, ha="right")
    ax.set_ylabel("Accuracy per fold (%)")
    ax.set_title(f"Stratified 5-fold CV on the training set, {f.seed.nunique()} seeds x 5 folds", loc="left",
                 fontsize=9, color=INK)
    _save(fig, run, "fig_cv_accuracy_violin")


def model_comparison(run):
    t = pd.read_csv(run.out / "tables" / "table3_model_comparison_cv.csv").set_index("model").loc[ORDER]
    metrics = [("accuracy", "Accuracy", BLUE), ("precision", "Precision", ORANGE), ("f1", "F1-score", AQUA),
               ("roc_auc", "AUC-ROC", YELLOW)]
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    x, w = np.arange(len(t)), 0.2
    for i, (m, lab, c) in enumerate(metrics):
        ax.bar(x + (i - 1.5) * w, t[f"{m}_mean"] * 100, w * 0.9, yerr=t[f"{m}_sd"] * 100, color=c, label=lab,
               error_kw=dict(ecolor=MUTED, elinewidth=0.7, capsize=1.5))
    ax.set_xticks(x, [LABELS[k] for k in t.index], rotation=30, ha="right")
    ax.set_ylim(40, 105)
    ax.set_ylabel("Mean over 5 folds (%), +/- SD")
    ax.legend(ncol=4, loc="upper right", fontsize=8)
    _save(fig, run, "fig_model_comparison")


def auc_comparison(run):
    t = pd.read_csv(run.out / "tables" / "table3_model_comparison_cv.csv").sort_values("roc_auc_mean")
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    ax.barh(t.label, t.roc_auc_mean, xerr=t.roc_auc_sd, color=BLUE, height=0.6,
            error_kw=dict(ecolor=MUTED, elinewidth=0.7, capsize=2))
    for thr, lab in [(0.90, "0.90 good"), (0.95, "0.95 excellent")]:
        ax.axvline(thr, color=MUTED, lw=0.9, ls="--")
        ax.text(thr, len(t) - 0.4, lab, fontsize=7, color=MUTED, ha="center")
    for i, v in enumerate(t.roc_auc_mean):
        ax.text(0.505, i, f"{v:.3f}", va="center", fontsize=7.5, color="white")
    ax.set_xlim(0.5, 1.0)
    ax.set_xlabel("AUC-ROC, mean +/- SD over 5 folds")
    ax.grid(axis="y", visible=False)
    _save(fig, run, "fig_auc_comparison")


def roc_final(run):
    fpr, tpr, _ = roc_curve(run.y_te, run.test_scores)
    F = run.R["final"]
    fig, ax = plt.subplots(figsize=(3.8, 3.6))
    ax.plot([0, 1], [0, 1], color=MUTED, lw=0.9, ls="--")
    ax.plot(fpr, tpr, color=BLUE, lw=2, label=f"SVM (RBF), AUC = {F['auc']:.3f}")
    m = F["metrics"]
    ax.plot(1 - m["specificity"], m["recall"], "o", ms=8, color=ORANGE, mec="white", mew=1.5,
            label=f"threshold {F['threshold']}")
    ax.set_xlabel("False-positive rate (1 - specificity)")
    ax.set_ylabel("True-positive rate (sensitivity)")
    ax.set_aspect("equal")
    ax.legend(loc="lower right", fontsize=8)
    ax.set_title(f"Independent test set (n = {F['n_test']})", loc="left", fontsize=9, color=INK)
    _save(fig, run, "fig_roc_final")


def confusion_matrix(run):
    cm = run.R["final"]["confusion"]
    M = np.array([[cm["TN"], cm["FP"]], [cm["FN"], cm["TP"]]])
    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    ax.imshow(M, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#eaf2fd", "#1757ac"]))
    names = [["TN", "FP"], ["FN", "TP"]]
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{names[i][j]}\n{M[i, j]}", ha="center", va="center", fontsize=11,
                    color="white" if M[i, j] > M.max() / 2 else INK)
    ax.set_xticks([0, 1], ["No disease", "Disease"])
    ax.set_yticks([0, 1], ["No disease", "Disease"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.grid(False)
    _save(fig, run, "fig_confusion_matrix")


def feature_importance(run):
    t = pd.read_csv(run.out / "tables" / "table8_permutation_importance.csv").head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(5.0, 3.4))
    ax.barh(t.feature, t.importance_mean, xerr=t.importance_sd, color=BLUE, height=0.6,
            error_kw=dict(ecolor=MUTED, elinewidth=0.7, capsize=2))
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.set_xlabel("Decrease in test-set AUC-ROC when shuffled (mean +/- SD)")
    ax.grid(axis="y", visible=False)
    _save(fig, run, "fig_feature_importance")


def cumulative(run):
    t = pd.read_csv(run.out / "tables" / "table8_permutation_importance.csv").head(10)
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    x = np.arange(len(t))
    ax.bar(x, t.share_of_positive * 100, color=BLUE, width=0.6, label="Individual share")
    ax.plot(x, t.cumulative_share * 100, color=ORANGE, lw=2, marker="o", ms=5, label="Cumulative share")
    ax.axhline(80, color=MUTED, lw=0.9, ls="--")
    ax.text(len(t) - 0.6, 81.5, "80%", fontsize=7.5, color=MUTED, ha="right")
    ax.set_xticks(x, t.feature, rotation=30, ha="right")
    ax.set_ylabel("Share of positive importance (%)")
    ax.set_ylim(0, 105)
    ax.legend(loc="center right", fontsize=8)
    _save(fig, run, "fig_cumulative_importance")


def feature_distribution(run):
    X, y = run.X, run.y
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    ca = pd.crosstab(X["ca"], y, normalize="columns") * 100
    w = 0.38
    axes[0].bar(ca.index - w / 2, ca[0], w * 0.95, color=BLUE, label="No disease")
    axes[0].bar(ca.index + w / 2, ca[1], w * 0.95, color=ORANGE, label="With disease")
    axes[0].set_xticks(ca.index)
    axes[0].set_xlabel("ca (major vessels coloured)")
    axes[0].set_ylabel("Patients within class (%)")
    axes[0].legend(fontsize=8)
    bins = np.arange(0, 6.6, 0.4)
    for cls, c, lab in [(0, BLUE, "No disease"), (1, ORANGE, "With disease")]:
        v = X.loc[y == cls, "oldpeak"]
        axes[1].hist(v, bins=bins, color=c, alpha=0.55, label=f"{lab} (median {v.median():.1f})",
                     weights=np.full(v.size, 100 / v.size), edgecolor="white", linewidth=0.5)
    axes[1].set_xlabel("oldpeak (ST depression, mm)")
    axes[1].set_ylabel("Patients within class (%)")
    axes[1].legend(fontsize=8)
    _save(fig, run, "fig_feature_distribution")


def make_all(run):
    for fn in (cv_violin, model_comparison, auc_comparison, roc_final, confusion_matrix, feature_importance,
               cumulative, feature_distribution):
        fn(run)
    run.log("11 figures written")
