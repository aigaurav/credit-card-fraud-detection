"""Report figures written to reports/figures/."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_curve  # noqa: E402

from .evaluate import business_cost  # noqa: E402
from .models import MODEL_LABELS  # noqa: E402

PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#6250d6"]  # validated categorical order
plt.rcParams.update({
    "figure.dpi": 120, "savefig.bbox": "tight", "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25, "font.size": 10,
})


def _save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def pr_curves(y, scores_by_model: dict, path: Path, marks: dict | None = None):
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for i, (name, s) in enumerate(scores_by_model.items()):
        p, r, _ = precision_recall_curve(y, s)
        ap = average_precision_score(y, s)
        color = PALETTE[i % len(PALETTE)]
        ax.plot(r, p, color=color, lw=1.8, label=f"{MODEL_LABELS.get(name, name)} (AP {ap:.3f})")
        if marks and name in marks:
            m = marks[name]
            ax.scatter([m["recall"]], [m["precision"]], color=color, s=40, zorder=5, edgecolor="white")
    ax.axhline(np.mean(y), color="grey", ls=":", lw=1, label=f"Chance ({np.mean(y):.4f})")
    ax.set(xlabel="Recall (share of frauds caught)", ylabel="Precision (share of alerts that are fraud)",
           title="Precision-recall on the test set", xlim=(0, 1.01), ylim=(0, 1.02))
    ax.legend(loc="lower left", fontsize=8, frameon=False)
    _save(fig, path)


def roc_curves(y, scores_by_model: dict, path: Path):
    from sklearn.metrics import roc_auc_score

    fig, ax = plt.subplots(figsize=(6.5, 5))
    for i, (name, s) in enumerate(scores_by_model.items()):
        fpr, tpr, _ = roc_curve(y, s)
        ax.plot(fpr, tpr, color=PALETTE[i % len(PALETTE)], lw=1.8,
                label=f"{MODEL_LABELS.get(name, name)} (AUC {roc_auc_score(y, s):.3f})")
    ax.plot([0, 1], [0, 1], color="grey", ls=":", lw=1)
    ax.set(xscale="log", xlim=(1e-5, 1), ylim=(0, 1.02), xlabel="False positive rate (log scale)",
           ylabel="True positive rate (recall)", title="ROC on the test set")
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    _save(fig, path)


def _confusion_ax(ax, m: dict, title: str):
    cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    ax.imshow(np.log1p(cm), cmap="Blues")
    ax.grid(False)
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, f"{v:,}", ha="center", va="center", fontsize=13,
                color="white" if np.log1p(v) > np.log1p(cm).max() * 0.6 else "#1b1b1b")
    ax.set_xticks([0, 1], ["Legit", "Fraud"])
    ax.set_yticks([0, 1], ["Legit", "Fraud"])
    ax.set(xlabel="Predicted", ylabel="Actual", title=title)


def confusion_pair(alert: dict, high: dict, label: str, path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.8))
    _confusion_ax(axes[0], alert, f"Alert threshold {alert['threshold']:.5f}\n"
                                  f"recall {alert['recall']:.1%}, precision {alert['precision']:.1%}")
    _confusion_ax(axes[1], high, f"High-risk threshold {high['threshold']:.4f}\n"
                                 f"recall {high['recall']:.1%}, precision {high['precision']:.1%}")
    fig.suptitle(f"{label}: test set", y=1.03)
    _save(fig, path)


def threshold_tradeoff(y, scores, thresholds: dict, path: Path, title: str):
    p, r, t = precision_recall_curve(y, scores)
    fig, ax = plt.subplots(figsize=(6.8, 4))
    ax.plot(t, r[:-1], color=PALETTE[0], lw=1.8, label="Recall")
    ax.plot(t, p[:-1], color=PALETTE[1], lw=1.8, label="Precision")
    ax.axvline(thresholds["alert"], color="#1b1b1b", ls="--", lw=1, label=f"Alert {thresholds['alert']:.5f}")
    ax.axvline(thresholds["high_risk"], color="#1b1b1b", ls=":", lw=1.2,
               label=f"High risk {thresholds['high_risk']:.3f}")
    ax.set(xscale="log", xlim=(max(1e-5, float(np.min(t[t > 0])) if np.any(t > 0) else 1e-5), 1),
           xlabel="Decision threshold on fraud probability (log scale)", ylabel="Score", title=title, ylim=(0, 1.02))
    ax.legend(frameon=False, fontsize=8)
    _save(fig, path)


def cost_curve(y, scores, amounts, review_cost: float, chosen: float, path: Path):
    ts = np.logspace(-5, 0, 200)
    costs = np.array([business_cost(y, scores, amounts, t, review_cost)["total_cost"] for t in ts])
    no_model = float(np.asarray(amounts)[np.asarray(y) == 1].sum())
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(ts, costs, color=PALETTE[2], lw=1.8, label="Fraud lost + review cost")
    ax.axhline(no_model, color="grey", ls=":", lw=1, label=f"No model (all fraud lost): {no_model:,.0f}")
    ax.axvline(chosen, color="#1b1b1b", ls="--", lw=1, label=f"Chosen threshold {chosen:.3f}")
    ax.set(xscale="log", xlabel="Decision threshold (log scale)", ylabel="Cost on test set (currency units)",
           title=f"Business cost vs threshold (review = {review_cost:g} per alert)")
    ax.legend(frameon=False, fontsize=8)
    _save(fig, path)


def shap_importance(shap_values: np.ndarray, names: list[str], path: Path, top: int = 15):
    imp = np.abs(shap_values).mean(axis=0)
    order = np.argsort(imp)[-top:]
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.barh([names[i] for i in order], imp[order], color=PALETTE[0])
    ax.set(xlabel="Mean |SHAP value|", title="Global feature importance (SHAP)")
    _save(fig, path)


def shap_beeswarm(shap_values: np.ndarray, Z: np.ndarray, names: list[str], path: Path, top: int = 15):
    import shap

    shap.summary_plot(shap_values, Z, feature_names=names, max_display=top, show=False, plot_size=(7, 6))
    fig = plt.gcf()
    fig.suptitle("SHAP: how each feature pushes towards fraud", y=1.0)
    _save(fig, path)
