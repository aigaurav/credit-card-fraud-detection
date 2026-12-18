"""Metrics, threshold selection and business cost for imbalanced binary classification."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def threshold_for_recall(y_true, scores, target_recall: float) -> float:
    """Highest threshold whose recall is still >= target_recall.

    Precision usually rises with the threshold, so the highest threshold that keeps the
    recall target is the best precision among the thresholds that meet it."""
    y_true = np.asarray(y_true)
    scores = np.asarray(scores, dtype=float)
    pos = np.sort(scores[y_true == 1])[::-1]
    if len(pos) == 0:
        return 0.5
    k = int(np.ceil(target_recall * len(pos)))  # frauds that must be caught
    k = min(max(k, 1), len(pos))
    return float(pos[k - 1])


def threshold_for_f1(y_true, scores) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    return float(thresholds[np.argmax(f1[:-1])])


def business_cost(y_true, scores, amounts, threshold: float, review_cost: float) -> dict:
    """Missed frauds lose their amount; every alert (true or false) costs one review."""
    y_true = np.asarray(y_true)
    amounts = np.asarray(amounts, dtype=float)
    pred = np.asarray(scores) >= threshold
    missed = (y_true == 1) & ~pred
    caught = (y_true == 1) & pred
    fraud_loss = float(amounts[missed].sum())
    review = float(pred.sum() * review_cost)
    no_model_loss = float(amounts[y_true == 1].sum())
    return {
        "fraud_loss": round(fraud_loss, 2),
        "review_cost": round(review, 2),
        "total_cost": round(fraud_loss + review, 2),
        "fraud_amount_caught": round(float(amounts[caught].sum()), 2),
        "cost_without_model": round(no_model_loss, 2),
        "savings": round(no_model_loss - fraud_loss - review, 2),
    }


def threshold_for_cost(y_true, scores, amounts, review_cost: float) -> float:
    candidates = np.unique(np.quantile(scores, np.linspace(0.90, 1.0, 400)))
    candidates = np.concatenate([candidates, np.unique(np.asarray(scores)[np.asarray(y_true) == 1])])
    costs = [business_cost(y_true, scores, amounts, t, review_cost)["total_cost"] for t in candidates]
    return float(candidates[int(np.argmin(costs))])


def metrics_at(y_true, scores, threshold: float) -> dict:
    y_true = np.asarray(y_true)
    pred = (np.asarray(scores) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "false_positive_rate": float(fp / max(fp + tn, 1)),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
        "alerts_per_10k": float(10_000 * (tp + fp) / len(y_true)),
    }


def ranking_metrics(y_true, scores) -> dict:
    return {
        "pr_auc": float(average_precision_score(y_true, scores)),
        "roc_auc": float(roc_auc_score(y_true, scores)),
    }


def curve_points(y_true, scores, n: int = 200) -> dict:
    """Down-sampled PR and ROC curves, small enough to store in JSON for the dashboard."""
    from sklearn.metrics import roc_curve

    p, r, _ = precision_recall_curve(y_true, scores)
    fpr, tpr, _ = roc_curve(y_true, scores)
    ip = np.linspace(0, len(p) - 1, min(n, len(p))).astype(int)
    ir = np.linspace(0, len(fpr) - 1, min(n, len(fpr))).astype(int)
    return {
        "pr": {"precision": p[ip].round(5).tolist(), "recall": r[ip].round(5).tolist()},
        "roc": {"fpr": fpr[ir].round(5).tolist(), "tpr": tpr[ir].round(5).tolist()},
    }
