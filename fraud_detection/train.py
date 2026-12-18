"""End-to-end training: split -> cross-validate -> fit -> pick threshold on validation
-> select best model on validation -> final test report -> save artifacts."""
from __future__ import annotations

import json
import logging
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from . import __version__, plots
from .config import resolve
from .data import FEATURE_COLUMNS, TARGET, load, md5sum, split
from .evaluate import (
    business_cost,
    curve_points,
    metrics_at,
    ranking_metrics,
    threshold_for_cost,
    threshold_for_f1,
    threshold_for_recall,
)
from .models import MODEL_LABELS, AveragingEnsemble, build_model, enabled_models

log = logging.getLogger(__name__)


def _oof(pipe, X, y, cfg) -> tuple[np.ndarray, dict]:
    """Out-of-fold fraud probabilities: every dev row is scored by a model that never saw it.
    SMOTE runs inside each training fold only, because it is a step of the pipeline."""
    folds = list(StratifiedKFold(n_splits=cfg["cv"]["folds"], shuffle=True,
                                 random_state=cfg["seed"]).split(X, y))
    scores = cross_val_predict(pipe, X, y, cv=folds, method="predict_proba", n_jobs=1)[:, 1]
    return scores, _fold_stats(y, scores, folds)


def _fold_stats(y, scores, folds) -> dict:
    y = np.asarray(y)
    ap = [average_precision_score(y[te], scores[te]) for _, te in folds]
    auc = [roc_auc_score(y[te], scores[te]) for _, te in folds]
    return {"folds": len(folds), "pr_auc_mean": float(np.mean(ap)), "pr_auc_std": float(np.std(ap)),
            "roc_auc_mean": float(np.mean(auc)), "roc_auc_std": float(np.std(auc))}


def _summarize(name, cfg, s, oof, test, cv_stats, fit_seconds, predict_ms) -> dict:
    review_cost = cfg["cost"]["review_cost"]
    thr = {
        "alert": threshold_for_recall(s.y_dev, oof, cfg["threshold"]["target_recall"]),
        "high_risk": threshold_for_f1(s.y_dev, oof),
        "min_cost": threshold_for_cost(s.y_dev, oof, s.X_dev["Amount"], review_cost),
    }
    thr["high_risk"] = max(thr["high_risk"], thr["alert"])
    return {
        "label": MODEL_LABELS.get(name, name),
        "cv": cv_stats,
        "fit_seconds": fit_seconds,
        "predict_ms_per_1k": predict_ms,
        "thresholds": thr,
        "oof": ranking_metrics(s.y_dev, oof) | metrics_at(s.y_dev, oof, thr["alert"]),
        "test": ranking_metrics(s.y_test, test) | metrics_at(s.y_test, test, thr["alert"]),
        "test_high_risk": metrics_at(s.y_test, test, thr["high_risk"]),
        "test_min_cost": metrics_at(s.y_test, test, thr["min_cost"]),
        "test_default_0_5": metrics_at(s.y_test, test, 0.5),
        "test_cost": business_cost(s.y_test, test, s.X_test["Amount"], thr["alert"], review_cost),
        "test_cost_by_threshold": {
            k: business_cost(s.y_test, test, s.X_test["Amount"], v, review_cost) for k, v in thr.items()
        },
        "curves": curve_points(s.y_test, test),
    }


def train_all(cfg: dict, models: list[str] | None = None,
              df: pd.DataFrame | None = None, out_dir: Path | None = None) -> dict:
    out_dir = Path(out_dir) if out_dir else resolve(".")
    reports = out_dir / "reports"
    figures = reports / "figures"
    model_dir = out_dir / "models"
    for d in (reports, figures, model_dir):
        d.mkdir(parents=True, exist_ok=True)

    if df is None:
        df = load(cfg)
    s = split(df, cfg)
    log.info("Split: %s", s.summary())

    names = models or enabled_models(cfg)
    results, fitted, oof_scores, test_scores = {}, {}, {}, {}
    for name in names:
        log.info("=== %s ===", MODEL_LABELS.get(name, name))
        t0 = time.perf_counter()
        oof, cv_stats = _oof(build_model(name, cfg), s.X_dev, s.y_dev, cfg)
        cv_stats["seconds"] = round(time.perf_counter() - t0, 1)
        log.info("  %d-fold PR-AUC %.4f ± %.4f (%.0fs)", cv_stats["folds"], cv_stats["pr_auc_mean"],
                 cv_stats["pr_auc_std"], cv_stats["seconds"])

        pipe = build_model(name, cfg)
        t0 = time.perf_counter()
        pipe.fit(s.X_dev, s.y_dev)
        fit_seconds = round(time.perf_counter() - t0, 1)
        t0 = time.perf_counter()
        test = pipe.predict_proba(s.X_test)[:, 1]
        predict_ms = round(1e6 * (time.perf_counter() - t0) / len(s.X_test), 2)

        results[name] = _summarize(name, cfg, s, oof, test, cv_stats, fit_seconds, predict_ms)
        fitted[name], oof_scores[name], test_scores[name] = pipe, oof, test
        r = results[name]
        log.info("  OOF PR-AUC %.4f | test recall %.3f precision %.3f @ alert thr %.5f",
                 r["oof"]["pr_auc"], r["test"]["recall"], r["test"]["precision"], r["thresholds"]["alert"])

    ens = cfg.get("ensemble", {})
    members = [m for m in ens.get("members", []) if m in fitted]
    if ens.get("enabled") and len(members) >= 2:
        oof = np.mean([oof_scores[m] for m in members], axis=0)
        test = np.mean([test_scores[m] for m in members], axis=0)
        folds = list(StratifiedKFold(n_splits=cfg["cv"]["folds"], shuffle=True,
                                     random_state=cfg["seed"]).split(s.X_dev, s.y_dev))
        cv_stats = _fold_stats(s.y_dev, oof, folds)
        fit_s = round(sum(results[m]["fit_seconds"] for m in members), 1)
        ms = round(sum(results[m]["predict_ms_per_1k"] for m in members), 2)
        results["ensemble"] = _summarize("ensemble", cfg, s, oof, test, cv_stats, fit_s, ms)
        results["ensemble"]["members"] = members
        fitted["ensemble"] = AveragingEnsemble({m: fitted[m] for m in members})
        oof_scores["ensemble"], test_scores["ensemble"] = oof, test
        log.info("=== Ensemble %s: OOF PR-AUC %.4f", members, results["ensemble"]["oof"]["pr_auc"])

    # Selection uses out-of-fold PR-AUC on the dev set only; the test set never chooses anything.
    best = max(results, key=lambda n: results[n]["oof"]["pr_auc"])
    log.info("Best model on out-of-fold PR-AUC: %s", best)

    _save_model(cfg, fitted[best], best, results[best], s, model_dir, df)
    _save_reports(cfg, results, best, s, test_scores, reports)
    _save_figures(cfg, results, best, fitted[best], s, oof_scores, test_scores, figures)
    return {"best": best, "results": results}


def _save_model(cfg, pipe, name, entry, s, model_dir: Path, df):
    thr = entry["thresholds"]
    bundle = {
        "pipeline": pipe,
        "model_name": name,
        "label": MODEL_LABELS.get(name, name),
        "threshold": thr["alert"],
        "high_risk_threshold": thr["high_risk"],
        "thresholds": thr,
        "feature_columns": FEATURE_COLUMNS,
        "background": s.X_dev.sample(200, random_state=cfg["seed"]),
        "version": __version__,
    }
    path = model_dir / "fraud_model.joblib"
    joblib.dump(bundle, path, compress=3)

    raw = resolve(cfg["data"]["raw_path"])
    tr = cfg["threshold"]["target_recall"]
    card = {
        "model_name": name,
        "label": bundle["label"],
        "members": entry.get("members"),
        "version": __version__,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "threshold": thr["alert"],
        "high_risk_threshold": thr["high_risk"],
        "threshold_policy": {
            "alert": f"highest threshold with out-of-fold recall >= {tr:.0%}; alerts go to a review queue",
            "high_risk": "threshold with the best out-of-fold F1; candidates for blocking / calling the customer",
        },
        "all_thresholds": thr,
        "data": {
            "source": cfg["data"]["url"],
            "md5": md5sum(raw) if raw.exists() and len(df) > 100_000 else None,
            "rows": int(len(df)),
            "frauds": int(df[TARGET].sum()),
            "splits": s.summary(),
        },
        "input_features": FEATURE_COLUMNS,
        "model_features": list(pipe.named_steps["features"].get_feature_names_out()),
        "metrics": {
            "cross_validation": entry["cv"],
            "out_of_fold_at_alert": entry["oof"],
            "test_at_alert": entry["test"],
            "test_at_high_risk": entry["test_high_risk"],
            "test_cost": entry["test_cost"],
        },
        "environment": {"python": platform.python_version(), "scikit_learn": sklearn.__version__},
        "intended_use": "Ranking card transactions for fraud review. Not for automatic blocking without human "
                        "review; trained on 2 days of European card data from September 2013.",
    }
    path.with_name("model_card.json").write_text(json.dumps(card, indent=2))
    log.info("Saved %s and model_card.json", path)


def _pct(x):
    return f"{100 * x:.1f}%"


def _save_reports(cfg, results, best, s, test_scores, reports: Path):
    slim = {n: {k: v for k, v in r.items() if k != "curves"} for n, r in results.items()}
    (reports / "metrics.json").write_text(json.dumps({"best_model": best, "models": slim}, indent=2))
    (reports / "curves.json").write_text(json.dumps({n: r["curves"] for n, r in results.items()}))

    # Test-set scores for every model: the dashboard's threshold explorer reads this.
    preds = pd.DataFrame({"Class": s.y_test.to_numpy(), "Amount": s.X_test["Amount"].to_numpy().round(2)})
    for n, sc in test_scores.items():
        preds[f"score_{n}"] = np.round(sc, 7)
    preds.to_csv(reports / "test_predictions.csv", index=False)

    # Small labelled demo set from the test split (all frauds + random legit rows) for the
    # dashboard, the API examples and the stream simulator. Never used for training.
    demo = pd.concat([
        s.X_test[s.y_test == 1],
        s.X_test[s.y_test == 0].sample(min(1900, int((s.y_test == 0).sum())), random_state=cfg["seed"]),
    ])
    demo = demo.assign(Class=s.y_test.loc[demo.index]).sample(frac=1, random_state=cfg["seed"])
    demo_dir = reports.parent / "data" / "sample"
    demo_dir.mkdir(parents=True, exist_ok=True)
    demo.to_csv(demo_dir / "demo_transactions.csv", index=False)

    tr = cfg["threshold"]["target_recall"]
    folds = cfg["cv"]["folds"]
    n_test = int(s.y_test.sum())
    lines = [
        "# Model comparison",
        "",
        f"Data: {len(s.y_dev):,} development rows ({int(s.y_dev.sum())} frauds) and {len(s.y_test):,} held-out "
        f"test rows ({n_test} frauds). Models are compared with {folds}-fold out-of-fold (OOF) predictions on the "
        f"development set; SMOTE runs inside each training fold only. Each model's **alert threshold** is the "
        f"highest one that keeps OOF recall >= {tr:.0%}. Final models are refit on all development rows and "
        "scored **once** on the test set.",
        "",
        "## Ranking quality",
        "",
        f"| Model | {folds}-fold PR-AUC | OOF PR-AUC | Test PR-AUC | Test ROC-AUC | Fit (s) |",
        "|---|---|---|---|---|---|",
    ]
    order = sorted(results, key=lambda n: -results[n]["oof"]["pr_auc"])
    for n in order:
        r, cv, t = results[n], results[n]["cv"], results[n]["test"]
        star = " **(selected)**" if n == best else ""
        lines.append(f"| {r['label']}{star} | {cv['pr_auc_mean']:.3f} ± {cv['pr_auc_std']:.3f} | "
                     f"{r['oof']['pr_auc']:.3f} | {t['pr_auc']:.3f} | {t['roc_auc']:.4f} | {r['fit_seconds']} |")
    lines += [
        "",
        f"## Alert threshold (recall >= {tr:.0%} on OOF), test set",
        "",
        "| Model | Threshold | Recall | Precision | Frauds caught | False alerts | Alerts per 10k tx |",
        "|---|---|---|---|---|---|---|",
    ]
    for n in order:
        t = results[n]["test"]
        lines.append(f"| {results[n]['label']} | {t['threshold']:.5f} | {_pct(t['recall'])} | {_pct(t['precision'])} "
                     f"| {t['tp']} / {n_test} | {t['fp']:,} | {t['alerts_per_10k']:.0f} |")
    lines += [
        "",
        "## High-risk threshold (best OOF F1), test set",
        "",
        "| Model | Threshold | Recall | Precision | F1 | Frauds caught | False alerts |",
        "|---|---|---|---|---|---|---|",
    ]
    for n in order:
        t = results[n]["test_high_risk"]
        lines.append(f"| {results[n]['label']} | {t['threshold']:.4f} | {_pct(t['recall'])} | {_pct(t['precision'])} "
                     f"| {t['f1']:.3f} | {t['tp']} / {n_test} | {t['fp']:,} |")
    b = results[best]
    c = b["test_cost"]
    lines += [
        "",
        f"## Selected model: {b['label']}",
        "",
        f"Net savings = fraud amount caught - {cfg['cost']['review_cost']:g} review cost per alert "
        f"(fraud in the test set: {c['cost_without_model']:,.2f}).",
        "",
        "| Operating point | Threshold | Recall | Precision | Frauds caught | False alerts | Net savings |",
        "|---|---|---|---|---|---|---|",
    ]
    costs = b["test_cost_by_threshold"]
    for label, m, key in [(f"Alert / review queue (OOF recall >= {tr:.0%})", b["test"], "alert"),
                          ("High risk (best OOF F1)", b["test_high_risk"], "high_risk"),
                          ("Minimum cost on OOF", b["test_min_cost"], "min_cost"),
                          ("Naive 0.5", b["test_default_0_5"], None)]:
        sv = f"{costs[key]['savings']:,.0f}" if key else "–"
        lines.append(f"| {label} | {m['threshold']:.5f} | {_pct(m['recall'])} | {_pct(m['precision'])} | "
                     f"{m['tp']} / {n_test} | {m['fp']:,} | {sv} |")
    lines += [
        "",
        "Frauds in this dataset are small (mean ~120), so reviewing every alert at the 94%-recall threshold "
        "costs more than it recovers; the minimum-cost threshold is the money-optimal policy, the alert "
        "threshold is the recall-first policy.",
        "",
        "![PR curves](figures/pr_curves.png)",
        "",
        "![Confusion matrices](figures/confusion_matrix.png)",
    ]
    (reports / "model_comparison.md").write_text("\n".join(lines) + "\n")


def _save_figures(cfg, results, best, pipe, s, oof_scores, test_scores, figures: Path):
    b = results[best]
    plots.pr_curves(s.y_test, test_scores, figures / "pr_curves.png", {n: results[n]["test"] for n in results})
    plots.roc_curves(s.y_test, test_scores, figures / "roc_curves.png")
    plots.confusion_pair(b["test"], b["test_high_risk"], b["label"], figures / "confusion_matrix.png")
    plots.threshold_tradeoff(s.y_dev, oof_scores[best], b["thresholds"], figures / "threshold_tradeoff.png",
                             "Precision and recall vs threshold (out-of-fold, dev set)")
    plots.cost_curve(s.y_test, test_scores[best], s.X_test["Amount"], cfg["cost"]["review_cost"],
                     b["thresholds"]["alert"], figures / "cost_curve.png")
    try:
        from .explain import Explainer

        ex = Explainer(pipe, s.X_dev.sample(200, random_state=cfg["seed"]))
        if ex.available:
            # all test frauds plus a random sample of legit rows, so fraud patterns are visible
            frauds = s.X_test[s.y_test == 1]
            legit = s.X_test[s.y_test == 0].sample(min(400, int((s.y_test == 0).sum())), random_state=cfg["seed"])
            sample = pd.concat([frauds, legit])
            sv = ex.shap_values(sample)
            Z = ex.pre.transform(sample)
            plots.shap_importance(sv, ex.names, figures / "shap_importance.png")
            plots.shap_beeswarm(sv, Z, ex.names, figures / "shap_beeswarm.png")
    except Exception as e:  # explanations are a nice-to-have; never fail training on them
        log.warning("SHAP figures skipped: %s", e)
