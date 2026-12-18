"""Interactive dashboard: model comparison, threshold explorer, live scoring with SHAP.

    streamlit run dashboard/app.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fraud_detection.evaluate import business_cost, metrics_at  # noqa: E402

# Validated categorical order (blue, orange, aqua, yellow, magenta, violet)
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#6250d6"]
LEGIT, FRAUD = SERIES[0], SERIES[1]
MUTED = "#8a8985"

st.set_page_config(page_title="Card Fraud Detection", page_icon="🛡️", layout="wide")

REPORTS = ROOT / "reports"
MODEL = ROOT / "models" / "fraud_model.joblib"


def _layout(fig: go.Figure, **kw) -> go.Figure:
    base = dict(template="plotly_white", margin=dict(l=10, r=10, t=40, b=10), height=380,
                legend=dict(orientation="h", y=-0.2, font=dict(size=11)), hovermode="closest")
    fig.update_layout(**(base | kw))
    fig.update_xaxes(gridcolor="rgba(128,128,128,0.15)", zeroline=False)
    fig.update_yaxes(gridcolor="rgba(128,128,128,0.15)", zeroline=False)
    return fig


@st.cache_data
def load_reports():
    metrics = json.loads((REPORTS / "metrics.json").read_text())
    curves = json.loads((REPORTS / "curves.json").read_text())
    preds = pd.read_csv(REPORTS / "test_predictions.csv")
    return metrics, curves, preds


@st.cache_data
def load_demo():
    return pd.read_csv(ROOT / "data" / "sample" / "demo_transactions.csv")


@st.cache_resource
def load_model():
    from fraud_detection.predict import FraudModel

    return FraudModel(MODEL)


if not (REPORTS / "metrics.json").exists() or not MODEL.exists():
    st.error("No trained model found. Run `python main.py download` then `python main.py train`.")
    st.stop()

metrics, curves, preds = load_reports()
models = metrics["models"]
best = metrics["best_model"]
b = models[best]

st.title("🛡️ Credit Card Fraud Detection")
st.caption(
    "284,807 European card transactions (Sept 2013), 492 frauds (0.17%). "
    f"Served model: **{b['label']}**. All numbers are on the held-out test set "
    f"({int(preds.Class.sum())} frauds in {len(preds):,} transactions)."
)

t, h = b["test"], b["test_high_risk"]
k = st.columns(6)
k[0].metric("Alert recall", f"{t['recall']:.1%}", help=f"Frauds sent to review (threshold {t['threshold']:.5f})")
k[1].metric("Alert precision", f"{t['precision']:.1%}", help="Share of review alerts that are real fraud")
k[2].metric("High-risk recall", f"{h['recall']:.1%}", help=f"Frauds above the high-risk threshold {h['threshold']:.3f}")
k[3].metric("High-risk precision", f"{h['precision']:.1%}", help="Share of high-risk flags that are real fraud")
k[4].metric("PR-AUC", f"{t['pr_auc']:.3f}", help=f"ROC-AUC {t['roc_auc']:.4f}")
mc = b.get("test_cost_by_threshold", {}).get("min_cost", b["test_cost"])
k[5].metric("Best net savings", f"{mc['savings']:,.0f}",
            help="Fraud amount caught minus review cost (5 per alert) at the minimum-cost threshold, test set")

tab_cmp, tab_thr, tab_score, tab_batch = st.tabs(
    ["📊 Model comparison", "🎚️ Threshold explorer", "🔍 Score a transaction", "📁 Batch scoring"]
)

# ---------------------------------------------------------------- comparison
with tab_cmp:
    rows = []
    for n, r in sorted(models.items(), key=lambda kv: -kv[1]["oof"]["pr_auc"]):
        t = r["test"]
        rows.append({
            "Model": r["label"] + (" ✅" if n == best else ""),
            "5-fold PR-AUC": f"{r['cv']['pr_auc_mean']:.3f} ± {r['cv']['pr_auc_std']:.3f}",
            "OOF PR-AUC": round(r["oof"]["pr_auc"], 4),
            "Test PR-AUC": round(t["pr_auc"], 4),
            "Test ROC-AUC": round(t["roc_auc"], 4),
            "Alert thr": round(t["threshold"], 5),
            "Alert recall": f"{t['recall']:.1%}",
            "Alert precision": f"{t['precision']:.1%}",
            "High-risk recall": f"{r['test_high_risk']['recall']:.1%}",
            "High-risk precision": f"{r['test_high_risk']['precision']:.1%}",
            "Fit time (s)": r["fit_seconds"],
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.caption("Models are compared with 5-fold out-of-fold (OOF) predictions on the 80% development set; "
               "the best OOF PR-AUC is served. Alert threshold = highest one keeping OOF recall ≥ 94% "
               "(review queue); high-risk threshold = best OOF F1. Test columns are on the untouched 20% test set.")

    c1, c2 = st.columns(2)
    order = list(models)
    fig = go.Figure()
    for i, n in enumerate(order):
        cv = curves[n]["pr"]
        fig.add_trace(go.Scatter(x=cv["recall"], y=cv["precision"], mode="lines", name=models[n]["label"],
                                 line=dict(width=2, color=SERIES[i % len(SERIES)]),
                                 hovertemplate="recall %{x:.3f}<br>precision %{y:.3f}<extra>%{fullData.name}</extra>"))
    c1.plotly_chart(_layout(fig, title="Precision-recall curve", xaxis_title="Recall",
                            yaxis_title="Precision"), use_container_width=True)
    fig = go.Figure()
    for i, n in enumerate(order):
        cv = curves[n]["roc"]
        fig.add_trace(go.Scatter(x=cv["fpr"], y=cv["tpr"], mode="lines", name=models[n]["label"],
                                 line=dict(width=2, color=SERIES[i % len(SERIES)]),
                                 hovertemplate="FPR %{x:.5f}<br>TPR %{y:.3f}<extra>%{fullData.name}</extra>"))
    fig.update_xaxes(type="log", range=[-5, 0])
    c2.plotly_chart(_layout(fig, title="ROC curve (log FPR)", xaxis_title="False positive rate",
                            yaxis_title="True positive rate"), use_container_width=True)

    figs = ROOT / "reports" / "figures"
    if (figs / "shap_beeswarm.png").exists():
        st.subheader("What drives the model (SHAP)")
        c1, c2 = st.columns(2)
        c1.image(str(figs / "shap_importance.png"))
        c2.image(str(figs / "shap_beeswarm.png"))

# ---------------------------------------------------------------- threshold
with tab_thr:
    st.markdown("Move the threshold to trade missed frauds against false alarms. "
                "Each alert costs a manual review; each missed fraud loses its amount.")
    c1, c2, c3 = st.columns([2, 2, 1])
    choice = c1.selectbox("Model", order, index=order.index(best), format_func=lambda n: models[n]["label"])
    scores = preds[f"score_{choice}"].to_numpy()
    served = models[choice]["thresholds"]["alert"]
    log_thr = c2.slider("Threshold (log10)", -5.0, 0.0, float(np.log10(max(served, 1e-5))), 0.01,
                        help=f"Served threshold for this model: {served:.4f}")
    thr = 10 ** log_thr
    review = c3.number_input("Review cost / alert", 0.0, 100.0, 5.0, 1.0)

    m = metrics_at(preds.Class, scores, thr)
    c = business_cost(preds.Class, scores, preds.Amount, thr, review)
    k = st.columns(6)
    k[0].metric("Threshold", f"{thr:.4f}")
    k[1].metric("Recall", f"{m['recall']:.1%}")
    k[2].metric("Precision", f"{m['precision']:.1%}")
    k[3].metric("Alerts", f"{m['tp'] + m['fp']:,}")
    k[4].metric("Missed frauds", m["fn"])
    k[5].metric("Net savings", f"{c['savings']:,.0f}")

    ts = np.logspace(-5, 0, 120)
    curve = pd.DataFrame([metrics_at(preds.Class, scores, t) | {
        "cost": business_cost(preds.Class, scores, preds.Amount, t, review)["total_cost"]} for t in ts])
    c1, c2 = st.columns(2)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ts, y=curve.recall, name="Recall", line=dict(color=SERIES[0], width=2)))
    fig.add_trace(go.Scatter(x=ts, y=curve.precision, name="Precision", line=dict(color=SERIES[1], width=2)))
    fig.add_vline(x=thr, line=dict(color=MUTED, dash="dash", width=1))
    fig.update_xaxes(type="log")
    fig.update_layout(hovermode="x unified")
    c1.plotly_chart(_layout(fig, title="Recall and precision vs threshold", xaxis_title="Threshold",
                            yaxis_title="Share"), use_container_width=True)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ts, y=curve.cost, name="Fraud lost + review cost",
                             line=dict(color=SERIES[2], width=2)))
    fig.add_hline(y=c["cost_without_model"], line=dict(color=MUTED, dash="dot", width=1),
                  annotation_text="No model", annotation_position="top left")
    fig.add_vline(x=thr, line=dict(color=MUTED, dash="dash", width=1))
    fig.update_xaxes(type="log")
    fig.update_layout(hovermode="x unified")
    c2.plotly_chart(_layout(fig, title="Total cost vs threshold", xaxis_title="Threshold",
                            yaxis_title="Cost"), use_container_width=True)

    cm = pd.DataFrame([[m["tn"], m["fp"]], [m["fn"], m["tp"]]],
                      index=["Actual legit", "Actual fraud"], columns=["Predicted legit", "Predicted fraud"])
    st.write("Confusion matrix at this threshold")
    st.dataframe(cm, use_container_width=False)

# ---------------------------------------------------------------- single
with tab_score:
    demo = load_demo()
    model = load_model()
    c1, c2 = st.columns([1, 2])
    kind = c1.radio("Pick a demo transaction", ["Fraud", "Legitimate", "Any"], horizontal=True)
    pool = demo if kind == "Any" else demo[demo.Class == (1 if kind == "Fraud" else 0)]
    idx = c1.number_input(f"Row (0–{len(pool) - 1})", 0, len(pool) - 1, 0)
    row = pool.iloc[int(idx)]
    tx = row.drop("Class").to_dict()
    amount = c1.number_input("Amount (editable)", 0.0, 50_000.0, float(tx["Amount"]), 1.0)
    hour = c1.slider("Hour of day (editable)", 0.0, 23.99, float((tx["Time"] % 86400) / 3600), 0.25)
    tx["Amount"] = amount
    tx["Time"] = hour * 3600

    res = model.explain(tx, top_k=10)
    p = res["fraud_probability"]
    verdict = {"high": "🚨 HIGH RISK: likely fraud", "medium": "⚠️ ALERT: send to review",
               "low": "✅ Looks legitimate"}[res["risk_level"]]
    c1.markdown(f"### {verdict}")
    c1.metric("Fraud probability", f"{p:.5f}",
              help=f"Alert threshold {res['threshold']:.5f}, high-risk threshold {res['high_risk_threshold']:.4f}")
    c1.caption(f"Risk level: **{res['risk_level']}** · actual label: "
               f"**{'fraud' if row.Class == 1 else 'legitimate'}**")

    if res.get("explanation"):
        ex = pd.DataFrame(res["explanation"]).iloc[::-1]
        fig = go.Figure(go.Bar(
            x=ex.contribution, y=ex.feature, orientation="h",
            marker=dict(color=[FRAUD if v > 0 else LEGIT for v in ex.contribution]),
            customdata=ex.value, hovertemplate="%{y} = %{customdata}<br>SHAP %{x:.4f}<extra></extra>",
        ))
        c2.plotly_chart(_layout(fig, title="Why? Top SHAP contributions (orange pushes towards fraud)",
                                xaxis_title="Contribution to fraud probability", showlegend=False, height=420),
                        use_container_width=True)
    else:
        c2.info(res.get("note", "No explanation available"))
    with st.expander("Raw transaction fields"):
        st.dataframe(pd.DataFrame([tx]), hide_index=True)

# ---------------------------------------------------------------- batch
with tab_batch:
    st.markdown("Upload a CSV with columns `Time, V1…V28, Amount` (an optional `Class` column is used "
                "to report accuracy). Leave empty to score the bundled demo file.")
    up = st.file_uploader("Transactions CSV", type="csv")
    df = pd.read_csv(up) if up else load_demo()
    model = load_model()
    try:
        out = pd.concat([df.reset_index(drop=True), pd.DataFrame(model.predict(df.to_dict("records")))], axis=1)
    except ValueError as e:
        st.error(str(e))
        st.stop()
    k = st.columns(3)
    k[0].metric("Transactions", f"{len(out):,}")
    k[1].metric("Flagged", f"{int(out.is_fraud.sum()):,}")
    if "Class" in out:
        k[2].metric("Known frauds caught", f"{int((out.is_fraud & (out.Class == 1)).sum())} / {int(out.Class.sum())}")
    st.dataframe(out.sort_values("fraud_probability", ascending=False).head(200), hide_index=True,
                 use_container_width=True)
    st.download_button("Download scored CSV", out.to_csv(index=False), "scored_transactions.csv", "text/csv")
