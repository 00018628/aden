import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import (average_precision_score, confusion_matrix, precision_recall_curve,
                             roc_auc_score, roc_curve)

from common import load_meta, load_test_metrics, load_test_predictions, sidebar_note

st.set_page_config(page_title="Evaluation", page_icon="📊", layout="wide")
sidebar_note()
st.title("📊 Model Evaluation Dashboard")
st.caption("All numbers are on the held-out 20% test set, which was not used for training or tuning.")

meta, metrics, preds = load_meta(), load_test_metrics(), load_test_predictions()
model_names = [m for m in meta["thresholds"]]

st.subheader("Model comparison (F2-optimised thresholds)")
show = ["Accuracy", "Precision", "Recall (TPR)", "Specificity (TNR)", "F1", "F2", "ROC-AUC", "PR-AUC", "Threshold"]
st.dataframe(metrics[show].style.format("{:.3f}").highlight_max(
    subset=["Recall (TPR)", "F1", "F2", "ROC-AUC", "PR-AUC"], color="#d4edda"), width="stretch")
st.info(f"Final model: **{meta['best_model']}** (highest cross-validated PR-AUC). The majority-class baseline "
        "has ~95% accuracy but catches no bankruptcies, which is why accuracy is not used to choose the model.")

c1, c2 = st.columns(2)
roc, pr = go.Figure(), go.Figure()
for name in model_names:
    fpr, tpr, _ = roc_curve(preds["y_true"], preds[name])
    roc.add_trace(go.Scatter(x=fpr, y=tpr, name=f"{name} ({roc_auc_score(preds['y_true'], preds[name]):.3f})"))
    p, r, _ = precision_recall_curve(preds["y_true"], preds[name])
    pr.add_trace(go.Scatter(x=r, y=p, name=f"{name} ({average_precision_score(preds['y_true'], preds[name]):.3f})"))
roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], name="No skill", line=dict(dash="dash", color="grey")))
pr.add_hline(y=preds["y_true"].mean(), line_dash="dash", line_color="grey")
roc.update_layout(title="ROC curve", xaxis_title="False positive rate", yaxis_title="True positive rate")
pr.update_layout(title="Precision–Recall curve", xaxis_title="Recall", yaxis_title="Precision")
c1.plotly_chart(roc, width="stretch")
c2.plotly_chart(pr, width="stretch")

st.subheader("Explore the decision threshold")
name = st.selectbox("Model", model_names, index=model_names.index(meta["best_model"]))
thr = st.slider("Threshold", 0.001, 0.999, float(round(meta["thresholds"][name], 3)), 0.001, format="%.3f")
pred = (preds[name] >= thr).astype(int)
tn, fp, fn, tp = confusion_matrix(preds["y_true"], pred).ravel()
k1, k2, k3, k4 = st.columns(4)
k1.metric("Bankruptcies caught", f"{tp} / {tp + fn}", f"{tp / (tp + fn):.1%} recall")
k2.metric("Missed bankruptcies", fn)
k3.metric("False alarms", fp, f"{fp / (fp + tn):.1%} of healthy firms", delta_color="inverse")
k4.metric("Precision", f"{tp / max(tp + fp, 1):.1%}")
cm = pd.DataFrame([[tn, fp], [fn, tp]], index=["Actual: healthy", "Actual: bankrupt"],
                  columns=["Predicted: healthy", "Predicted: bankrupt"])
st.plotly_chart(px.imshow(cm, text_auto=True, color_continuous_scale="Blues"), width="stretch")

st.subheader("Performance by forecasting horizon")
rows = []
for h, g in preds.groupby("horizon"):
    gp = (g[name] >= thr).astype(int)
    rows.append({"horizon": h, "firms": len(g), "bankrupt": int(g["y_true"].sum()),
                 "recall": ((gp == 1) & (g["y_true"] == 1)).sum() / max(g["y_true"].sum(), 1),
                 "PR-AUC": average_precision_score(g["y_true"], g[name])})
by_h = pd.DataFrame(rows)
st.plotly_chart(px.bar(by_h, x="horizon", y=["recall", "PR-AUC"], barmode="group",
                       title="Is near-term bankruptcy easier to predict?").update_xaxes(autorange="reversed", dtick=1),
                width="stretch")
st.dataframe(by_h.set_index("horizon"), width="stretch")
