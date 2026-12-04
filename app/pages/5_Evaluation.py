import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve

from common import load_meta, load_test_metrics, load_test_predictions, se, sidebar_note

st.set_page_config(page_title="Evaluation", page_icon="📊", layout="wide")
sidebar_note()
st.title("📊 Model Evaluation (test year 2025)")

metrics, preds, meta = load_test_metrics(), load_test_predictions(), load_meta()
models = list(meta["thresholds"])
st.markdown(f"All models were tuned on 2023–2024 with grouped 5-fold cross-validation (PR-AUC); each threshold "
            f"maximises F2 on out-of-fold training predictions. **Final model: {meta['best_model']}** "
            f"(highest cross-validated PR-AUC).")
cols = ["Recall (TPR)", "Specificity (TNR)", "Precision", "F1", "F2", "ROC-AUC", "PR-AUC", "Accuracy", "Threshold"]
st.dataframe(metrics[cols].style.format("{:.3f}").highlight_max(subset=cols[:-1], color="#d4edda"), width="stretch")

y = preds["y_true"].to_numpy()
l, r = st.columns(2)
roc, pr = go.Figure(), go.Figure()
for m in models:
    fpr, tpr, _ = roc_curve(y, preds[m]); roc.add_scatter(x=fpr, y=tpr, name=m)
    p, rc, _ = precision_recall_curve(y, preds[m]); pr.add_scatter(x=rc, y=p, name=m)
roc.add_scatter(x=[0, 1], y=[0, 1], name="No skill", line=dict(dash="dash", color="grey"))
pr.add_hline(y=y.mean(), line_dash="dash", line_color="grey", annotation_text=f"No skill {y.mean():.3f}")
roc.update_layout(title="ROC curves", xaxis_title="False positive rate", yaxis_title="True positive rate")
pr.update_layout(title="Precision–recall curves", xaxis_title="Recall", yaxis_title="Precision")
l.plotly_chart(roc, width="stretch"); r.plotly_chart(pr, width="stretch")

st.subheader("Move the decision threshold")
model = st.selectbox("Model", models, index=models.index(meta["best_model"]))
thr = st.slider("Threshold", 0.01, 0.99, float(round(meta["thresholds"][model], 2)), 0.01)
pred = (preds[model] >= thr).astype(int)
tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
k = st.columns(4)
k[0].metric("Recall", f"{tp / (tp + fn):.1%}"); k[1].metric("Precision", f"{tp / max(tp + fp, 1):.1%}")
k[2].metric("False-alarm rate", f"{fp / (fp + tn):.1%}"); k[3].metric("Events flagged", f"{tp + fp:,}")
cm = pd.DataFrame([[tn, fp], [fn, tp]], index=["Actual: no damage", "Actual: damage"], columns=["Predicted: no damage", "Predicted: damage"])
st.plotly_chart(px.imshow(cm, text_auto=",", color_continuous_scale="Blues", title=f"Confusion matrix at threshold {thr:.2f}"),
                width="stretch")
