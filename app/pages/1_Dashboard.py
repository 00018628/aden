"""Interactive dashboard: one page that summarises the data and the final model.

Every chart reacts to the sidebar filters (forecast horizon, model, decision threshold).
"""
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from common import LABELS, describe, load_meta, load_raw, load_test_predictions, sidebar_note

st.set_page_config(page_title="Dashboard", page_icon="🧭", layout="wide")
sidebar_note()
st.title("🧭 Bankruptcy Risk Dashboard")

df, preds, meta = load_raw(), load_test_predictions(), load_meta()
models = list(meta["thresholds"])
COLOR_MAP = {"Not bankrupt": "#4C72B0", "Bankrupt": "#C44E52"}

# ---------------- Sidebar filters ----------------
st.sidebar.header("Filters")
horizons = st.sidebar.multiselect("Forecast horizon (years ahead)", [5, 4, 3, 2, 1], default=[5, 4, 3, 2, 1])
model = st.sidebar.selectbox("Model", models, index=models.index(meta["best_model"]))
thr = st.sidebar.slider("Decision threshold", 0.001, 0.999, float(meta["thresholds"][model]), 0.001,
                        format="%.3f",
                        help="A company is flagged as 'at risk' when its score is at or above this value.")

if not horizons:
    st.warning("Select at least one forecast horizon in the sidebar.")
    st.stop()

data = df[df["horizon"].isin(horizons)]
test = preds[preds["horizon"].isin(horizons)].copy()
test["flagged"] = (test[model] >= thr).astype(int)
test["actual"] = test["y_true"].map(LABELS)

tp = int(((test["flagged"] == 1) & (test["y_true"] == 1)).sum())
fn = int(((test["flagged"] == 0) & (test["y_true"] == 1)).sum())
fp = int(((test["flagged"] == 1) & (test["y_true"] == 0)).sum())
tn = int(((test["flagged"] == 0) & (test["y_true"] == 0)).sum())

# ---------------- KPI row ----------------
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Company-year records", f"{len(data):,}")
k2.metric("Bankruptcy rate", f"{data['class'].mean():.2%}")
k3.metric("Bankruptcies caught (test)", f"{tp} / {tp + fn}", f"{tp / max(tp + fn, 1):.1%} recall")
k4.metric("False alarms (test)", f"{fp:,}", f"{fp / max(fp + tn, 1):.1%} of healthy firms", delta_color="inverse")
k5.metric("Precision of alarms", f"{tp / max(tp + fp, 1):.1%}")

# ---------------- Row 1 ----------------
c1, c2 = st.columns(2)
with c1:
    rate = data.groupby("horizon")["class"].agg(["mean", "count"]).reset_index()
    rate["mean"] *= 100
    fig = px.bar(rate, x="horizon", y="mean", text_auto=".1f", hover_data={"count": True},
                 labels={"horizon": "Years until outcome", "mean": "% bankrupt", "count": "records"},
                 title="Bankruptcy rate by forecast horizon", color_discrete_sequence=["#C44E52"])
    fig.update_xaxes(autorange="reversed", dtick=1)
    st.plotly_chart(fig, width="stretch")
with c2:
    fig = px.histogram(test, x=model, color="actual", nbins=50, barmode="overlay", log_y=True,
                       color_discrete_map=COLOR_MAP, labels={model: "Risk score", "actual": "Actual outcome"},
                       title=f"Risk scores on the test set ({model})")
    fig.add_vline(x=thr, line_dash="dash", annotation_text=f"threshold {thr:.3f}")
    st.plotly_chart(fig, width="stretch")

# ---------------- Row 2 ----------------
c3, c4 = st.columns(2)
with c3:
    bands = pd.cut(test[model], bins=[-0.001, thr / 2, thr, 1.0],
                   labels=["Low", "Watch", "High (flagged)"])
    band_tbl = test.assign(band=bands).groupby(["band", "actual"], observed=False).size().reset_index(name="firms")
    fig = px.bar(band_tbl, x="band", y="firms", color="actual", barmode="group", log_y=True, text_auto=True,
                 color_discrete_map=COLOR_MAP, title="Firms per risk band (test set)",
                 labels={"band": "Risk band", "actual": "Actual outcome"})
    st.plotly_chart(fig, width="stretch")
    st.caption("'Watch' = score between half the threshold and the threshold.")
with c4:
    rows = []
    for h, g in test.groupby("horizon"):
        pos = g["y_true"].sum()
        rows.append({"horizon": h,
                     "Recall": ((g["flagged"] == 1) & (g["y_true"] == 1)).sum() / max(pos, 1),
                     "False-alarm rate": ((g["flagged"] == 1) & (g["y_true"] == 0)).sum() / max(len(g) - pos, 1)})
    fig = px.bar(pd.DataFrame(rows), x="horizon", y=["Recall", "False-alarm rate"], barmode="group",
                 title="Model performance by horizon (test set)", labels={"value": "rate", "variable": ""})
    fig.update_xaxes(autorange="reversed", dtick=1)
    fig.update_yaxes(tickformat=".0%")
    st.plotly_chart(fig, width="stretch")

# ---------------- Row 3: financial profile ----------------
st.subheader("Financial profile: bankrupt vs healthy firms")
KEY = ["Attr1", "Attr2", "Attr27", "Attr46", "Attr34", "Attr58", "Attr21", "Attr56"]
med = data.groupby("class")[KEY].median().rename(index=LABELS).T
med.index = [f"{c}: {describe(c)}" for c in med.index]
med["Difference"] = med["Bankrupt"] - med["Not bankrupt"]
c5, c6 = st.columns([3, 2])
with c5:
    long = med[["Not bankrupt", "Bankrupt"]].reset_index(names="ratio").melt("ratio", var_name="class",
                                                                             value_name="median")
    fig = px.bar(long, y="ratio", x="median", color="class", barmode="group", orientation="h",
                 color_discrete_map=COLOR_MAP, title="Median of key ratios by class", height=450)
    st.plotly_chart(fig, width="stretch")
with c6:
    st.dataframe(med.style.format("{:.3f}"), width="stretch", height=330)
    st.caption("Medians are used because the ratios are extremely skewed (see Data Exploration).")
