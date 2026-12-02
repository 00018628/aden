import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler, StandardScaler, MinMaxScaler

from common import bk, load_raw, load_clean, load_features, feature_label, sidebar_note

st.set_page_config(page_title="Preprocessing", page_icon="🧹", layout="wide")
sidebar_note()
st.title("🧹 Preprocessing")

raw, clean, fe = load_raw(), load_clean(), load_features()

st.subheader("1. Cleaning")
c1, c2, c3 = st.columns(3)
c1.metric("Raw rows", f"{len(raw):,}")
c2.metric("Duplicates removed", f"{len(raw) - len(clean):,}")
c3.metric("Rows after cleaning", f"{len(clean):,}")

st.subheader("2. Feature engineering")
st.markdown(
    """
| Change | Why |
|---|---|
| `horizon` added | bankruptcy rate rises as the outcome nears |
| `Attr21/27/45/60_missing` flags | missingness is structural (zero denominator) and informative |
| `n_missing` count | incomplete statements can signal distress |
| `Attr37` dropped | 44% missing |
"""
)
rate = fe.groupby(pd.cut(fe["n_missing"], [-1, 0, 1, 3, 70], labels=["0", "1", "2–3", "4+"]),
                  observed=True)["class"].mean().mul(100)
st.plotly_chart(px.bar(rate, title="Bankruptcy rate (%) by number of missing ratios",
                       labels={"value": "% bankrupt", "n_missing": "missing ratios"}), width="stretch")

st.subheader("3. Try the learned preprocessing steps")
st.caption("In the real pipeline these steps are fitted on the training set only, to avoid data leakage.")
attrs = [c for c in bk.feature_columns(clean) if c not in bk.DROP_COLS]
col = st.selectbox("Feature", attrs, index=attrs.index("Attr5"), format_func=feature_label)
s1, s2, s3 = st.columns(3)
q = s1.slider("Winsorizing quantile", 0.0, 0.10, 0.01, 0.005,
              help="Clip values below this quantile and above (1 - this quantile).")
impute = s2.selectbox("Imputation", ["median", "mean", "most_frequent"])
scaler_name = s3.selectbox("Scaler", ["RobustScaler", "StandardScaler", "MinMaxScaler", "None"])

x = clean[[col]].to_numpy(dtype=float)
if q > 0:
    w = bk.Winsorizer(q, 1 - q).fit(x)
    x = w.transform(x)
x = SimpleImputer(strategy=impute).fit_transform(x)
scaler = {"RobustScaler": RobustScaler(), "StandardScaler": StandardScaler(), "MinMaxScaler": MinMaxScaler()}.get(scaler_name)
if scaler is not None:
    x = scaler.fit_transform(x)

before = clean[col]
after = pd.Series(x.ravel(), name=col)
b, a = st.columns(2)
b.plotly_chart(px.histogram(before.dropna(), nbins=80, title="Before"), width="stretch")
a.plotly_chart(px.histogram(after, nbins=80, title="After"), width="stretch")
st.dataframe(pd.DataFrame({"before": before.describe(), "after": after.describe()}).T, width="stretch")
st.info("Without clipping, a few extreme values squeeze almost all firms into one bar. "
        "Median imputation and RobustScaler are used because the data are heavily skewed.")
