import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from common import load_features, se, sidebar_note, split_years

st.set_page_config(page_title="Preprocessing", page_icon="🧹", layout="wide")
sidebar_note()
st.title("🧹 Preprocessing choices")
st.markdown(
    """
Rule-based cleaning (duplicate reports removed, impossible zone types, coordinates and magnitudes set to missing)
is applied to all rows. The **learned** steps below are fitted on the training years (2023–2024) only and then
applied to the test year, exactly as inside the notebook's scikit-learn pipelines.
"""
)

df = load_features()
train, test = split_years(df)
st.info(f"Cleaning removed duplicate reports of the same event; {len(df):,} labelled events remain.")

c1, c2, c3 = st.columns(3)
use_log = c1.checkbox("log1p for skewed counts and durations", value=True)
use_impute = c2.checkbox("Median imputation + missing indicators", value=True)
use_scale = c3.checkbox("StandardScaler", value=True)
encoder = st.radio("Categorical encoding", ["One-hot (linear model)", "Ordinal codes (tree models)"], horizontal=True)

kind = "linear" if encoder.startswith("One-hot") else "forest"
if kind == "linear" and not use_impute:
    st.warning("The linear model cannot take missing values, so imputation stays on for one-hot encoding.")
prep = se.make_preprocessor(kind, log_transform=use_log, impute=use_impute, scale=use_scale)
sample = train.sample(20_000, random_state=se.RANDOM_STATE)
Xt = prep.fit_transform(sample[se.FEATURES])
Xt = Xt.toarray() if hasattr(Xt, "toarray") else np.asarray(Xt)
names = prep.get_feature_names_out()

m1, m2, m3 = st.columns(3)
m1.metric("Input columns", len(se.FEATURES))
m2.metric("Columns after preprocessing", Xt.shape[1])
m3.metric("Missing values left", int(np.isnan(Xt.astype(float)).sum()))

col = st.selectbox("Show the effect on", se.NUMERIC_FEATURES, index=se.NUMERIC_FEATURES.index("duration_hours"))
idx = [i for i, n in enumerate(names) if n.endswith(f"__{col}")][0]
before = sample[col]
after = pd.Series(Xt[:, idx].astype(float), name=col)
l, r = st.columns(2)
l.plotly_chart(px.histogram(before.dropna(), nbins=60, title=f"{col}: raw ({before.isna().mean():.0%} missing)"), width="stretch")
r.plotly_chart(px.histogram(after.dropna(), nbins=60, title=f"{col}: after preprocessing"), width="stretch")
st.dataframe(pd.DataFrame({"raw": before.describe(), "after": after.describe()}).round(3).T, width="stretch")
