import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from common import bk, load_raw, feature_label, sidebar_note, LABELS

st.set_page_config(page_title="Data Exploration", page_icon="🔎", layout="wide")
sidebar_note()
st.title("🔎 Data Exploration")

df = load_raw()
attrs = bk.feature_columns(df)

horizons = st.sidebar.multiselect("Forecasting horizon (years)", [5, 4, 3, 2, 1], default=[5, 4, 3, 2, 1])
view = df[df["horizon"].isin(horizons)]
st.caption(f"Showing {len(view):,} of {len(df):,} records · bankruptcy rate {view['class'].mean():.2%}")

tab1, tab2, tab3, tab4 = st.tabs(["Overview", "Distributions", "Missing values", "Correlations"])

with tab1:
    st.subheader("Sample of the data")
    st.dataframe(view.head(50), width="stretch")
    st.subheader("Summary statistics")
    stats = view[attrs].describe().T
    stats["median"] = view[attrs].median()
    stats["skew"] = view[attrs].skew()
    st.dataframe(stats[["count", "mean", "median", "std", "min", "max", "skew"]], width="stretch")
    st.info("Mean and median differ greatly for most ratios and skew is extreme, so medians and robust "
            "methods are used in preprocessing.")

with tab2:
    col = st.selectbox("Feature", attrs, format_func=feature_label)
    clip = st.checkbox("Clip to 1st–99th percentile for display", value=True)
    s = view[col]
    if clip:
        lo, hi = s.quantile([0.01, 0.99])
        s = s.clip(lo, hi)
    plot_df = pd.DataFrame({"value": s, "class": view["class"].map(LABELS)})
    c1, c2 = st.columns(2)
    c1.plotly_chart(px.histogram(plot_df, x="value", color="class", barmode="overlay", histnorm="probability density",
                                 nbins=60, title="Histogram by class",
                                 color_discrete_map={"Not bankrupt": "#4C72B0", "Bankrupt": "#C44E52"}),
                    width="stretch")
    c2.plotly_chart(px.box(plot_df, x="class", y="value", color="class", title="Box plot by class",
                           color_discrete_map={"Not bankrupt": "#4C72B0", "Bankrupt": "#C44E52"}),
                    width="stretch")
    grp = view.groupby("class")[col].median().rename(LABELS)
    st.write("Median by class:", grp.to_frame("median").T)

with tab3:
    miss = view[attrs].isna().mean().mul(100).sort_values(ascending=False)
    miss = miss[miss > 0].reset_index()
    miss.columns = ["feature", "% missing"]
    st.plotly_chart(px.bar(miss, x="feature", y="% missing", title="Missing values per feature"),
                    width="stretch")
    st.write(f"Rows with at least one missing value: **{view[attrs].isna().any(axis=1).mean():.1%}**")
    st.info("Missing values appear where a ratio's denominator is zero or unavailable (e.g. no inventory, "
            "no previous-year sales), so missingness itself can be informative.")

with tab4:
    method = st.radio("Method", ["spearman", "pearson"], horizontal=True,
                      help="Spearman (rank-based) is robust to the extreme outliers in this data.")
    n = st.slider("Number of features (most correlated with the target)", 10, 64, 20)
    tc = view[attrs].corrwith(view["class"], method=method).abs().sort_values(ascending=False)
    top = tc.head(n).index.tolist()
    corr = view[top].corr(method=method)
    st.plotly_chart(px.imshow(corr, color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto",
                              title=f"{method.title()} correlation matrix"), width="stretch")
    signed = view[attrs].corrwith(view["class"], method=method).loc[top].sort_values()
    st.plotly_chart(px.bar(signed, orientation="h", title="Correlation with bankruptcy",
                           labels={"value": "correlation", "index": "feature"}), width="stretch")
