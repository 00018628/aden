import numpy as np
import plotly.express as px
import streamlit as st

from common import COLOR_MAP, load_features, se, sidebar_note

st.set_page_config(page_title="Data Exploration", page_icon="🔎", layout="wide")
sidebar_note()
st.title("🔎 Data Exploration")

df = load_features()
years = st.sidebar.multiselect("Years", sorted(df["year"].unique()), default=sorted(df["year"].unique()))
types = st.sidebar.multiselect("Event types (empty = all)", df["EVENT_TYPE"].value_counts().index.tolist())
data = df[df["year"].isin(years)]
if types:
    data = data[data["EVENT_TYPE"].isin(types)]
if data.empty:
    st.warning("No events match the filters.")
    st.stop()
st.caption(f"{len(data):,} labelled events selected")

tab1, tab2, tab3, tab4 = st.tabs(["Summary statistics", "Distributions", "Missing values", "Correlations"])

with tab1:
    num = se.NUMERIC_FEATURES
    s = data[num].describe().T
    s["median"] = data[num].median(); s["variance"] = data[num].var(); s["skew"] = data[num].skew()
    st.dataframe(s[["count", "mean", "median", "std", "variance", "min", "max", "skew"]].round(3), width="stretch")
    st.markdown("**Damage rate by event type**")
    rate = data.groupby("EVENT_TYPE")[se.TARGET].agg(events="size", damage_rate="mean").sort_values("events", ascending=False)
    st.dataframe(rate.head(25).style.format({"damage_rate": "{:.1%}"}), width="stretch")

with tab2:
    col = st.selectbox("Feature", se.NUMERIC_FEATURES, index=se.NUMERIC_FEATURES.index("wind_speed_kt"))
    clip = st.checkbox("Clip at the 1st–99th percentile for display", value=True)
    v = data[[col, "label"]].dropna()
    if clip and len(v):
        lo, hi = v[col].quantile([0.01, 0.99])
        v = v.assign(**{col: v[col].clip(lo, hi)})
    c1, c2 = st.columns(2)
    c1.plotly_chart(px.histogram(v, x=col, color="label", barmode="overlay", histnorm="probability density",
                                 nbins=50, opacity=0.6, color_discrete_map=COLOR_MAP, title=f"{col} by class"), width="stretch")
    c2.plotly_chart(px.box(v, x="label", y=col, color="label", color_discrete_map=COLOR_MAP, title=f"{col} box plot"),
                    width="stretch")
    cat = st.selectbox("Categorical feature", se.CATEGORICAL_FEATURES)
    r = data.groupby(cat)[se.TARGET].agg(events="size", rate="mean").reset_index().sort_values("events", ascending=False).head(20)
    st.plotly_chart(px.bar(r, x=cat, y="rate", hover_data=["events"], title=f"Damage rate by {cat} (20 largest groups)",
                           color_discrete_sequence=["#C44E52"]), width="stretch")

with tab3:
    miss = data[se.NUMERIC_FEATURES + ["BEGIN_LAT", "MAGNITUDE"]].isna().mean().mul(100).sort_values(ascending=False)
    st.plotly_chart(px.bar(miss[miss > 0], labels={"value": "% missing", "index": "column"},
                           title="Missing values (wind speed and hail size are missing by design for other event types)"),
                    width="stretch")

with tab4:
    corr = data[se.NUMERIC_FEATURES + [se.TARGET]].corr(method="spearman")
    st.plotly_chart(px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                              title="Spearman correlation matrix"), width="stretch")
