import plotly.express as px
import streamlit as st

from common import COLOR_MAP, load_features, load_meta, load_test_metrics, se, sidebar_note

st.set_page_config(page_title="Storm Damage Prediction", page_icon="🌪️", layout="wide")
sidebar_note()

st.title("🌪️ Predicting Damage from US Storm Event Reports")
st.markdown(
    """
**Business question:** when a storm event is reported to the US National Weather Service, can we predict from
the event itself (type, place, time, duration, wind speed, hail size, path) whether it caused property or crop
damage? Emergency managers and insurers receive tens of thousands of reports a year and must decide where to
send damage-assessment teams first. Missing a damaging event costs more than an unnecessary check, so the models
are tuned to catch as many damaging events as possible.

**Data:** NOAA *Storm Events Database* (NOAA National Centers for Environmental Information), bulk CSV release of
19 November 2026, years 2023–2026, US government work (public domain). Two sources are joined on `EVENT_ID`:
event details and event path locations. Models are trained on 2023–2024 and tested on 2025 (and 2026).
"""
)

df = load_features()
c1, c2, c3, c4 = st.columns(4)
c1.metric("Labelled events", f"{len(df):,}")
c2.metric("Event types", f"{df['EVENT_TYPE'].nunique()}")
c3.metric("Share with damage", f"{df[se.TARGET].mean():.1%}")
c4.metric("States and territories", f"{df['STATE'].nunique()}")

left, right = st.columns(2)
with left:
    rate = df.groupby("year")[se.TARGET].mean().mul(100).reset_index()
    fig = px.bar(rate, x="year", y=se.TARGET, text_auto=".1f", labels={se.TARGET: "% with damage"},
                 title="Share of events with damage by year", color_discrete_sequence=["#C44E52"])
    fig.update_xaxes(dtick=1)
    st.plotly_chart(fig, width="stretch")
with right:
    counts = df["label"].value_counts().reset_index()
    fig = px.pie(counts, names="label", values="count", hole=0.5, title="Class balance",
                 color="label", color_discrete_map=COLOR_MAP)
    st.plotly_chart(fig, width="stretch")

try:
    meta, metrics = load_meta(), load_test_metrics()
    best = meta["best_model"]
    st.subheader(f"Final model: {best} (test year {se.TEST_YEAR})")
    m = metrics.loc[best]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Recall (damaging events caught)", f"{m['Recall (TPR)']:.1%}")
    k2.metric("Precision", f"{m['Precision']:.1%}")
    k3.metric("ROC-AUC", f"{m['ROC-AUC']:.3f}")
    k4.metric("PR-AUC", f"{m['PR-AUC']:.3f}")
except FileNotFoundError:
    st.warning("Model artefacts not found. Run the notebook first to create the `models/` folder.")

st.markdown(
    """
### Pages
1. **Dashboard** — KPIs, a risk map and linked charts, filtered by event type, state, month and decision threshold
2. **Data Exploration** — summary statistics, distributions by class, missing values, correlations
3. **Preprocessing** — switch imputation, log transform and scaling on or off and see their effect
4. **Model Training** — train a model yourself with your own hyperparameters on the same time-based split
5. **Evaluation** — compare the tuned models and move the decision threshold
6. **Prediction** — score a single event or upload a CSV of events
"""
)
