"""Interactive dashboard for the test year: every chart reacts to the sidebar filters."""
import pandas as pd
import plotly.express as px
import streamlit as st

from common import COLOR_MAP, LABELS, load_meta, scored_test, se, sidebar_note

st.set_page_config(page_title="Dashboard", page_icon="🧭", layout="wide")
sidebar_note()
st.title("🧭 Storm Damage Risk Dashboard")
st.caption(f"Events from the test year {se.TEST_YEAR}, scored by the final model (trained on "
           f"{se.TRAIN_YEARS[0]}–{se.TRAIN_YEARS[-1]}).")

test, meta = scored_test(), load_meta()
best = meta["best_model"]

# ---------------- Sidebar filters ----------------
st.sidebar.header("Filters")
top_types = test["EVENT_TYPE"].value_counts().index.tolist()
types = st.sidebar.multiselect("Event type", top_types, default=top_types[:8])
states = st.sidebar.multiselect("State (empty = all)", sorted(test["STATE"].unique()))
months = st.sidebar.slider("Months", 1, 12, (1, 12))
thr = st.sidebar.slider("Decision threshold", 0.01, 0.99, float(round(meta["thresholds"][best], 2)), 0.01,
                        help="An event is flagged for a damage check when its score is at or above this value.")

data = test[test["EVENT_TYPE"].isin(types) & test["month"].between(*months)]
if states:
    data = data[data["STATE"].isin(states)]
if data.empty:
    st.warning("No events match the filters. Select at least one event type.")
    st.stop()

data = data.assign(flagged=(data["score"] >= thr).astype(int), actual=data[se.TARGET].map(LABELS))
tp = int(((data.flagged == 1) & (data[se.TARGET] == 1)).sum()); fn = int(((data.flagged == 0) & (data[se.TARGET] == 1)).sum())
fp = int(((data.flagged == 1) & (data[se.TARGET] == 0)).sum()); tn = int(((data.flagged == 0) & (data[se.TARGET] == 0)).sum())

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Events", f"{len(data):,}")
k2.metric("Share with damage", f"{data[se.TARGET].mean():.1%}")
k3.metric("Damaging events caught", f"{tp:,} / {tp + fn:,}", f"{tp / max(tp + fn, 1):.1%} recall")
k4.metric("Unnecessary checks", f"{fp:,}", f"{fp / max(fp + tn, 1):.1%} of no-damage events", delta_color="inverse")
k5.metric("Precision of flags", f"{tp / max(tp + fp, 1):.1%}")

c1, c2 = st.columns([3, 2])
with c1:
    geo = data.dropna(subset=["begin_lat", "begin_lon"])
    geo = geo.sample(min(len(geo), 8000), random_state=0)
    fig = px.scatter_geo(geo, lat="begin_lat", lon="begin_lon", color="score", scope="usa",
                         color_continuous_scale="OrRd", range_color=(0, 1), opacity=0.6,
                         hover_data={"EVENT_TYPE": True, "STATE": True, "actual": True, "score": ":.2f",
                                     "begin_lat": False, "begin_lon": False},
                         title="Predicted damage risk (events with coordinates, up to 8,000 shown)")
    fig.update_traces(marker=dict(size=4))
    st.plotly_chart(fig, width="stretch")
with c2:
    fig = px.histogram(data, x="score", color="actual", nbins=40, barmode="overlay", opacity=0.6,
                       color_discrete_map=COLOR_MAP, title="Risk-score distribution by actual outcome")
    fig.add_vline(x=thr, line_dash="dash", annotation_text="threshold")
    st.plotly_chart(fig, width="stretch")

c3, c4 = st.columns(2)
with c3:
    by_month = data.groupby("month").agg(events=(se.TARGET, "size"), actual=(se.TARGET, "mean"),
                                         flagged=("flagged", "mean")).reset_index()
    long = by_month.melt(id_vars=["month", "events"], value_vars=["actual", "flagged"], var_name="series", value_name="share")
    long["share"] *= 100
    fig = px.line(long, x="month", y="share", color="series", markers=True,
                  labels={"share": "% of events"}, title="Actual damage rate vs share flagged, by month")
    fig.update_xaxes(dtick=1)
    st.plotly_chart(fig, width="stretch")
with c4:
    rows = []
    for et, g in data.groupby("EVENT_TYPE"):
        pos = g[se.TARGET].sum()
        rows.append({"event type": et, "events": len(g), "recall": (g.flagged[g[se.TARGET] == 1].mean() if pos else None),
                     "damage rate": g[se.TARGET].mean()})
    perf = pd.DataFrame(rows).sort_values("events", ascending=False).head(12)
    fig = px.bar(perf, x="event type", y="recall", hover_data=["events", "damage rate"], range_y=[0, 1],
                 title="Recall by event type at the chosen threshold", color_discrete_sequence=["#55A868"])
    st.plotly_chart(fig, width="stretch")

st.subheader("Top-risk events in the selection")
cols = ["BEGIN_DATE_TIME", "EVENT_TYPE", "STATE", "CZ_NAME", "wind_speed_kt", "hail_size_in", "duration_hours", "score", "actual"]
st.dataframe(data.sort_values("score", ascending=False)[cols].head(25), width="stretch", hide_index=True)
