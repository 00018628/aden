import numpy as np
import pandas as pd
import streamlit as st

from common import load_best_model, load_meta, se, sidebar_note

st.set_page_config(page_title="Prediction", page_icon="🎯", layout="wide")
sidebar_note()
st.title("🎯 Predict damage for a storm event")

model, meta = load_best_model(), load_meta()
thr = float(meta["thresholds"][meta["best_model"]])
cats, med, modes = meta["categories"], meta["train_medians"], meta["train_modes"]
st.caption(f"Final model: {meta['best_model']} · decision threshold {thr:.3f} (F2-optimal on training data)")

tab1, tab2 = st.tabs(["Single event", "Batch (CSV upload)"])

with tab1:
    c1, c2, c3 = st.columns(3)
    event_type = c1.selectbox("Event type", cats["EVENT_TYPE"], index=cats["EVENT_TYPE"].index("Thunderstorm Wind"))
    state = c2.selectbox("State", cats["STATE"], index=cats["STATE"].index("TEXAS") if "TEXAS" in cats["STATE"] else 0)
    cz = c3.selectbox("Zone type", cats["CZ_TYPE"], help="C = county, Z = forecast zone")
    month = c1.slider("Month", 1, 12, 6)
    hour = c2.slider("Begin hour", 0, 23, 16)
    dow = c3.selectbox("Day of week", list(range(7)), format_func=lambda d: ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"][d])
    duration = c1.number_input("Duration (hours)", 0.0, 750.0, 0.5, 0.5)
    wind = c2.number_input("Wind speed (knots, 0 = not a wind report)", 0.0, 200.0, 55.0, 1.0)
    hail = c3.number_input("Hail size (inches, 0 = not a hail report)", 0.0, 8.0, 0.0, 0.25)
    mag_type = c1.selectbox("Magnitude type", cats["MAGNITUDE_TYPE"],
                            index=cats["MAGNITUDE_TYPE"].index("EG") if "EG" in cats["MAGNITUDE_TYPE"] else 0,
                            help="EG/MG = estimated/measured gust, ES/MS = sustained, none = no wind magnitude")
    flood = c2.selectbox("Flood cause", cats["FLOOD_CAUSE"])
    tz = c3.selectbox("Time zone", cats["timezone"], index=cats["timezone"].index("CST") if "CST" in cats["timezone"] else 0)
    has_coords = c1.checkbox("Point coordinates known", value=True)
    lat = c2.number_input("Begin latitude", 15.0, 72.0, 32.8, 0.1, disabled=not has_coords)
    lon = c3.number_input("Begin longitude", -180.0, -60.0, -97.0, 0.1, disabled=not has_coords)
    path = c1.number_input("Path length (km)", 0.0, 500.0, 0.0, 1.0, disabled=not has_coords)
    episode = c2.number_input("Reports in the same episode", 1, 2000, 10)
    nloc = c3.number_input("Mapped path points (locations file)", 0, 50, 0)

    row = {"month": month, "begin_hour": hour, "day_of_week": dow, "duration_hours": duration,
           "wind_speed_kt": wind if wind > 0 else np.nan, "hail_size_in": hail if hail > 0 else np.nan,
           "begin_lat": lat if has_coords else np.nan, "begin_lon": lon if has_coords else np.nan,
           "path_km": path if has_coords else np.nan, "begin_range_mi": med["begin_range_mi"] if has_coords else np.nan,
           "episode_n_events": episode, "n_locations": nloc, "EVENT_TYPE": event_type, "STATE": state, "CZ_TYPE": cz,
           "MAGNITUDE_TYPE": mag_type, "FLOOD_CAUSE": flood, "timezone": tz}
    X = pd.DataFrame([row])[se.FEATURES]
    score = float(model.predict_proba(X)[:, 1][0])
    k1, k2 = st.columns(2)
    k1.metric("Damage risk score", f"{score:.2f}")
    if score >= thr:
        k2.error("Flag for a damage check")
    else:
        k2.success("Low priority")
    st.caption("Wind speed or hail size left at 0 is passed to the model as missing, exactly as in the data "
               "(a hail report has no wind speed). The distance from the reference town is set to the training median.")

with tab2:
    st.markdown("Upload a CSV with any of these columns: " + ", ".join(f"`{c}`" for c in se.FEATURES) +
                ". Missing numeric columns are filled with training medians, missing categorical columns with the most "
                "common training value.")
    template = pd.DataFrame([{**{c: med[c] for c in se.NUMERIC_FEATURES}, **modes}])[se.FEATURES]
    st.download_button("Download a template CSV", template.to_csv(index=False), "storm_events_template.csv", "text/csv")
    up = st.file_uploader("CSV file", type="csv")
    if up is not None:
        data = pd.read_csv(up)
        filled = [c for c in se.FEATURES if c not in data.columns]
        for c in se.NUMERIC_FEATURES:
            if c not in data.columns:
                data[c] = med[c]
        for c in se.CATEGORICAL_FEATURES:
            data[c] = data[c].astype(str) if c in data.columns else modes[c]
        data["damage_score"] = model.predict_proba(data[se.FEATURES])[:, 1]
        data["flag_for_check"] = (data["damage_score"] >= thr).astype(int)
        if filled:
            st.info("Filled from training data: " + ", ".join(filled))
        st.metric("Events flagged", f"{int(data['flag_for_check'].sum()):,} of {len(data):,}")
        st.dataframe(data, width="stretch")
        st.download_button("Download scored CSV", data.to_csv(index=False), "scored_events.csv", "text/csv")
