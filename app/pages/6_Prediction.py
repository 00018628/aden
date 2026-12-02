import numpy as np
import pandas as pd
import streamlit as st

from sklearn.model_selection import train_test_split

from common import bk, describe, load_best_model, load_clean, load_meta, sidebar_note

st.set_page_config(page_title="Prediction", page_icon="🔮", layout="wide")
sidebar_note()
st.title("🔮 Bankruptcy Risk Prediction")

model, meta = load_best_model(), load_meta()
features = meta["features"]
threshold = meta["thresholds"][meta["best_model"]]
medians = meta["train_medians"]
st.caption(f"Model: **{meta['best_model']}** · decision threshold {threshold:.2f} (chosen to maximise F2 on "
           "cross-validated training predictions)")

# The eight most important features of the final model (permutation importance in the notebook)
KEY = ["Attr27", "Attr34", "Attr46", "Attr58", "Attr21", "Attr5", "Attr56", "Attr36"]


def prepare(df: pd.DataFrame):
    """Apply the same row-wise steps as in training and report how the input was handled.

    - A ratio column that is ABSENT from the input is filled with its training median. It is not
      treated as a missing value, so it does not raise n_missing or set a missing-value flag.
    - A cell that is PRESENT but empty is a missing value, exactly as in training (it counts in
      n_missing, sets the flag for Attr21/27/45/60 and is handled natively by the model).
    - Attr37 is dropped by the model; if absent it is given a placeholder so it is not counted as missing.
    - Impossible negative values in non-negative ratios become missing, as in training.
    """
    df = df.copy()
    absent = [c for c in bk.FEATURE_DESCRIPTIONS if c not in df.columns]
    for col in absent:
        df[col] = medians.get(col, 0.0)          # Attr37 has no median (dropped); its value is never used
    horizon_given = "horizon" in df
    if not horizon_given:
        df["horizon"] = 1
    given = df[[c for c in bk.FEATURE_DESCRIPTIONS]].notna()
    fixed = bk.fix_impossible_values(df)
    n_impossible = int((given & fixed[given.columns].isna()).to_numpy().sum())
    X = bk.engineer_features(fixed)[features]
    report = {"absent": absent, "horizon_given": horizon_given, "n_impossible": n_impossible}
    return X, report


def show_handling(X: pd.DataFrame, report: dict, single: bool):
    """Make visible how absent columns, empty cells and impossible values were treated."""
    absent = [c for c in report["absent"] if c not in bk.DROP_COLS]
    flags = [f"{c}_missing" for c in bk.MISSING_FLAG_COLS]
    with st.expander("How the input was handled", expanded=bool(absent) and not single):
        if absent:
            st.markdown(f"**{len(absent)} ratio column(s) were not in the input** and were filled with the "
                        f"training median (not counted as missing): {', '.join(absent)}")
        else:
            st.markdown("All model ratios were present in the input.")
        if "Attr37" in report["absent"]:
            st.markdown("`Attr37` was not in the input; the model does not use it (dropped in training), so it is "
                        "not counted as missing.")
        if not report["horizon_given"]:
            st.markdown("No `horizon` column: a 1-year horizon was assumed.")
        if report["n_impossible"]:
            st.markdown(f"{report['n_impossible']} impossible negative value(s) were set to missing, as in training.")
        st.markdown("Empty cells that *were* in the input are real missing values, as in training. "
                    "What the model receives:")
        st.dataframe(X[["n_missing"] + flags + ["horizon"]].astype(int), width="stretch", hide_index=True)


@st.cache_data
def test_companies() -> pd.DataFrame:
    """Cleaned rows of the held-out test set (same stratified 80/20 split as the notebook)."""
    clean = load_clean()
    _, test_idx = train_test_split(clean.index, test_size=0.2, stratify=clean["class"],
                                   random_state=bk.RANDOM_STATE)
    return clean.loc[sorted(test_idx)]


tab1, tab2 = st.tabs(["Single company", "Batch (CSV upload)"])

with tab1:
    START = ["Typical firm (training medians)", "Real bankrupt firm (test set)", "Real healthy firm (test set)"]
    start = st.radio("Start from", START, horizontal=True,
                     help="A real test-set firm keeps all 64 of its ratios; only the eight key ratios below are editable.")
    actual = None
    if start == START[0]:
        base = {f: medians[f] for f in bk.FEATURE_DESCRIPTIONS if f in medians}
        base_horizon, key_id = 1, "median"
        st.markdown("All ratios except the eight below are set to the training-set median, so the firm has no "
                    "missing values (`n_missing` = 0). Clearing a box makes that ratio a missing value.")
    else:
        cls = 1 if start == START[1] else 0
        pool = test_companies()
        pool = pool[pool["class"] == cls]
        n = st.number_input(f"Example number (1–{len(pool)})", 1, len(pool), 1)
        firm = pool.iloc[int(n) - 1]
        base = firm[bk.feature_columns(pool)].to_dict()
        base_horizon, key_id, actual = int(firm["horizon"]), f"{cls}_{n}", cls
        st.markdown(f"Test-set record #{firm.name} — not used for training. Empty boxes are missing values.")

    horizon = st.select_slider("Forecast horizon (years ahead)", [1, 2, 3, 4, 5], value=base_horizon,
                               key=f"h_{key_id}")
    cols = st.columns(4)
    values = {}
    for i, f in enumerate(KEY):
        v = base.get(f, np.nan)
        values[f] = cols[i % 4].number_input(f"{f}: {describe(f)}", value=None if pd.isna(v) else float(round(v, 4)),
                                             format="%.4f", key=f"{f}_{key_id}")
    row = dict(base)
    row.update({f: (np.nan if v is None else v) for f, v in values.items()})
    row["horizon"] = horizon
    X, report = prepare(pd.DataFrame([row]))
    p = float(model.predict_proba(X)[:, 1][0])
    label = "HIGH RISK — likely bankrupt" if p >= threshold else "Low risk"
    c1, c2, c3 = st.columns([1, 2, 1])
    c1.metric("Predicted bankruptcy score", f"{p:.1%}")
    (c2.error if p >= threshold else c2.success)(f"**{label}** (threshold {threshold:.1%})")
    if actual is not None:
        c3.metric("Actual outcome", "Bankrupt" if actual else "Not bankrupt")
    st.caption("With class weighting the score is a risk ranking rather than a calibrated probability. "
               "A single ratio changed in isolation may move the score little: the model looks at combinations.")
    show_handling(X, report, single=True)

with tab2:
    st.markdown("Upload a CSV with columns `Attr1` … `Attr64` and optionally `horizon`. Columns you leave out "
                "are filled with the training median and are **not** treated as missing; empty cells in columns you "
                "include are treated as missing values, as in training. You can also download a sample built from "
                "the training medians.")
    sample = pd.DataFrame([{f: medians[f] for f in bk.FEATURE_DESCRIPTIONS if f in medians} | {"horizon": 1}] * 3)
    st.download_button("Download sample CSV", sample.to_csv(index=False), "sample_companies.csv", "text/csv")
    up = st.file_uploader("CSV file", type="csv")
    if up is not None:
        data = pd.read_csv(up)
        X, report = prepare(data)
        scores = model.predict_proba(X)[:, 1]
        out = data.assign(n_missing_used=X["n_missing"].to_numpy(), bankruptcy_score=scores,
                          prediction=np.where(scores >= threshold, "Bankrupt", "Healthy"))
        show_handling(X, report, single=False)
        st.dataframe(out, width="stretch")
        st.download_button("Download predictions", out.to_csv(index=False), "predictions.csv", "text/csv")
