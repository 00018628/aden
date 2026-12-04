"""Shared, cached loaders for the Streamlit pages."""
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import stormevents as se  # noqa: E402

MODELS_DIR = ROOT / "models"
LABELS = {0: "No damage", 1: "Damage"}
COLOR_MAP = {"No damage": "#4C72B0", "Damage": "#C44E52"}


@st.cache_data(show_spinner="Loading and joining the NOAA files...")
def load_joined() -> pd.DataFrame:
    details, locations = se.load_raw(ROOT / "data" / "raw")
    return se.join_sources(details, locations)


@st.cache_data(show_spinner="Building the target and features...")
def load_features() -> pd.DataFrame:
    """Labelled, cleaned events with engineered features (same code as the notebook)."""
    df = se.engineer_features(se.clean(se.build_target(load_joined())))
    df["label"] = df[se.TARGET].map(LABELS)
    return df


@st.cache_resource
def load_best_model():
    return joblib.load(MODELS_DIR / "best_model.joblib")


@st.cache_data
def load_meta() -> dict:
    return json.loads((MODELS_DIR / "model_meta.json").read_text())


@st.cache_data
def load_test_predictions() -> pd.DataFrame:
    return pd.read_csv(MODELS_DIR / "test_predictions.csv")


@st.cache_data
def load_test_metrics() -> pd.DataFrame:
    return pd.read_csv(MODELS_DIR / "test_metrics.csv", index_col=0)


@st.cache_data(show_spinner="Scoring the test year with the final model...")
def scored_test() -> pd.DataFrame:
    df = load_features()
    test = df[df["year"] == se.TEST_YEAR].copy()
    test["score"] = load_best_model().predict_proba(test[se.FEATURES])[:, 1]
    return test


def split_years(df: pd.DataFrame):
    train = df[df["year"].isin(se.TRAIN_YEARS)]
    test = df[df["year"] == se.TEST_YEAR]
    return train, test


def sidebar_note():
    st.sidebar.caption("MLDA CW1 · NOAA Storm Events Database 2023–2026 (public domain)")
