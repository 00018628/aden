"""Shared, cached loaders for the Streamlit pages."""
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import bankruptcy as bk  # noqa: E402

MODELS_DIR = ROOT / "models"
COLORS = {0: "#4C72B0", 1: "#C44E52"}
LABELS = {0: "Not bankrupt", 1: "Bankrupt"}


@st.cache_data(show_spinner="Loading the five ARFF files...")
def load_raw() -> pd.DataFrame:
    return bk.load_raw(ROOT / "data" / "raw")


@st.cache_data
def load_clean() -> pd.DataFrame:
    return bk.clean(load_raw())


@st.cache_data
def load_features() -> pd.DataFrame:
    return bk.engineer_features(load_clean())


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


def describe(col: str) -> str:
    return bk.FEATURE_DESCRIPTIONS.get(col, col)


def feature_label(col: str) -> str:
    return f"{col} — {describe(col)}" if col in bk.FEATURE_DESCRIPTIONS else col


def sidebar_note():
    st.sidebar.caption("MLDA CW1 · Polish Companies Bankruptcy (UCI, CC BY 4.0)")
