"""Shared helpers for the NOAA Storm Events damage-prediction project.

Used by both the Jupyter notebook and the Streamlit app, so that loading,
cleaning and feature engineering are defined in one place.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
MODELS_DIR = PROJECT_ROOT / "models"
RANDOM_STATE = 42

# Years used for training and for the out-of-time test sets
TRAIN_YEARS = [2023, 2024]
TEST_YEAR = 2025
LATEST_YEAR = 2026  # partial year (to the 19 Nov 2026 release), extra out-of-time check

# Columns that describe the outcome or are only known after damage has been assessed.
# They are never used as model inputs (leakage control).
LEAKAGE_COLS = [
    "DAMAGE_PROPERTY", "DAMAGE_CROPS", "INJURIES_DIRECT", "INJURIES_INDIRECT",
    "DEATHS_DIRECT", "DEATHS_INDIRECT",
    "TOR_F_SCALE", "TOR_LENGTH", "TOR_WIDTH",  # tornado rating and path come from damage surveys
    "EVENT_NARRATIVE", "EPISODE_NARRATIVE",     # free text describes the damage
    "SOURCE",                                   # e.g. "NWS Storm Survey", "Utility Company" report damage itself
]

NUMERIC_FEATURES = [
    "month", "begin_hour", "day_of_week", "duration_hours", "wind_speed_kt", "hail_size_in",
    "begin_lat", "begin_lon", "path_km", "begin_range_mi", "episode_n_events", "n_locations",
]
CATEGORICAL_FEATURES = ["EVENT_TYPE", "STATE", "CZ_TYPE", "MAGNITUDE_TYPE", "FLOOD_CAUSE", "timezone"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "damage"

WIND_TYPES = {"EG", "MG", "ES", "MS"}  # estimated/measured gust, estimated/measured sustained (knots)


def _read_all(raw_dir: Path, kind: str) -> pd.DataFrame:
    files = sorted(raw_dir.glob(f"StormEvents_{kind}-ftp_v1.0_d*.csv.gz"))
    if not files:
        raise FileNotFoundError(f"No {kind} files in {raw_dir}")
    return pd.concat([pd.read_csv(f, low_memory=False) for f in files], ignore_index=True)


def load_raw(raw_dir: Path | str = RAW_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (details, locations): each is a row-wise union of the yearly files."""
    raw_dir = Path(raw_dir)
    return _read_all(raw_dir, "details"), _read_all(raw_dir, "locations")


def parse_money(s: pd.Series) -> pd.Series:
    """'2.50K' -> 2500.0, '1.2M' -> 1.2e6, '0.00K' -> 0.0, missing -> NaN."""
    s = s.astype("string").str.strip()
    mult = s.str[-1].map({"K": 1e3, "M": 1e6, "B": 1e9, "H": 1e2}).astype(float)
    body = s.where(mult.isna(), s.str[:-1])
    return pd.to_numeric(body, errors="coerce") * mult.fillna(1.0)


def aggregate_locations(loc: pd.DataFrame) -> pd.DataFrame:
    """One row per EVENT_ID: how many path points NOAA recorded for the event."""
    out = loc.groupby("EVENT_ID").size().rename("n_locations").reset_index()
    return out


def join_sources(details: pd.DataFrame, locations: pd.DataFrame) -> pd.DataFrame:
    """Left join of event details with the aggregated locations file on EVENT_ID (many-to-one)."""
    agg = aggregate_locations(locations)
    merged = details.merge(agg, on="EVENT_ID", how="left", validate="one_to_one")
    merged["n_locations"] = merged["n_locations"].fillna(0).astype(int)
    return merged


def _haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def build_target(df: pd.DataFrame) -> pd.DataFrame:
    """damage = 1 if property or crop damage > 0. Rows where both are unrecorded are dropped."""
    out = df.copy()
    out["damage_property_usd"] = parse_money(out["DAMAGE_PROPERTY"])
    out["damage_crops_usd"] = parse_money(out["DAMAGE_CROPS"])
    known = out["damage_property_usd"].notna() | out["damage_crops_usd"].notna()
    out = out[known].copy()
    out[TARGET] = ((out["damage_property_usd"].fillna(0) + out["damage_crops_usd"].fillna(0)) > 0).astype(int)
    return out.reset_index(drop=True)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Rule-based cleaning that learns nothing from the data (safe before the split)."""
    out = df.copy()
    # Exact duplicate reports: same event description recorded twice under different EVENT_IDs
    key = ["EPISODE_ID", "EVENT_TYPE", "STATE", "CZ_FIPS", "BEGIN_DATE_TIME", "END_DATE_TIME",
           "MAGNITUDE", "BEGIN_LAT", "BEGIN_LON"]
    out = out.drop_duplicates(subset=key).reset_index(drop=True)
    # Impossible zone type: NOAA uses only C (county) and Z (forecast zone)
    out.loc[~out["CZ_TYPE"].isin(["C", "Z"]), "CZ_TYPE"] = np.nan
    # Coordinates outside the range of US states and territories -> missing
    for c, lo, hi in [("BEGIN_LAT", -20, 75), ("END_LAT", -20, 75), ("BEGIN_LON", -180, 180), ("END_LON", -180, 180)]:
        out.loc[(out[c] < lo) | (out[c] > hi), c] = np.nan
    # Non-positive magnitudes are not physical
    out.loc[out["MAGNITUDE"] <= 0, "MAGNITUDE"] = np.nan
    return out


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Row-wise features plus the episode size (a count of reports, no labels used)."""
    out = df.copy()
    begin = pd.to_datetime(out["BEGIN_DATE_TIME"], format="%d-%b-%y %H:%M:%S", errors="coerce")
    end = pd.to_datetime(out["END_DATE_TIME"], format="%d-%b-%y %H:%M:%S", errors="coerce")
    out["year"] = out["YEAR"].astype(int)
    out["month"] = begin.dt.month
    out["begin_hour"] = begin.dt.hour
    out["day_of_week"] = begin.dt.dayofweek
    dur = (end - begin).dt.total_seconds() / 3600
    out["duration_hours"] = dur.where(dur >= 0)  # end before begin would be an error -> missing
    # MAGNITUDE mixes units: knots for wind types, inches for hail. Split into two physical features.
    is_wind = out["MAGNITUDE_TYPE"].isin(WIND_TYPES)
    is_hail = out["EVENT_TYPE"].isin(["Hail", "Marine Hail"]) & out["MAGNITUDE_TYPE"].isna()
    out["wind_speed_kt"] = out["MAGNITUDE"].where(is_wind)
    out["hail_size_in"] = out["MAGNITUDE"].where(is_hail)
    out["begin_lat"], out["begin_lon"] = out["BEGIN_LAT"], out["BEGIN_LON"]
    out["path_km"] = _haversine_km(out["BEGIN_LAT"], out["BEGIN_LON"], out["END_LAT"], out["END_LON"])
    out["begin_range_mi"] = out["BEGIN_RANGE"]
    out["episode_n_events"] = out.groupby("EPISODE_ID")["EVENT_ID"].transform("count")
    out["timezone"] = out["CZ_TIMEZONE"].str.extract(r"^([A-Z]+)")[0]
    out["FLOOD_CAUSE"] = out["FLOOD_CAUSE"].fillna("none")
    out["MAGNITUDE_TYPE"] = out["MAGNITUDE_TYPE"].fillna("none")
    for c in CATEGORICAL_FEATURES:
        out[c] = out[c].astype("string").fillna("missing").astype(str)
    return out


def prepare(raw_dir: Path | str = RAW_DIR) -> pd.DataFrame:
    """Full rule-based pipeline: load -> join -> target -> clean -> features."""
    details, locations = load_raw(raw_dir)
    return engineer_features(clean(build_target(join_sources(details, locations))))


# ---------------------------------------------------------------------------
# Learned preprocessing (fitted inside a scikit-learn Pipeline, on training folds only)
# ---------------------------------------------------------------------------
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler  # noqa: E402

SKEWED = ["duration_hours", "path_km", "begin_range_mi", "episode_n_events", "n_locations"]
SKEWED_IDX = [NUMERIC_FEATURES.index(c) for c in SKEWED]


def log_skewed(X):
    """log1p of the skewed, non-negative numeric columns (for the linear model)."""
    X = np.asarray(X, dtype=float).copy()
    X[:, SKEWED_IDX] = np.log1p(np.clip(X[:, SKEWED_IDX], 0, None))
    return X


def make_preprocessor(kind: str, num_cols=None, log_transform: bool = True,
                      impute: bool = True, scale: bool = True) -> ColumnTransformer:
    """kind: 'linear' (log + impute + scale + one-hot), 'forest' (impute + ordinal),
    'boosting' (ordinal codes, NaN left for the model). The keyword switches are used by the app."""
    num_cols = list(NUMERIC_FEATURES if num_cols is None else num_cols)
    if kind == "linear":
        steps = []
        if log_transform and num_cols == NUMERIC_FEATURES:
            steps.append(("log", FunctionTransformer(log_skewed, feature_names_out="one-to-one")))
        steps.append(("impute", SimpleImputer(strategy="median", add_indicator=True)))
        if scale:
            steps.append(("scale", StandardScaler()))
        num_pipe = Pipeline(steps)
        cat_pipe = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=50)
    elif kind == "forest":
        num_pipe = SimpleImputer(strategy="median", add_indicator=True) if impute else "passthrough"
        cat_pipe = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    else:
        num_pipe = "passthrough"
        cat_pipe = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-1)
    return ColumnTransformer([("num", num_pipe, num_cols), ("cat", cat_pipe, CATEGORICAL_FEATURES)])
