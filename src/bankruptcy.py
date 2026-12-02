"""Shared helpers for the Polish Companies Bankruptcy project.

Used by both the Jupyter notebook and the Streamlit app, so that data loading
and preprocessing are defined in exactly one place.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import arff
from sklearn.base import BaseEstimator, TransformerMixin

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
MODELS_DIR = PROJECT_ROOT / "models"

RANDOM_STATE = 42

# Meaning of each financial ratio, taken from the UCI dataset description
# (Tomczak, 2016). Note: Attr34 does not behave like its label (see NON_NEGATIVE_COLS).
FEATURE_DESCRIPTIONS = {
    "Attr1": "net profit / total assets",
    "Attr2": "total liabilities / total assets",
    "Attr3": "working capital / total assets",
    "Attr4": "current assets / short-term liabilities",
    "Attr5": "[(cash + short-term securities + receivables - short-term liabilities) / (operating expenses - depreciation)] * 365",
    "Attr6": "retained earnings / total assets",
    "Attr7": "EBIT / total assets",
    "Attr8": "book value of equity / total liabilities",
    "Attr9": "sales / total assets",
    "Attr10": "equity / total assets",
    "Attr11": "(gross profit + extraordinary items + financial expenses) / total assets",
    "Attr12": "gross profit / short-term liabilities",
    "Attr13": "(gross profit + depreciation) / sales",
    "Attr14": "(gross profit + interest) / total assets",
    "Attr15": "(total liabilities * 365) / (gross profit + depreciation)",
    "Attr16": "(gross profit + depreciation) / total liabilities",
    "Attr17": "total assets / total liabilities",
    "Attr18": "gross profit / total assets",
    "Attr19": "gross profit / sales",
    "Attr20": "(inventory * 365) / sales",
    "Attr21": "sales (n) / sales (n-1)",
    "Attr22": "profit on operating activities / total assets",
    "Attr23": "net profit / sales",
    "Attr24": "gross profit (in 3 years) / total assets",
    "Attr25": "(equity - share capital) / total assets",
    "Attr26": "(net profit + depreciation) / total liabilities",
    "Attr27": "profit on operating activities / financial expenses",
    "Attr28": "working capital / fixed assets",
    "Attr29": "logarithm of total assets",
    "Attr30": "(total liabilities - cash) / sales",
    "Attr31": "(gross profit + interest) / sales",
    "Attr32": "(current liabilities * 365) / cost of products sold",
    "Attr33": "operating expenses / short-term liabilities",
    "Attr34": "operating expenses / total liabilities",
    "Attr35": "profit on sales / total assets",
    "Attr36": "total sales / total assets",
    "Attr37": "(current assets - inventories) / long-term liabilities",
    "Attr38": "constant capital / total assets",
    "Attr39": "profit on sales / sales",
    "Attr40": "(current assets - inventory - receivables) / short-term liabilities",
    "Attr41": "total liabilities / ((profit on operating activities + depreciation) * (12/365))",
    "Attr42": "profit on operating activities / sales",
    "Attr43": "rotation receivables + inventory turnover in days",
    "Attr44": "(receivables * 365) / sales",
    "Attr45": "net profit / inventory",
    "Attr46": "(current assets - inventory) / short-term liabilities",
    "Attr47": "(inventory * 365) / cost of products sold",
    "Attr48": "EBITDA (profit on operating activities - depreciation) / total assets",
    "Attr49": "EBITDA (profit on operating activities - depreciation) / sales",
    "Attr50": "current assets / total liabilities",
    "Attr51": "short-term liabilities / total assets",
    "Attr52": "(short-term liabilities * 365) / cost of products sold",
    "Attr53": "equity / fixed assets",
    "Attr54": "constant capital / fixed assets",
    "Attr55": "working capital",
    "Attr56": "(sales - cost of products sold) / sales",
    "Attr57": "(current assets - inventory - short-term liabilities) / (sales - gross profit - depreciation)",
    "Attr58": "total costs / total sales",
    "Attr59": "long-term liabilities / equity",
    "Attr60": "sales / inventory",
    "Attr61": "sales / receivables",
    "Attr62": "(short-term liabilities * 365) / sales",
    "Attr63": "sales / short-term liabilities",
    "Attr64": "sales / fixed assets",
}

# Ratios whose missingness carries information (a zero denominator or no
# previous-year sales), so we add a binary "was missing" flag for them.
MISSING_FLAG_COLS = ["Attr21", "Attr27", "Attr45", "Attr60"]

# Dropped: 44% missing; its denominator (long-term liabilities) is zero for
# many firms, and Attr46/Attr40 already describe liquidity.
DROP_COLS = ["Attr37"]

# Ratios built only from quantities that cannot be negative (total assets, liabilities,
# sales, inventory, receivables, cost of products sold). A negative value is a data
# error, so it is set to missing and later imputed.
# Attr34 is deliberately NOT included. Its UCI label (operating expenses / total
# liabilities) shares a numerator with Attr33 (operating expenses / short-term
# liabilities), so the two should always have the same sign; in the data they
# disagree in ~2,500 rows. Attr34 therefore most likely does not measure what the
# label says, and we cannot tell which of its values are wrong, so it is kept as is.
NON_NEGATIVE_COLS = ["Attr2", "Attr4", "Attr9", "Attr17", "Attr20", "Attr32", "Attr33", "Attr36",
                     "Attr43", "Attr44", "Attr47", "Attr50", "Attr51", "Attr52", "Attr60", "Attr61",
                     "Attr62", "Attr63", "Attr64"]


def fix_impossible_values(df: pd.DataFrame) -> pd.DataFrame:
    """Replace impossible values with NaN: +/-inf anywhere, negatives in NON_NEGATIVE_COLS.
    Row-wise rule that learns nothing from the data, so it is safe before the split."""
    out = df.copy()
    attrs = feature_columns(out)
    out[attrs] = out[attrs].replace([np.inf, -np.inf], np.nan)
    cols = [c for c in NON_NEGATIVE_COLS if c in out]
    out[cols] = out[cols].mask(out[cols] < 0)
    return out


def load_raw(raw_dir: Path | str = RAW_DIR) -> pd.DataFrame:
    """Load the five yearly ARFF files and stack them into one DataFrame.

    The files share one schema (64 ratios + class), so they are combined with a
    row-wise concatenation (a UNION), not a key-based join: there is no company
    identifier to join on. Two columns record where each row came from:
      - source_year: 1..5 (which file)
      - horizon: years until the bankruptcy status is observed (5..1)
    """
    raw_dir = Path(raw_dir)
    frames = []
    for year in range(1, 6):
        data, _meta = arff.loadarff(raw_dir / f"{year}year.arff")
        df = pd.DataFrame(data)
        df["class"] = df["class"].str.decode("utf-8").astype(int)
        df["source_year"] = year
        df["horizon"] = 6 - year
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith("Attr")]


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Rule-based cleaning that does not learn anything from the data
    (so it is safe to run before the train/test split)."""
    out = df.copy()
    attrs = feature_columns(out)
    # Exact duplicate records (same ratios, same label, same file) add no information.
    out = out.drop_duplicates(subset=attrs + ["class", "horizon"]).reset_index(drop=True)
    # Infinite values (division by zero) and impossible negative ratios become missing.
    return fix_impossible_values(out)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add engineered features. Row-wise only, so no information leaks."""
    out = df.copy()
    attrs = feature_columns(df)
    for col in MISSING_FLAG_COLS:
        out[f"{col}_missing"] = out[col].isna().astype(int)
    out["n_missing"] = out[attrs].isna().sum(axis=1)
    out = out.drop(columns=DROP_COLS)
    return out


def model_columns(df: pd.DataFrame) -> list[str]:
    """All columns used as model inputs."""
    drop = {"class", "source_year"}
    return [c for c in df.columns if c not in drop]


class Winsorizer(BaseEstimator, TransformerMixin):
    """Clip each column to its [lower, upper] quantiles, learned on training data.

    Financial ratios have extreme values (e.g. a tiny denominator); clipping them
    keeps the information "very high / very low" but stops single points from
    dominating linear models and distance-based scaling.
    """

    def __init__(self, lower: float = 0.01, upper: float = 0.99):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.lower_ = np.nanquantile(X, self.lower, axis=0)
        self.upper_ = np.nanquantile(X, self.upper, axis=0)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        return np.clip(X, self.lower_, self.upper_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features) if input_features is not None else None
