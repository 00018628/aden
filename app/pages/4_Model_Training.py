import time

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import QuantileTransformer, RobustScaler

from common import bk, load_features, load_meta, load_test_metrics, sidebar_note

st.set_page_config(page_title="Model Training", page_icon="🏋️", layout="wide")
sidebar_note()
st.title("🏋️ Model Training")
st.markdown("Train a model with your own hyperparameters on the **same 80/20 stratified split** used in the "
            "notebook, and compare it with the tuned version.")

fe = load_features()
features = bk.model_columns(fe)
X_train, X_test, y_train, y_test = train_test_split(
    fe[features], fe["class"], test_size=0.2, stratify=fe["class"], random_state=bk.RANDOM_STATE)

algo = st.selectbox("Algorithm", ["Logistic Regression", "Random Forest", "Gradient Boosting"])
c1, c2, c3 = st.columns(3)
if algo == "Logistic Regression":
    C = c1.select_slider("C (inverse regularisation)", [0.001, 0.01, 0.1, 1.0, 10.0, 100.0], value=1.0)
    l1 = c2.radio("Penalty", ["L2", "L1"], horizontal=True)
    scaling = c3.radio("Preprocessing", ["Clip + RobustScaler", "QuantileTransformer"], horizontal=True,
                       help="QuantileTransformer maps each ratio to normal scores by rank (no clipping needed).")
    model = LogisticRegression(C=C, l1_ratio=1.0 if l1 == "L1" else 0.0, solver="liblinear", max_iter=2000,
                               class_weight="balanced", random_state=bk.RANDOM_STATE)
    impute, scale = True, ("quantile" if scaling == "QuantileTransformer" else "robust")
elif algo == "Random Forest":
    n = c1.slider("n_estimators", 50, 400, 150, 50)
    depth = c2.select_slider("max_depth", [4, 8, 12, 16, 24, None], value=16)
    leaf = c3.slider("min_samples_leaf", 1, 30, 5)
    model = RandomForestClassifier(n_estimators=n, max_depth=depth, min_samples_leaf=leaf,
                                   class_weight="balanced_subsample", n_jobs=-1, random_state=bk.RANDOM_STATE)
    impute, scale = True, None
else:
    lr = c1.select_slider("learning_rate", [0.01, 0.03, 0.05, 0.1, 0.2, 0.3], value=0.1)
    it = c2.slider("max_iter", 50, 500, 200, 50)
    leaves = c3.slider("max_leaf_nodes", 7, 63, 31)
    model = HistGradientBoostingClassifier(learning_rate=lr, max_iter=it, max_leaf_nodes=leaves,
                                           class_weight="balanced", early_stopping=False,
                                           random_state=bk.RANDOM_STATE)
    impute, scale = False, None

threshold = st.slider("Decision threshold", 0.005, 0.995, 0.5, 0.005, format="%.3f")

if st.button("Train model", type="primary"):
    # Same preprocessing as the notebook: the quantile transform is rank-based, so no clipping before it
    steps = [] if scale == "quantile" else [("winsorize", bk.Winsorizer(0.01, 0.99))]
    if impute:
        steps.append(("impute", SimpleImputer(strategy="median")))
    if scale == "robust":
        steps.append(("scale", RobustScaler()))
    elif scale == "quantile":
        steps.append(("scale", QuantileTransformer(output_distribution="normal", random_state=bk.RANDOM_STATE)))
    pipe = Pipeline(steps + [("model", model)])
    with st.spinner("Training..."):
        t0 = time.time()
        pipe.fit(X_train, y_train)
        secs = time.time() - t0
    p = pipe.predict_proba(X_test)[:, 1]
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    st.success(f"Trained in {secs:.1f}s on {len(X_train):,} rows")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Recall", f"{recall_score(y_test, pred):.3f}")
    m2.metric("Precision", f"{precision_score(y_test, pred, zero_division=0):.3f}")
    m3.metric("F1", f"{f1_score(y_test, pred):.3f}")
    m4.metric("ROC-AUC", f"{roc_auc_score(y_test, p):.3f}")
    m5.metric("PR-AUC", f"{average_precision_score(y_test, p):.3f}")
    cm = pd.DataFrame([[tn, fp], [fn, tp]], index=["Actual: healthy", "Actual: bankrupt"],
                      columns=["Predicted: healthy", "Predicted: bankrupt"])
    st.plotly_chart(px.imshow(cm, text_auto=True, color_continuous_scale="Blues", title="Confusion matrix"),
                    width="stretch")
    try:
        ref_name = "Logistic Regression (quantile)" if scale == "quantile" else algo
        ref = load_test_metrics().loc[ref_name]
        st.caption(f"Tuned {ref_name} from the notebook: PR-AUC {ref['PR-AUC']:.3f}, ROC-AUC {ref['ROC-AUC']:.3f}, "
                   f"best params {load_meta()['best_params'][ref_name]}")
    except (FileNotFoundError, KeyError):
        pass
