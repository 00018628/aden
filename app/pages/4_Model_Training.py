import time

import pandas as pd
import streamlit as st
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline

from common import load_features, load_meta, load_test_metrics, se, sidebar_note, split_years

st.set_page_config(page_title="Model Training", page_icon="🏋️", layout="wide")
sidebar_note()
st.title("🏋️ Model Training")
st.markdown("Train a model with your own hyperparameters on the **same time-based split** as the notebook "
            "(train 2023–2024, test 2025) and compare it with the tuned model.")

df = load_features()
train, test = split_years(df)
n_train = st.select_slider("Training sample size (smaller = faster)", [10_000, 30_000, 60_000, len(train)], value=30_000)
tr = train.sample(n_train, random_state=se.RANDOM_STATE) if n_train < len(train) else train

algo = st.selectbox("Algorithm", ["Logistic Regression", "Random Forest", "Gradient Boosting"])
c1, c2, c3 = st.columns(3)
if algo == "Logistic Regression":
    C = c1.select_slider("C (inverse regularisation)", [0.001, 0.01, 0.1, 1.0, 10.0, 100.0], value=1.0)
    pen = c2.radio("Penalty", ["L2", "L1"], horizontal=True)
    model = LogisticRegression(C=C, l1_ratio=1.0 if pen == "L1" else 0.0, solver="liblinear", max_iter=3000,
                               class_weight="balanced", random_state=se.RANDOM_STATE)
    kind = "linear"
elif algo == "Random Forest":
    n = c1.slider("n_estimators", 50, 300, 150, 50)
    depth = c2.select_slider("max_depth", [6, 12, 20, 30, None], value=20)
    leaf = c3.slider("min_samples_leaf", 1, 30, 5)
    model = RandomForestClassifier(n_estimators=n, max_depth=depth, min_samples_leaf=leaf, max_features=0.3,
                                   max_samples=0.5, class_weight="balanced_subsample", n_jobs=-1, random_state=se.RANDOM_STATE)
    kind = "forest"
else:
    lr = c1.select_slider("learning_rate", [0.02, 0.05, 0.1, 0.2, 0.3], value=0.1)
    it = c2.slider("max_iter (boosting rounds)", 50, 500, 200, 50)
    leaves = c3.slider("max_leaf_nodes", 15, 127, 31)
    model = HistGradientBoostingClassifier(learning_rate=lr, max_iter=it, max_leaf_nodes=leaves, class_weight="balanced",
                                           early_stopping=False, random_state=se.RANDOM_STATE,
                                           categorical_features=[False] * len(se.NUMERIC_FEATURES) + [True] * len(se.CATEGORICAL_FEATURES))
    kind = "boosting"

thr = st.slider("Decision threshold for recall / precision", 0.05, 0.95, 0.5, 0.05)
if st.button("Train and evaluate", type="primary"):
    pipe = Pipeline([("prep", se.make_preprocessor(kind)), ("model", model)])
    t0 = time.time()
    with st.spinner("Training..."):
        pipe.fit(tr[se.FEATURES], tr[se.TARGET])
    p = pipe.predict_proba(test[se.FEATURES])[:, 1]
    pred = (p >= thr).astype(int)
    y = test[se.TARGET]
    res = {"PR-AUC": average_precision_score(y, p), "ROC-AUC": roc_auc_score(y, p),
           "Recall": recall_score(y, pred), "Precision": precision_score(y, pred, zero_division=0)}
    st.success(f"Trained on {len(tr):,} events in {time.time() - t0:.1f}s, evaluated on {len(test):,} events from {se.TEST_YEAR}.")
    k = st.columns(4)
    for col, (name, v) in zip(k, res.items()):
        col.metric(name, f"{v:.3f}")
    try:
        name_map = {"Logistic Regression": "Logistic Regression", "Random Forest": "Random Forest", "Gradient Boosting": "Gradient Boosting"}
        tuned = load_test_metrics().loc[name_map[algo]]
        meta = load_meta()
        st.markdown(f"**Tuned {algo} from the notebook** (full training years, threshold {meta['thresholds'][algo]:.3f}):")
        st.dataframe(pd.DataFrame({"your model": res, "tuned model": {"PR-AUC": tuned["PR-AUC"], "ROC-AUC": tuned["ROC-AUC"],
                                   "Recall": tuned["Recall (TPR)"], "Precision": tuned["Precision"]}}).round(3).T, width="stretch")
        st.caption("Tuned hyperparameters: " + ", ".join(f"{k}={v}" for k, v in meta["best_params"][algo].items()))
    except (FileNotFoundError, KeyError):
        pass
