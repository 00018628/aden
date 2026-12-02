import streamlit as st
import plotly.express as px

from common import load_raw, load_meta, load_test_metrics, sidebar_note, LABELS

st.set_page_config(page_title="Bankruptcy Prediction", page_icon="📉", layout="wide")
sidebar_note()

st.title("📉 Predicting Corporate Bankruptcy")
st.markdown(
    """
**Business question:** can we tell, from a company's financial ratios, whether it will go bankrupt
in the next 1–5 years? Lenders, investors and suppliers need an early warning of default risk.
Missing a bankruptcy costs far more than a false alarm, so the models are tuned to catch as many
failing companies as possible.

**Data:** *Polish Companies Bankruptcy* (Tomczak, 2016), UCI Machine Learning Repository, CC BY 4.0.
Five files, one per forecasting horizon, 64 financial ratios per company.
"""
)

df = load_raw()
c1, c2, c3, c4 = st.columns(4)
c1.metric("Company-year records", f"{len(df):,}")
c2.metric("Financial ratios", "64")
c3.metric("Bankruptcy rate", f"{df['class'].mean():.1%}")
c4.metric("Rows with missing values", f"{df.filter(like='Attr').isna().any(axis=1).mean():.0%}")

left, right = st.columns(2)
with left:
    rate = df.groupby("horizon")["class"].mean().mul(100).reset_index()
    fig = px.bar(rate, x="horizon", y="class", labels={"horizon": "Years until outcome", "class": "% bankrupt"},
                 title="Bankruptcy rate rises as the outcome gets closer", color_discrete_sequence=["#C44E52"])
    fig.update_xaxes(autorange="reversed", dtick=1)
    st.plotly_chart(fig, width="stretch")
with right:
    counts = df["class"].map(LABELS).value_counts().reset_index()
    fig = px.pie(counts, names="class", values="count", hole=0.5, title="Class balance",
                 color="class", color_discrete_map={"Not bankrupt": "#4C72B0", "Bankrupt": "#C44E52"})
    st.plotly_chart(fig, width="stretch")

try:
    meta = load_meta()
    metrics = load_test_metrics()
    best = meta["best_model"]
    st.subheader(f"Final model: {best}")
    m = metrics.loc[best]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Recall (bankruptcies caught)", f"{m['Recall (TPR)']:.1%}")
    k2.metric("Precision", f"{m['Precision']:.1%}")
    k3.metric("ROC-AUC", f"{m['ROC-AUC']:.3f}")
    k4.metric("PR-AUC", f"{m['PR-AUC']:.3f}")
except FileNotFoundError:
    st.warning("Model artefacts not found. Run the notebook first to create the `models/` folder.")

st.markdown(
    """
### Pages
1. **Dashboard** — KPIs and linked charts, filtered by horizon, model and decision threshold
2. **Data Exploration** — distributions, missing values, correlations, filters by horizon
3. **Preprocessing** — try clipping, imputation and scaling choices and see their effect
4. **Model Training** — train a model yourself with your own hyperparameters and preprocessing
5. **Evaluation** — compare the tuned models (two Logistic Regression versions, Random Forest, Gradient Boosting) and move the decision threshold
6. **Prediction** — score a company (manual input or CSV upload)
"""
)
