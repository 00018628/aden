# Predicting Corporate Bankruptcy of Polish Companies

Coursework 1 for **6COSC017C-n Machine Learning and Data Analytics** (WIUT). Student ID: `00018628`

An end-to-end machine learning project: exploratory data analysis, preprocessing, three tuned
classifiers (Logistic Regression in two preprocessing versions, Random Forest, Histogram Gradient
Boosting) and a multi-page Streamlit app.

**Live app:** https://mlda-cw1-00018628.streamlit.app  
**Repository:** https://github.com/00018628/aden

## Dataset

*Polish Companies Bankruptcy* (Tomczak, 2016), UCI Machine Learning Repository,
<https://archive.ics.uci.edu/dataset/365/polish+companies+bankruptcy+data>, licensed CC BY 4.0.
Five ARFF files (one per forecasting horizon, 43,405 records in total), each with 64 financial ratios
and a binary bankruptcy label. The raw files are included in `data/raw/`.

## Project structure

```
├── app/                    Streamlit app (entry point: app/Home.py)
│   ├── Home.py             overview
│   ├── common.py           cached loaders shared by all pages
│   └── pages/              Dashboard, Data Exploration, Preprocessing, Model Training, Evaluation, Prediction
├── data/raw/               the five original ARFF files
├── models/                 trained model + test predictions/metrics (created by the notebook)
├── notebooks/              MLDA_CW1_Polish_Bankruptcy.ipynb
├── reports/figures/        figures saved by the notebook for the report
├── src/bankruptcy.py       data loading, cleaning, feature engineering, Winsorizer (shared code)
├── pyproject.toml, uv.lock exact, locked environment (uv)
├── requirements.txt        pinned dependencies (pip / Streamlit Cloud)
└── Dockerfile              full containerisation of the app
```

## Setup

Python 3.12 or newer is required.

**Option A: uv (exact locked versions, recommended)**

```bash
pip install uv            # once
uv sync                   # creates .venv from uv.lock
uv run jupyter notebook notebooks/MLDA_CW1_Polish_Bankruptcy.ipynb
uv run streamlit run app/Home.py
```

**Option B: pip + venv**

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate     macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook notebooks/MLDA_CW1_Polish_Bankruptcy.ipynb
streamlit run app/Home.py
```

In VS Code: open the folder, select the `.venv` interpreter, open the notebook and choose *Run All*.

**Option C: Docker (app only, no local Python needed)**

```bash
docker build -t mlda-cw1 .
docker run -p 8501:8501 mlda-cw1      # then open http://localhost:8501
```

## Reproducing the results

1. Run the notebook top to bottom (about 80 minutes on a 2-core machine, most of it hyperparameter
   search; faster with more cores).
   It writes the trained model and test-set results to `models/` and figures to `reports/figures/`.
2. Start the app with `streamlit run app/Home.py`.

All randomness uses `random_state=42`, so results are reproducible.

## Deployment (Streamlit Community Cloud)

1. Push this repository to GitHub (including `models/` and `data/raw/`).
2. On <https://share.streamlit.io> choose *New app*, select the repository, branch `main`, and main file
   `app/Home.py`. Under *Advanced settings* choose Python 3.12 or newer.
3. Paste the resulting link at the top of this README.

## Licence

Code: MIT (see `LICENSE`). Data: CC BY 4.0, © the original authors (Tomczak, 2016).

## Use of AI tools

I used Claude (Anthropic, 2026) as an assistant in this project. I chose the dataset and the research question, decided on the preprocessing steps, models and evaluation metrics, ran the notebook and checked every result reported here. Claude helped me debug, revise and write parts of the code (the notebook, `src/bankruptcy.py` and the Streamlit app), helped extend parts of the analysis. 
