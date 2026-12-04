# Predicting Damage from US Storm Event Reports

Coursework 1 for **6COSC017C-n Machine Learning and Data Analytics** (WIUT). Student ID: `00018628`

An end-to-end machine learning project: exploratory data analysis, preprocessing, three tuned
classifiers (Logistic Regression, Random Forest, Histogram Gradient Boosting) that predict whether a
reported storm event caused property or crop damage, and a multi-page Streamlit app.

**Live app:** https://mlda-cw1-00018628.streamlit.app  
**Repository:** https://github.com/00018628/aden

## Dataset

NOAA *Storm Events Database*, NOAA National Centers for Environmental Information, bulk CSV release of
19 November 2026: <https://www.ncei.noaa.gov/pub/data/swdi/stormevents/csvfiles/>. US government work,
public domain. Eight gzipped files are included in `data/raw/`:

- `StormEvents_details-ftp_v1.0_d{2023,2024,2025,2026}_c20261119.csv.gz` — one row per event (51 columns)
- `StormEvents_locations-ftp_v1.0_d{2023,2024,2025,2026}_c20261119.csv.gz` — points on each event's path

The yearly files are stacked (union) and the two file types are joined on `EVENT_ID`.

## Project structure

```
├── app/                    Streamlit app (entry point: app/Home.py)
│   ├── Home.py             overview
│   ├── common.py           cached loaders shared by all pages
│   └── pages/              Dashboard, Data Exploration, Preprocessing, Model Training, Evaluation, Prediction
├── data/raw/               the eight original NOAA files
├── models/                 trained model + test predictions/metrics (created by the notebook)
├── notebooks/              MLDA_CW1_Storm_Damage.ipynb
├── reports/figures/        figures saved by the notebook for the report
├── src/stormevents.py      loading, join, target, cleaning, feature engineering, preprocessing (shared code)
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
uv run jupyter notebook notebooks/MLDA_CW1_Storm_Damage.ipynb
uv run streamlit run app/Home.py
```

**Option B: pip + venv**

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate     macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook notebooks/MLDA_CW1_Storm_Damage.ipynb
streamlit run app/Home.py
```

**Option C: Docker (app only, no local Python needed)**

```bash
docker build -t mlda-cw1 .
docker run -p 8501:8501 mlda-cw1      # then open http://localhost:8501
```

## Reproducing the results

1. Run the notebook top to bottom (about 25 minutes on a 2-core machine, most of it hyperparameter search).
   It writes the trained model and test results to `models/` and figures to `reports/figures/`.
2. Start the app with `streamlit run app/Home.py`.

All randomness uses `random_state=42`, so results are reproducible.

## Deployment (Streamlit Community Cloud)

1. Push this repository to GitHub (including `models/` and `data/raw/`).
2. On <https://share.streamlit.io> choose *New app*, select the repository, branch `main`, and main file
   `app/Home.py`. Under *Advanced settings* choose Python 3.12 or newer.

## Licence

Code: MIT (see `LICENSE`). Data: NOAA Storm Events Database, US government work in the public domain.

## Use of AI tools
Use of AI tools. In this project I employed Claude (Anthropic, 2026) as an assistant. I selected
the data set and the research question, determined the pre-processing, the model, and the
evaluation; executed the notebook and verified all the results reported here. Claude helped me
debug, revise and write parts of the code (the notebook, src/stormevents.py and the
Streamlit app), helped extend with some parts of the analysis.
