# End-to-End Revenue Intelligence & Customer Retention System

Deployable implementation of the 7th-semester B.Tech (AI & Data Science) Minor Project by **Govind** (GGSIPU / ADGIPS, 2026).

## Architecture (Modules M1–M8)
- **M1 (`src/ingest.py`)**: Loads CSV/XLSX Online Retail II transaction files, validates schema, logs SHA-256 checksum.
- **M2 (`src/clean.py`)**: Applies rules **R1–R7** (deduplication, standardisation, cancellation flagging, invalid price/qty removal, non-product filtering, guest checkout handling, string normalisation) with full audit logging.
- **M3 (`src/warehouse.py`)**: Builds a **SQLite star schema** (`fact_sales`, `dim_customer`, `dim_product`, `dim_date`, `customer_scores`) with indexes.
- **M4 (`src/features.py`)**: Constructs **leakage-free temporal snapshots** (90-day churn window, 180-day active base, 90-day purge gap, R8 99.5th-percentile winsorisation, RFM + rhythm/trend/basket/return features).
- **M5 (`src/kpi.py`, `src/forecast.py`, `src/rfm.py`, `src/clv.py`)**:
  - Revenue KPIs (Net Revenue, AOV, Repeat Rate by Month/Country/Product)
  - Weekly Revenue Forecasting (Seasonal Naive vs. Holt-Winters ETS vs. SARIMA)
  - RFM Quintile Scoring & K-Means Behavioral Segmentation
  - 12-Month CLV via BG/NBD + Gamma-Gamma (`lifetimes`, with Empirical Bayes fallback)
- **M6 (`src/churn.py`)**: Recency baseline vs. Logistic Regression, Random Forest, and XGBoost with **isotonic calibration**, ROC/PR/Calibration/Cumulative Gains curves, and **SHAP** global/local explanations.
- **M7 (`src/decision.py`)**: Ranks customers by **Expected Retention Value** ($ERV = p_{churn} \times CLV_{12m} \times s - c$), assigns 4 priority classes (*Save now*, *Nurture*, *Low-cost win-back*, *Monitor*), and simulates budget-constrained campaigns.
- **M8 (`app/dashboard.py`)**: 6-page interactive **Streamlit + Plotly** dashboard with CSV export.

## Quick Start (Local)
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 1. Run the batch pipeline (uses built-in sample generator if UCI file is not yet placed in data/raw/)
python run_pipeline.py --config config.yaml

# 2. Run automated tests
pytest -v

# 3. Launch the interactive dashboard
streamlit run app/dashboard.py
```

## Using the Full UCI Online Retail II Dataset
1. Download `online_retail_II.xlsx` from [UCI ML Repository (ID 502)](https://archive.ics.uci.edu/dataset/502/online+retail+ii).
2. Place it in `data/raw/online_retail_II.xlsx` and update `paths.raw_data` in `config.yaml` to `"data/raw/online_retail_II.xlsx"`.
3. Re-run `python run_pipeline.py --config config.yaml`.

## Deployment Options
### Option A: Streamlit Community Cloud (Free, 2 minutes)
1. Push this repository to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io), connect your repo, and set **Main file path** to `app/dashboard.py`.
3. Click **Deploy** — the app automatically initializes the SQLite warehouse and models on first boot if artifacts aren't committed.

### Option B: Docker
```bash
docker build -t revenue-retention-app .
docker run -p 8501:8501 revenue-retention-app
```
Open `http://localhost:8501`.
