# gravity-research

> **Zero-local-data quantitative research framework.** All data lives in GitHub Releases (Parquet), training runs on Google Colab (Free GPU), and signals are generated via GitHub Actions.

## Architecture

```mermaid
flowchart LR
    subgraph Sources["Data Sources"]
        YF[yfinance]
        NSE[NSE Bhavcopy]
        FRED[FRED API]
        RSS[RSS/GNews]
    end

    subgraph GHA_ETL["GitHub Actions (CPU)"]
        ETL[Daily ETL Matrix]
    end

    subgraph Storage["GitHub Releases"]
        PQ[(Parquet Files)]
        ONNX[(model.onnx)]
        SIG[(signals.csv)]
    end

    subgraph Colab["Google Colab (Free T4 GPU)"]
        FE[Feature Engineering]
        TRAIN[Model Training]
        VAL[CPCV Validation]
        EXP[ONNX Export]
    end

    subgraph GHA_SIG["GitHub Actions (CPU)"]
        SIGGEN[Weekly Signal Gen]
    end

    Sources --> GHA_ETL --> PQ
    PQ --> Colab
    Colab --> ONNX
    ONNX --> GHA_SIG --> SIG
```

## Quick Start

### Local Setup (< 1GB RAM, no data stored)

```bash
git clone https://github.com/YOUR_USERNAME/gravity-research.git
cd gravity-research
pip install -r requirements-gha.txt
pytest tests/unit -v
```

### Colab Setup

1. Open `research/colab_driver/00_setup_env.ipynb` in Google Colab
2. Update `REPO_URL` with your GitHub repo URL
3. Run all cells — it mounts Drive, installs deps, clones repo, and downloads latest Parquet data

### GitHub Actions Setup

1. **Secrets Required:**
   - `FRED_API_KEY` — Free from [FRED](https://fred.stlouisfed.org/docs/api/api_key.html) (email only, no CC)
   - `GH_PAT` — Classic PAT with `repo` scope (for Release uploads and signals branch push)

2. **Workflows:**
   - `daily_etl.yml` — Runs weekdays 6am UTC, fetches OHLCV data for all asset classes
   - `weekly_signal_gen.yml` — Runs Sundays 6am UTC, generates signals from ONNX model
   - `monthly_report.yml` — Runs 1st of month, creates performance summary Issue

## Data Pipeline

| Asset Class | Source | Update Freq | Format |
|---|---|---|---|
| US Equity (50) | yfinance | Daily | Parquet |
| India Equity (50) | yfinance / NSE Bhavcopy | Daily | Parquet |
| Crypto (20) | yfinance | Daily | Parquet |
| Macro (20 series) | FRED API | Daily | Parquet |

All data stored as GitHub Releases under tag `daily-data`. **Zero data on local disk.**

## Feature Engineering

- **Technical:** 20+ factors (RSI, MACD, Bollinger Bands, ATR, OBV, VWAP, Z-Score, momentum, volume ratios)
- **Fundamental:** P/E, P/B, EV/EBITDA, ROE, margins (PIT-aligned via asof join)
- **Macro:** Yield curve slope/curvature, VIX Z-score, real rates, dollar momentum
- **Alternative:** FinBERT sentiment (placeholder), Google Trends
- **Microstructure:** Amihud illiquidity, Roll spread, VPIN, Kyle's lambda

All computations use **pure Polars expressions** — no pandas, no TA-Lib.

## Model Training

Runs exclusively on Google Colab (Free T4/L4 GPU):

1. **Labels:** Triple Barrier Method (mlfinlab) with meta-labeling
2. **Models:** LightGBM, CatBoost, XGBoost, TabNet (sklearn-API wrappers)
3. **Tuning:** Optuna (100 trials, TPE sampler)
4. **Validation:** Combinatorial Purged K-Fold (CPCV) with embargo
5. **Ensemble:** Stacking with Ridge/LGBM meta-learner on OOF predictions
6. **Regime:** HMM (3 states) on volatility + yield curve + VIX
7. **Export:** ONNX format → GitHub Release "models"

## Simulation

- **Engine:** VectorBT with custom cost models per asset class
- **Metrics:** Probabilistic Sharpe Ratio, Deflated Sharpe, Monte Carlo, Factor Attribution
- **Tearsheet:** QuantStats HTML report

## Output Artifacts

| Artifact | Location | Format |
|---|---|---|
| `model.onnx` | GH Release "models" | ONNX |
| `scaler.joblib` | GH Release "models" | Joblib |
| `signals.csv` | GH Artifact + signals branch | CSV |
| `tearsheet.html` | GH Release "reports" | HTML |
| `feature_pipeline/` | Repo directory | Python package |

## Stack

- Python 3.11 | Polars | LightGBM | CatBoost | XGBoost | PyTorch
- ONNX Runtime | VectorBT | mlfinlab | Optuna
- GitHub Actions (CI/CD) | Google Colab (Training)

## License

MIT
