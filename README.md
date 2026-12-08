# gravity-research

> **Zero-local-data quantitative research, training, backtesting, and automated signal generation framework.**  
> Raw/processed datasets live in **GitHub Releases (Parquet)**, model training runs on **Google Colab (Free T4/L4 GPU)**, and ETL + ONNX CPU inference run autonomously on **GitHub Actions**. Your local machine is used only for code edits and `git push` (<1 GB RAM, 0 MB local market data).

---

## System Architecture

```mermaid
flowchart LR
    subgraph Sources["Free Data Sources"]
        YF["yfinance (US / IN / Crypto)"]
        NSE["NSE Bhavcopy (HTTP ZIP)"]
        FRED["FRED API (Macro)"]
        SIMFIN["SimFin CSV (PIT Fundamentals)"]
        RSS["RSS / GNews"]
    end

    subgraph GHA_ETL["GitHub Actions — daily_etl.yml (CPU)"]
        SETUP["setup job<br/>(Dynamic Matrix + Release Init)"]
        ETL["etl matrix<br/>(Polars ETL + Tech/Micro Features)"]
    end

    subgraph Releases["GitHub Releases & Branches"]
        DATA_REL[("Release: daily-data<br/>*_latest.parquet<br/>features_*_YYYYMMDD.parquet")]
        MODEL_REL[("Release: models<br/>model.onnx<br/>scaler.joblib<br/>feature_list.json")]
        REPORT_REL[("Release: reports<br/>tearsheet.html")]
        SIG_BRANCH[("Branch: signals<br/>signals_latest.csv<br/>signals_YYYYMMDD.csv")]
    end

    subgraph Colab["Google Colab (Free T4 GPU)"]
        DRIVER["run_all_pipeline.ipynb<br/>(or 00 -> 06 modular notebooks)"]
    end

    subgraph GHA_SIG["GitHub Actions — Inference & Reporting"]
        SIGGEN["weekly_signal_gen.yml<br/>(ONNX Runtime CPU)"]
        MONTHLY["monthly_report.yml<br/>(Summary GitHub Issue)"]
    end

    Sources --> SETUP --> ETL --> DATA_REL
    DATA_REL --> DRIVER
    DRIVER --> MODEL_REL
    DRIVER --> REPORT_REL
    MODEL_REL --> SIGGEN
    DATA_REL --> SIGGEN
    SIGGEN --> SIG_BRANCH
    SIG_BRANCH --> MONTHLY
    REPORT_REL --> MONTHLY
```

---

## Repository Layout

| Path | Responsibility | Key Exports / Files |
|---|---|---|
| `configs/` | Declarative YAML configuration | `universe.yaml`, `features.yaml`, `training.yaml`, `simulation.yaml` |
| `data/providers/` | Stateless pure functions returning `pl.DataFrame` | `yfinance_provider.py`, `nse_bhavcopy_provider.py`, `fred_provider.py`, `edgar_provider.py`, `simfin_provider.py`, `news_provider.py`, `universe_provider.py` |
| `data/storage/` | Remote artifact/dataset sync (zero local disk) | `hf_hub_sync.py` (`push_parquet_to_hf`, `pull_parquet_from_hf`, `push_model_bundle_to_hf`) |
| `features/` | Pure Polars expression factor library (no TA-Lib) | `technical.py` (FFD), `microstructure.py`, `cross_sectional.py`, `fundamental.py`, `macro.py`, `alternative.py`, `sentiment_onnx.py`, `_compat.py` |
| `models/zoo/` | Sklearn-API wrappers + ONNX export | `base.py`, `lgbm_model.py`, `catboost_model.py`, `xgboost_model.py`, `torch_mlp.py`, `tabnet_model.py` |
| `models/regime/` | Market regime state estimation | `hmm_regime.py` (`HMMRegimeDetector` via `GaussianHMM`) |
| `models/ensemble/` | Out-of-fold calibrated meta-learning | `stacking.py` (`StackingEnsemble` — Logistic/Ridge/LGBM + Platt calibration) |
| `models/export/` | ONNX serialization, validation, ensemble inference | `onnx_export.py` (`validate_onnx_model`, `run_onnx_inference`, `run_onnx_ensemble_inference`) |
| `simulation/` | Vectorized backtesting, labeling, auditing | `engine.py` (hysteresis + Kelly), `labeling.py` (Triple Barrier + uniqueness), `validation.py` (`CombinatorialPurgedKFold`), `metrics.py`, `auditing.py`, `reporting.py` |
| `feature_pipeline/` | Standalone, zero-Colab inference package | `compute_features.py` (`generate_inference_features`, `generate_universe_inference_features`), `requirements.txt` |
| `research/colab_driver/` | Colab GPU execution drivers | `run_all_pipeline.ipynb` (single-session v2) + `00_setup_env.ipynb` … `06_simulation_analysis.ipynb` |
| `.github/workflows/` | Automated CI/CD pipelines | `daily_etl.yml`, `weekly_signal_gen.yml`, `monthly_report.yml` (includes live IC audit) |
| `tests/unit/` | Offline mocked unit tests | `providers/test_*.py`, `test_technical_features.py`, `test_nextgen_pipeline.py` |

---

## Data Layer & Canonical Schemas

All providers are **stateless** and return canonical **Polars DataFrames** (`data/providers/`).

| Provider | Function | Output Schema | Notes |
|---|---|---|---|
| `yfinance_provider.py` | `fetch_yfinance_data()` | `date (Date), ticker (Utf8), open, high, low, close, volume (Float64)` | Batched (`batch_size=50`), `auto_adjust=True`, multi-threaded |
| `nse_bhavcopy_provider.py` | `fetch_nse_bhavcopy()` | `date, ticker, open, high, low, close, volume` | Fetches `archives.nseindia.com` ZIPs, skips weekends/404 holidays, filters `SERIES == "EQ"`, retries 3× |
| `fred_provider.py` | `fetch_fred_series()` | `date (Date), series_id (Utf8), value (Float64)` | Long-format macro series via `pandas-datareader`; requires `FRED_API_KEY` |
| `simfin_provider.py` | `load_simfin_data()` | SimFin columns + `pit_date (Date)` | Point-in-Time alignment using **Publish Date** (or fiscal date + 90d lag fallback) |
| `news_provider.py` | `fetch_news_rss()` | `date, title, link, source_feed, extracted_tickers` | Parses RSS/Atom XML + regex ticker extraction |
| `universe_provider.py` | `fetch_sp500_tickers()`, `fetch_nifty50_tickers()` | `list[str]` | Fetches Wikipedia S&P 500 / NSE Nifty 50 CSV with fallback to `configs/universe.yaml` |

### Default Universe (`configs/universe.yaml`)
- **US Equities (50):** Mega/large-cap S&P 500 constituents from `2010-01-01`
- **India Equities (50):** Nifty 50 `.NS` constituents from `2010-01-01`
- **Crypto (20):** Major `-USD` pairs (`BTC-USD`, `ETH-USD`, `SOL-USD`, …)
- **Macro (20 FRED IDs):** `DFF`, `DGS2`, `DGS10`, `DGS30`, `T10Y2Y`, `T10Y3M`, `BAMLH0A0HYM2`, `VIXCLS`, `DTWEXBGS`, `CPIAUCSL`, `UNRATE`, `INDPRO`, `UMCSENT`, `PAYEMS`, `FEDFUNDS`, `M2SL`, `WALCL`, `DCOILWTICO`, `GOLDAMGBD228NLBM`, `DEXUSEU`

---

## Feature Engineering (`features/`)

All factor calculations are written in **pure Polars expressions** (`pl.Expr` partitioned `.over("ticker")` after `.sort(["ticker", "date"])`). Rolling window compatibility across Polars versions (`min_samples` vs `min_periods`) is handled dynamically in `features/_compat.py`.

1. **Technical (`features/technical.py`):**
   - `log_return`: $\ln(C_t / C_{t-1})$
   - `realized_vol_{w}` ($w \in \{5, 10, 20, 60, 120, 252\}$): annualized rolling return std ($\times \sqrt{252}$)
   - `rsi_14`: Wilder EWM RSI
   - `macd_line`, `macd_signal`, `macd_histogram`: EMA(12) − EMA(26), EMA(9) signal
   - `bb_middle`, `bb_upper`, `bb_lower`, `bb_pct_b`: 20-day, 2.0σ Bollinger Bands & %B
   - `atr_14`: EWM Average True Range
   - `obv`, `vwap`: On-Balance Volume & cumulative typical-price VWAP
   - `zscore_20`, `momentum_{w}`, `volume_sma_ratio`, `high_low_range`, `close_to_high`, `close_to_low`, `gap`, `fracdiff_close`
2. **Microstructure (`features/microstructure.py`):**
   - `ms_amihud_illiquidity`: rolling $|r_t| / (V_t \cdot P_t) \times 10^6$
   - `ms_roll_spread`: Roll (1984) effective spread $2\sqrt{-\text{Cov}(\Delta P_t, \Delta P_{t-1})}$
   - `ms_volume_bucket`: cumulative volume clock bucket (`vpin_buckets=50`)
   - `ms_kyle_lambda`: rolling $\text{Cov}(\Delta P, \text{SignedVol}) / \text{Var}(\text{SignedVol})$
   - `ms_close_to_vwap`: normalized distance from VWAP
3. **Fundamental (`features/fundamental.py`):**
   - `f_pe`, `f_pb`, `f_ps`, `f_roe`, `f_roa`, `f_debt_equity`, `f_current_ratio`, `f_gross_margin`, `f_operating_margin`, `f_fcf_yield`, `f_ev_ebitda`
   - Joined strictly via backward `join_asof(left_on="date", right_on="pit_date", by="ticker")` to eliminate lookahead bias.
4. **Macro (`features/macro.py`):**
   - `m_yield_curve_slope` (`DGS10 - DGS2`), `m_yield_curve_curvature` (`2*DGS10 - DGS2 - DGS30`), `m_vix_zscore`, `m_real_rate` (`DGS10 - CPI_YoY`), `m_ted_spread_proxy` (`DGS2 - DFF`), `m_dollar_momentum`
   - Joined via backward `join_asof` on date.
5. **Alternative (`features/alternative.py`):**
   - Rolling ticker sentiment & news volume aggregation (`alt_sentiment_ma`, `alt_news_volume`, `alt_gtrends` placeholder).

---

## Modeling, Validation & ONNX Export (`models/`, `simulation/`)

### Validation & Labeling
- **Triple Barrier Labeling (`configs/training.yaml`):** Volatility-scaled profit-take (`1.5×`) / stop-loss (`1.0×`) barriers over a `20`-day holding horizon (`realized_vol_20`).
- **Combinatorial Purged K-Fold (`simulation/validation.py`):** `CombinatorialPurgedKFold(n_splits=5, n_test_groups=2, purge_gap=10, embargo_pct=0.01)` generates $\binom{5}{2} = 10$ leakage-free splits with boundary purging and post-test embargo.
- **Regime Detection (`models/regime/hmm_regime.py`):** 3-state `GaussianHMM` fit on market volatility (`HMMRegimeDetector`).

### Model Zoo & ONNX Contract
- **Wrappers (`models/zoo/`):** Unified `BaseModel` (`fit`, `predict`, `predict_proba`, `feature_importance`, `to_onnx`) for `LGBMModel`, `CatBoostModel`, `XGBoostModel`, and `TabNetModel`.
- **Stacking (`models/ensemble/stacking.py`):** `StackingEnsemble` trains a `ridge` or `lgbm` meta-learner on OOF probability predictions.
- **ONNX Serialization (`models/export/onnx_export.py`):**
  - `LGBMModel` / `XGBoostModel` export via `onnxmltools` (`onnxmltools.convert.common.data_types.FloatTensorType`, `target_opset=13`).
  - `CatBoostModel` exports via native `save_model(..., format="onnx")`.
  - `run_onnx_inference()` and `weekly_signal_gen.yml` automatically handle `zipmap=True` (`list[dict]`), `zipmap=False` (`(N, 2)` float array), and scalar outputs (`(N,)`).

### Backtesting & Statistical Significance (`simulation/`)
- **VectorBT Engine (`simulation/engine.py`):** `run_backtest()` aligns OHLCV prices and signals on a `DatetimeIndex`, applies per-asset transaction costs (`spread_bps/2 + slippage_bps + commission + stt`), and runs `vbt.Portfolio.from_signals(..., size_type="percent")`.
- **Statistical Metrics (`simulation/metrics.py`):**
  - `probabilistic_sharpe_ratio()` (Bailey & López de Prado, 2012) — adjusts for skewness and kurtosis.
  - `deflated_sharpe_ratio()` (Bailey & López de Prado, 2014) — corrects for multiple-testing bias across `n_trials`.
  - `monte_carlo_simulation()` — 1,000-path wealth & drawdown distribution.
  - `factor_exposure()` — OLS alpha, factor betas, $R^2$, residual volatility.
- **Tearsheets (`simulation/reporting.py`):** `compute_summary_metrics()` + `generate_tearsheet()` (QuantStats HTML).

---

## Standalone Inference Pipeline (`feature_pipeline/`)

`feature_pipeline/` is self-contained with zero Colab/training dependencies (`polars`, `numpy`, `onnxruntime`, `scikit-learn`, `joblib`).

```python
from feature_pipeline.compute_features import generate_inference_features

x = generate_inference_features(
    ticker="AAPL",
    target_date="2026-12-04",
    raw_data_dict=ohlcv_dict_or_polars_df,
    feature_list_path="feature_list.json",
)  # -> np.ndarray shape (1, n_features), dtype float32
```

Enforces strict `date <= target_date` filtering to prevent lookahead at inference time and matches the exact feature order stored in `feature_list.json`.

---

## CI/CD Workflows (`.github/workflows/`)

### Required Repository Secrets
- `FRED_API_KEY`: Free FRED API key (optional; `macro` job skips gracefully if unset).
- `GH_PAT`: Classic GitHub Personal Access Token with `repo` scope (falls back to `GITHUB_TOKEN` when unset; used for Release uploads, private Colab downloads, and `signals` branch pushes).

### Schedules & Artifacts
| Workflow | Trigger | Job Flow | Outputs |
|---|---|---|---|
| `daily_etl.yml` | Push to `main`, Weekdays `06:00 UTC`, `workflow_dispatch` | `setup` creates dynamic matrix & `daily-data` release → `etl` fetches OHLCV/macro + computes technical & microstructure features | `{asset}_latest.parquet`, `features_{asset}_latest.parquet`, `features_{asset}_YYYYMMDD.parquet` in Release `daily-data` |
| `weekly_signal_gen.yml` | Sundays `06:00 UTC`, `workflow_dispatch` | Downloads Release `models` + `*_latest.parquet` → runs `generate_inference_features()` + `onnxruntime` CPU inference | `signals_YYYYMMDD.csv` (30-day GH Artifact) + committed to `signals` branch (`signals/signals_latest.csv`) |
| `monthly_report.yml` | 1st of month `08:00 UTC`, `workflow_dispatch` | Downloads Release `reports` HTMLs + reads `origin/signals:signals/signals_latest.csv` | Opens a `Monthly Research Summary` GitHub Issue |

---

## Usage Guide

### 1. Local Verification (< 1 GB RAM, No Market Data)
```bash
git clone https://github.com/<USERNAME>/Gravity-Research.git
cd Gravity-Research
pip install -r requirements-gha.txt pytest
pytest tests/unit -v
```

### 2. Google Colab Training (Free T4 GPU)
Add Colab Secrets **`GITHUB_USER`** and **`GH_TOKEN`**, then open [`research/colab_driver/run_all_pipeline.ipynb`](research/colab_driver/run_all_pipeline.ipynb) on a **T4 GPU** runtime and click **Runtime → Run all**:
- Uses `/content/data` (Colab VM disk) for Parquet files so Google Drive only stores `model.onnx`, `scaler.joblib`, `feature_list.json`, and `tearsheet.html`.
- Runs Setup → Rank IC EDA → Triple Barrier + HMM → Optuna + CPCV → ONNX Export & Validation → Release `models` Upload → VectorBT OOS Backtest & Tearsheet in **one GPU session**.
- Disconnect the Colab runtime (**Runtime → Disconnect and delete runtime**) when done to preserve free GPU quota.

---

## License

MIT
