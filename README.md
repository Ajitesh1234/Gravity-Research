**Live app:** https://gravity-research.streamlit.app/

Result: after leakage fixes, point-in-time retraining and a one-shot test on 2015-2025,
the models show no statistically significant edge over an equal-weight S&P 500 portfolio
(see docs/EXPERIMENTS.md). The point of this repo is the evaluation framework that makes
that answer trustworthy. Research only.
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
| `edgar_provider.py` | `fetch_sec_edgar_fundamentals()` | `ticker, pit_date (Date), revenue, net_income, gross_profit, ...` | Free SEC XBRL Company Facts API (`data.sec.gov`) aligned strictly on SEC `filed` date |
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
   - `macd_line`, `macd_signal`, `macd_histogram`: close-normalized EMA(12) − EMA(26), EMA(9) signal
   - `bb_middle`, `bb_upper`, `bb_lower`, `bb_pct_b`: 20-day, 2.0σ Bollinger Bands & %B
   - `atr_14`: close-normalized EWM Average True Range
   - `obv`, `obv_zscore_20`, `vwap`, `close_to_vwap`: bounded 20-day rolling OBV & VWAP (start-date invariant after warmup)
   - `zscore_20`, `momentum_{w}`, `volume_sma_ratio`, `high_low_range`, `close_to_high`, `close_to_low`, `gap`, `fracdiff_close` (Fixed-Width Fractional Differentiation on $\ln(\text{close})$, $d=0.4$)
2. **Microstructure (`features/microstructure.py`):**
   - `ms_amihud_illiquidity`: rolling $|r_t| / (V_t \cdot P_t) \times 10^6$
   - `ms_roll_spread`: Roll (1984) effective spread $2\sqrt{-\text{Cov}(\Delta P_t, \Delta P_{t-1})}$
   - `ms_volume_bucket`: causal 60-day trailing rolling-max quantized volume intensity (`0..49`)
   - `ms_kyle_lambda`: rolling $\text{Cov}(\Delta P, \text{SignedVol}) / \text{Var}(\text{SignedVol})$
   - `ms_close_to_vwap`: normalized distance from 20-day rolling VWAP
3. **Cross-Sectional (`features/cross_sectional.py`):**
   - `cs_beta_60`, `cs_idio_vol_20`, `cs_risk_adj_mom_20/60`, `cs_zscore_ret_1d`, and per-date centered ranks (`cs_rank_mom_20`, `cs_rank_mom_60`, `cs_rank_vol_20`, `cs_rank_rsi_14`, `cs_rank_volume_ratio`, `cs_rank_amihud`)
4. **Fundamental (`features/fundamental.py`):**
   - `f_pe`, `f_pb`, `f_ps`, `f_roe`, `f_roa`, `f_debt_equity`, `f_current_ratio`, `f_gross_margin`, `f_operating_margin`, `f_fcf_yield`, `f_ev_ebitda`, `f_gross_profitability`, `f_sloan_accruals`
   - Joined strictly via backward `join_asof(left_on="date", right_on="pit_date", by="ticker")` to eliminate lookahead bias.
5. **Macro (`features/macro.py`):**
   - `m_yield_curve_slope` (`DGS10 - DGS2`), `m_yield_curve_curvature` (`2*DGS10 - DGS2 - DGS30`), `m_vix_zscore`, `m_real_rate` (`DGS10 - CPI_YoY`), `m_ted_spread_proxy` (`DGS2 - DFF`), `m_dollar_momentum`
   - Joined via backward `join_asof` on date.
6. **Alternative (`features/alternative.py`, `features/sentiment_onnx.py`):**
   - `alt_sentiment_ma`, `alt_news_volume` scored via INT8 FinBERT ONNX (`FinBERTOnnxScorer`) or deterministic financial-lexicon fallback; `alt_gtrends` placeholder.

---

## Modeling, Validation & ONNX Export (`models/`, `simulation/`)

### Validation & Labeling
- **Triple Barrier Labeling (`simulation/labeling.py`):** Path-dependent daily high/low first-touch scan over `max_holding_days=20` with profit-take (`1.5×`) / stop-loss (`1.0×`), cross-sectional median excess-return adjustment, and concurrency-based `sample_weight`.
- **Combinatorial Purged K-Fold (`simulation/validation.py`):** `CombinatorialPurgedKFold.from_training_config()` enforces `purge_gap >= max_holding_days` (`20` trading days), splits strictly by trading **date** (never splitting one date across train/test), and applies post-test embargo.
- **Regime Detection (`models/regime/hmm_regime.py`):** Causal forward-only filtered 3-state `GaussianHMM` (`predict_filtered_proba`, `expanding_refit_filter`) over `[realized_vol_20, m_yield_curve_slope, m_vix_zscore]`.

### Model Zoo & ONNX Contract
- **Wrappers (`models/zoo/`):** Unified `BaseModel` (`fit`, `predict`, `predict_proba`, `feature_importance`, `to_onnx`) for `LGBMModel`, `CatBoostModel`, `XGBoostModel`, `TorchMLPModel`, and `TabNetModel`.
- **Stacking (`models/ensemble/stacking.py`):** `StackingEnsemble` supports `logistic`, `ridge`, or `lgbm` meta-learners with Platt calibration and `export_blend_config()`.
- **ONNX Serialization (`models/export/onnx_export.py`):**
  - `LGBMModel` / `XGBoostModel` export via `onnxmltools` (`onnxmltools.convert.common.data_types.FloatTensorType`, `target_opset=13`).
  - `CatBoostModel` exports via native `save_model(..., format="onnx")`; `TorchMLPModel` exports with `dynamo=False` compatibility.
  - `run_onnx_inference()` and `run_onnx_ensemble_inference()` handle `zipmap=True` (`list[dict]`), `zipmap=False` (`(N, 2)` float array), and scalar outputs (`(N,)`).

### Backtesting & Statistical Significance (`simulation/`)
- **Next-Open Engine (`simulation/engine.py`):** `run_backtest()` executes day-$t$ signals at `open[t+1]` with per-asset spread, commission, taxes (`STT`, `GST`, `stamp_duty`), Amihud/dollar-volume liquidity slippage, overnight gap-risk penalty, hysteresis buffering, and volatility-targeted fractional Kelly sizing.
- **Statistical Metrics (`simulation/metrics.py`):**
  - `probabilistic_sharpe_ratio()` (Pearson kurtosis `fisher=False`, Bailey & López de Prado, 2012)
  - `deflated_sharpe_ratio()` (Bailey & López de Prado, 2014)
  - `probability_of_backtest_overfitting()` (CSCV, Bailey et al., 2017)
  - `whites_reality_check()` & `hansens_spa_test()` (stationary bootstrap)
  - `monte_carlo_simulation()` & `factor_exposure()`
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
| `weekly_signal_gen.yml` | Sundays `06:00 UTC`, `workflow_dispatch` | Downloads Release `models` + `*_latest.parquet` → runs `generate_universe_inference_features()` + `run_onnx_ensemble_inference()` | `signals_YYYYMMDD.csv` (30-day GH Artifact) + committed to `signals` branch (`signals/signals_latest.csv`) |
| `monthly_report.yml` | 1st of month `08:00 UTC`, `workflow_dispatch` | Downloads Release `reports` HTMLs + runs `audit_live_signals()` against `origin/signals` | Opens a `Monthly Research Summary` GitHub Issue |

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

## Limitations & Research Disclaimers

1. **Survivorship Bias (Tier A Static Universes):** `configs/universe.yaml` evaluates 50 surviving US equities and 50 surviving Nifty 50 equities backfilled to `2010-01-01`. Delisted, acquired, or bankrupt constituents are absent from free `yfinance` feeds, so absolute long-only backtest returns are positively biased relative to point-in-time historical membership.
2. **Adjusted-Close & Corporate-Action Backfill:** `yfinance` `auto_adjust=True` retroactively adjusts historical OHLC prices for splits and dividends; micro-cap liquidity and historical tick-size constraints are approximated only via Amihud/gap penalties.
3. **Free-Tier Data & Rate Limits:** NSE Bhavcopy archives and SEC EDGAR endpoints impose rate limits and occasional schema shifts (e.g., NSE UDiFF format); FRED `macro` skips gracefully if `FRED_API_KEY` is absent.
4. **No Short-Borrow / Margin Modeling in Default Sim:** Default long/flat hysteresis simulation models equity transaction costs, taxes, and overnight gap penalties, but does not model stock-loan availability or margin calls.
5. **Research Only:** Nothing in this repository constitutes financial, investment, or tax advice. All signals and backtests are strictly for quantitative research.

---

## License

MIT
