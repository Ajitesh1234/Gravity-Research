"""Standalone inference feature pipeline.

Self-contained pure-Polars feature extraction matching ``features/technical.py``
output schema with zero Colab or training-stack dependencies.
"""

from __future__ import annotations

import inspect
import json
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

_MIN_KEY = "min_samples" if "min_samples" in inspect.signature(pl.Expr.rolling_mean).parameters else "min_periods"


def _min_kw(n: int) -> dict[str, int]:
    return {_MIN_KEY: n}

DEFAULT_TECHNICAL_CONFIG: dict[str, Any] = {
    "windows": [5, 10, 20, 60, 120, 252],
    "rsi_period": 14,
    "macd": {"fast": 12, "slow": 26, "signal": 9},
    "bb_period": 20,
    "bb_std": 2.0,
    "atr_period": 14,
    "zscore_window": 20,
    "volume_sma_window": 20,
}

OHLCV_BASE_COLS = {"date", "ticker", "open", "high", "low", "close", "volume"}


def _compute_technical_polars(df: pl.DataFrame, config: dict[str, Any]) -> pl.DataFrame:
    """Pure Polars technical feature computation matching features/technical.py schema."""
    windows: list[int] = config.get("windows", [5, 10, 20, 60, 120, 252])
    rsi_period: int = config.get("rsi_period", 14)
    macd_cfg = config.get("macd", {"fast": 12, "slow": 26, "signal": 9})
    if isinstance(macd_cfg, list):
        macd_fast, macd_slow, macd_signal = macd_cfg[0], macd_cfg[1], macd_cfg[2]
    else:
        macd_fast = macd_cfg.get("fast", 12)
        macd_slow = macd_cfg.get("slow", 26)
        macd_signal = macd_cfg.get("signal", 9)
    bb_period: int = config.get("bb_period", 20)
    bb_std: float = config.get("bb_std", 2.0)
    atr_period: int = config.get("atr_period", 14)
    zscore_window: int = config.get("zscore_window", 20)
    vol_sma_window: int = config.get("volume_sma_window", 20)

    df = df.sort(["ticker", "date"])

    # Precompute previous close once to avoid nested .over("ticker") expressions
    df = df.with_columns(
        pl.col("close").shift(1).over("ticker").alias("_prev_close")
    )

    # 1. Log Returns
    df = df.with_columns(
        (pl.col("close") / pl.col("_prev_close")).log().alias("log_return")
    )

    # 2. Realized Volatility (annualized)
    for w in windows:
        df = df.with_columns(
            (
                pl.col("log_return")
                .rolling_std(window_size=w, **_min_kw(max(2, w // 2)))
                .over("ticker")
                * (252**0.5)
            ).alias(f"realized_vol_{w}")
        )

    # 3. RSI (Wilder's)
    df = df.with_columns(
        pl.col("log_return").clip(lower_bound=0).alias("_gain"),
        (-pl.col("log_return").clip(upper_bound=0)).alias("_loss"),
    )
    df = df.with_columns(
        pl.col("_gain").ewm_mean(span=rsi_period, ignore_nulls=True).over("ticker").alias("_avg_gain"),
        pl.col("_loss").ewm_mean(span=rsi_period, ignore_nulls=True).over("ticker").alias("_avg_loss"),
    )
    df = df.with_columns(
        (100 - 100 / (1 + pl.col("_avg_gain") / pl.col("_avg_loss").clip(lower_bound=1e-10))).alias(
            f"rsi_{rsi_period}"
        )
    )
    df = df.drop(["_gain", "_loss", "_avg_gain", "_avg_loss"])

    # 4. MACD
    df = df.with_columns(
        pl.col("close").ewm_mean(span=macd_fast, ignore_nulls=True).over("ticker").alias("_ema_fast"),
        pl.col("close").ewm_mean(span=macd_slow, ignore_nulls=True).over("ticker").alias("_ema_slow"),
    )
    df = df.with_columns((pl.col("_ema_fast") - pl.col("_ema_slow")).alias("macd_line"))
    df = df.with_columns(
        pl.col("macd_line").ewm_mean(span=macd_signal, ignore_nulls=True).over("ticker").alias("macd_signal")
    )
    df = df.with_columns((pl.col("macd_line") - pl.col("macd_signal")).alias("macd_histogram"))
    df = df.drop(["_ema_fast", "_ema_slow"])

    # 5. Bollinger Bands
    df = df.with_columns(
        pl.col("close").rolling_mean(window_size=bb_period, **_min_kw(1)).over("ticker").alias("bb_middle"),
        pl.col("close").rolling_std(window_size=bb_period, **_min_kw(2)).over("ticker").alias("_bb_std"),
    )
    df = df.with_columns(
        (pl.col("bb_middle") + bb_std * pl.col("_bb_std")).alias("bb_upper"),
        (pl.col("bb_middle") - bb_std * pl.col("_bb_std")).alias("bb_lower"),
    )
    df = df.with_columns(
        (
            (pl.col("close") - pl.col("bb_lower"))
            / (pl.col("bb_upper") - pl.col("bb_lower")).clip(lower_bound=1e-10)
        ).alias("bb_pct_b")
    )
    df = df.drop(["_bb_std"])

    # 6. ATR
    df = df.with_columns(
        pl.max_horizontal(
            pl.col("high") - pl.col("low"),
            (pl.col("high") - pl.col("_prev_close")).abs(),
            (pl.col("low") - pl.col("_prev_close")).abs(),
        ).alias("_true_range")
    )
    df = df.with_columns(
        pl.col("_true_range")
        .ewm_mean(span=atr_period, ignore_nulls=True)
        .over("ticker")
        .alias(f"atr_{atr_period}")
    )
    df = df.drop(["_true_range"])

    # 7. OBV
    df = df.with_columns(
        pl.when(pl.col("close") > pl.col("_prev_close"))
        .then(pl.col("volume"))
        .when(pl.col("close") < pl.col("_prev_close"))
        .then(-pl.col("volume"))
        .otherwise(0.0)
        .alias("_obv_delta")
    )
    df = df.with_columns(
        pl.col("_obv_delta").cum_sum().over("ticker").alias("obv")
    )
    df = df.drop(["_obv_delta"])

    # 8. VWAP
    df = df.with_columns(
        (
            ((pl.col("high") + pl.col("low") + pl.col("close")) / 3 * pl.col("volume")).cum_sum().over("ticker")
            / pl.col("volume").cum_sum().over("ticker").clip(lower_bound=1)
        ).alias("vwap")
    )

    # 9. Z-Score
    df = df.with_columns(
        (
            (
                pl.col("close")
                - pl.col("close").rolling_mean(window_size=zscore_window, **_min_kw(1)).over("ticker")
            )
            / pl.col("close")
            .rolling_std(window_size=zscore_window, **_min_kw(2))
            .over("ticker")
            .clip(lower_bound=1e-10)
        ).alias(f"zscore_{zscore_window}")
    )

    # 10. Price Momentum
    for w in windows:
        df = df.with_columns(
            (pl.col("close") / pl.col("close").shift(w).over("ticker") - 1).alias(f"momentum_{w}")
        )

    # 11. Volume SMA Ratio
    df = df.with_columns(
        (
            pl.col("volume")
            / pl.col("volume")
            .rolling_mean(window_size=vol_sma_window, **_min_kw(1))
            .over("ticker")
            .clip(lower_bound=1)
        ).alias("volume_sma_ratio")
    )

    # 12. Range & Position Features
    df = df.with_columns(
        ((pl.col("high") - pl.col("low")) / pl.col("close").clip(lower_bound=1e-10)).alias("high_low_range"),
        ((pl.col("close") - pl.col("high")) / pl.col("high").clip(lower_bound=1e-10)).alias("close_to_high"),
        ((pl.col("close") - pl.col("low")) / pl.col("low").clip(lower_bound=1e-10)).alias("close_to_low"),
    )

    # 13. Gap
    df = df.with_columns(
        (pl.col("open") / pl.col("_prev_close") - 1).alias("gap")
    )

    # 14. Fractional Differentiation placeholder
    df = df.with_columns(pl.col("close").alias("fracdiff_close"))

    return df.drop(["_prev_close"])


def _coerce_raw_data(ticker: str, raw_data_dict: dict[str, Any] | pl.DataFrame) -> pl.DataFrame:
    """Normalize input dictionary or Polars DataFrame into canonical OHLCV Polars DataFrame."""
    if isinstance(raw_data_dict, pl.DataFrame):
        df = raw_data_dict.clone()
    elif "ohlcv" in raw_data_dict and isinstance(raw_data_dict["ohlcv"], pl.DataFrame):
        df = raw_data_dict["ohlcv"].clone()
    else:
        df = pl.DataFrame(raw_data_dict)

    if "ticker" not in df.columns:
        df = df.with_columns(pl.lit(ticker).alias("ticker"))

    return df.with_columns(
        pl.col("date").cast(pl.Date),
        pl.col("open").cast(pl.Float64),
        pl.col("high").cast(pl.Float64),
        pl.col("low").cast(pl.Float64),
        pl.col("close").cast(pl.Float64),
        pl.col("volume").cast(pl.Float64),
    )


def generate_inference_features(
    ticker: str,
    target_date: str | date | datetime,
    raw_data_dict: dict[str, Any] | pl.DataFrame,
    feature_list_path: str | Path | None = None,
    config: dict[str, Any] | None = None,
) -> np.ndarray:
    """Compute aligned ONNX inference feature vector for a single ticker & date.

    Parameters
    ----------
    ticker : str
        Ticker symbol.
    target_date : str | date | datetime
        Target inference date (data after this date is excluded to prevent lookahead).
    raw_data_dict : dict[str, Any] | pl.DataFrame
        Dictionary of OHLCV columns (or ``{"ohlcv": pl.DataFrame}``) or a Polars DataFrame.
    feature_list_path : str | Path | None
        Optional path to JSON file specifying exact feature column order.
    config : dict[str, Any] | None
        Optional technical config override; defaults to ``DEFAULT_TECHNICAL_CONFIG``.

    Returns
    -------
    np.ndarray
        Float32 array of shape ``(1, n_features)`` ready for ``onnxruntime``.
    """
    cfg = config or DEFAULT_TECHNICAL_CONFIG
    df = _coerce_raw_data(ticker, raw_data_dict)

    # Filter strictly up to target_date (point-in-time safety)
    if isinstance(target_date, datetime):
        cutoff = target_date.date()
    elif isinstance(target_date, str):
        cutoff = date.fromisoformat(target_date[:10])
    else:
        cutoff = target_date

    df = df.filter((pl.col("ticker") == ticker) & (pl.col("date") <= cutoff)).sort("date")
    if df.height == 0:
        raise ValueError(f"No OHLCV rows found for ticker={ticker!r} up to {cutoff.isoformat()}")

    featured = _compute_technical_polars(df, cfg)

    if feature_list_path is not None and Path(feature_list_path).exists():
        with open(feature_list_path, "r", encoding="utf-8") as f:
            feature_names: list[str] = json.load(f)
    else:
        feature_names = [c for c in featured.columns if c not in OHLCV_BASE_COLS]

    # Ensure every expected column exists
    missing = [c for c in feature_names if c not in featured.columns]
    if missing:
        featured = featured.with_columns([pl.lit(0.0, dtype=pl.Float64).alias(c) for c in missing])

    latest = featured.sort("date").tail(1)
    arr = latest.select(feature_names).fill_null(0.0).fill_nan(0.0).to_numpy()
    return arr.astype(np.float32)
