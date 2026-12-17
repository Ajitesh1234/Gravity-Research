"""Standalone inference feature pipeline backed by ``features/`` (single source of truth).

Eliminates training/inference feature drift by delegating directly to the
canonical Polars implementations in ``features/``, enforcing strict point-in-time
cutoff safety and exact ``feature_list.json`` column alignment.
"""

from __future__ import annotations

import json
import logging
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from features.cross_sectional import compute_cross_sectional_features
from features.fundamental import compute_fundamental_features
from features.macro import compute_macro_features
from features.microstructure import compute_microstructure_features
from features.technical import compute_technical_features

DEFAULT_TECHNICAL_CONFIG: dict[str, Any] = {
    "windows": [5, 10, 20, 60, 120, 252],
    "rsi_period": 14,
    "macd": {"fast": 12, "slow": 26, "signal": 9},
    "bb_period": 20,
    "bb_std": 2.0,
    "atr_period": 14,
    "zscore_window": 20,
    "volume_sma_window": 20,
    "vwap_window": 20,
    "obv_window": 20,
    "fracdiff_d": 0.4,
    "fracdiff_thres": 0.001,
}

DEFAULT_MICROSTRUCTURE_CONFIG: dict[str, Any] = {
    "vpin_buckets": 50,
    "amihud_window": 20,
    "roll_window": 20,
    "kyle_lambda_window": 20,
    "volume_bucket_window": 60,
}

OHLCV_BASE_COLS = {"date", "ticker", "open", "high", "low", "close", "volume"}

logger = logging.getLogger(__name__)


def _coerce_raw_data(ticker: str, raw_data_dict: dict[str, Any] | pl.DataFrame) -> pl.DataFrame:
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


def _align_feature_matrix(
    featured: pl.DataFrame,
    feature_list_path: str | Path | None,
) -> tuple[pl.DataFrame, list[str]]:
    if feature_list_path is not None and Path(feature_list_path).exists():
        with open(feature_list_path, encoding="utf-8") as f:
            feature_names: list[str] = json.load(f)
    else:
        feature_names = [c for c in featured.columns if c not in OHLCV_BASE_COLS]

    missing = [c for c in feature_names if c not in featured.columns]
    if missing:
        featured = featured.with_columns([pl.lit(0.0, dtype=pl.Float64).alias(c) for c in missing])
    return featured, feature_names


def generate_inference_features(
    ticker: str,
    target_date: str | date | datetime,
    raw_data_dict: dict[str, Any] | pl.DataFrame,
    feature_list_path: str | Path | None = None,
    config: dict[str, Any] | None = None,
    include_microstructure: bool = False,
    macro_data: pl.DataFrame | None = None,
    fundamentals_data: pl.DataFrame | None = None,
) -> np.ndarray:
    """Compute aligned ONNX inference feature vector for a single ticker & date."""
    cfg = config or DEFAULT_TECHNICAL_CONFIG
    df = _coerce_raw_data(ticker, raw_data_dict)

    if isinstance(target_date, datetime):
        cutoff = target_date.date()
    elif isinstance(target_date, str):
        cutoff = date.fromisoformat(target_date[:10])
    else:
        cutoff = target_date

    df = df.filter((pl.col("ticker") == ticker) & (pl.col("date") <= cutoff)).sort("date")
    if df.height == 0:
        raise ValueError(f"No OHLCV rows found for ticker={ticker!r} up to {cutoff.isoformat()}")

    featured = compute_technical_features(df, cfg)
    if include_microstructure:
        featured = compute_microstructure_features(featured, DEFAULT_MICROSTRUCTURE_CONFIG)
    if macro_data is not None:
        featured = compute_macro_features(featured, macro_data, {})
    if fundamentals_data is not None:
        featured = compute_fundamental_features(featured, fundamentals_data, {})

    featured, feature_names = _align_feature_matrix(featured, feature_list_path)
    latest = featured.sort("date").tail(1)
    arr = latest.select(feature_names).fill_null(0.0).fill_nan(0.0).to_numpy()
    return arr.astype(np.float32)


def generate_universe_inference_features(
    ohlcv_df: pl.DataFrame,
    macro_df: pl.DataFrame | None = None,
    fundamentals_df: pl.DataFrame | None = None,
    feature_list_path: str | Path | None = None,
    config: dict[str, Any] | None = None,
    min_history: int = 30,
    max_stale_days: int = 5,
    max_missing_frac: float = 0.5,
) -> tuple[pl.DataFrame, np.ndarray]:
    """Compute aligned inference features across the full universe using ``features/``.

    Preserves 100% parity with training across technical, microstructure,
    cross-sectional, macro, and optional PIT fundamental features.

    Tickers are SKIPPED (with a logged warning) when their latest close is missing, their data is more
    than ``max_stale_days`` older than the newest date in the universe, or more than
    ``max_missing_frac`` of their features are missing. The returned ``meta`` and feature matrix only
    contain the tickers that were kept, in the same order.
    """
    cfg = config or DEFAULT_TECHNICAL_CONFIG
    df = _coerce_raw_data("UNKNOWN", ohlcv_df)

    # Yahoo leaves empty (all-null) rows for days with no data yet and for pre-listing days.
    # Use only real bars; tickers with no usable prices at all are skipped with a warning.
    all_tickers = set(df["ticker"].unique().to_list())
    df = df.filter(pl.col("close").is_not_null() & pl.col("close").is_finite() & (pl.col("close") > 0))
    for tkr in sorted(all_tickers - set(df["ticker"].unique().to_list())):
        logger.warning("Skipping %s: no usable price data", tkr)

    counts = df.group_by("ticker").len().filter(pl.col("len") >= min_history)
    df = df.join(counts.select("ticker"), on="ticker", how="inner")
    if df.height == 0:
        return pl.DataFrame(schema={"date": pl.Date, "ticker": pl.Utf8}), np.empty((0, 0), dtype=np.float32)

    featured = compute_technical_features(df, cfg)
    featured = compute_microstructure_features(featured, DEFAULT_MICROSTRUCTURE_CONFIG)
    featured = compute_cross_sectional_features(featured, {})
    if macro_df is not None and macro_df.height > 0:
        featured = compute_macro_features(featured, macro_df, {})
    if fundamentals_df is not None and fundamentals_df.height > 0:
        featured = compute_fundamental_features(featured, fundamentals_df, {})

    produced = set(featured.columns)
    featured, feature_names = _align_feature_matrix(featured, feature_list_path)
    absent = [c for c in feature_names if c not in produced]
    if absent:
        logger.warning("%d feature(s) in feature_list.json were not produced and are set to 0: %s", len(absent), absent)

    latest = featured.sort(["ticker", "date"]).group_by("ticker", maintain_order=True).tail(1).sort("ticker")
    raw = latest.select([pl.col(c).cast(pl.Float64) for c in feature_names]).to_numpy()
    missing_frac = (~np.isfinite(raw)).mean(axis=1) if raw.shape[1] else np.zeros(latest.height)
    close = latest["close"].cast(pl.Float64).to_numpy()
    age_days = latest.select((pl.col("date").max() - pl.col("date")).dt.total_days().alias("age"))["age"].to_numpy()

    # Skip tickers whose latest bar is unusable instead of scoring an all-zero feature vector
    keep = np.ones(latest.height, dtype=bool)
    for i, tkr in enumerate(latest["ticker"].to_list()):
        reasons: list[str] = []
        if not np.isfinite(close[i]) or close[i] <= 0:
            reasons.append("latest close is missing")
        if age_days[i] > max_stale_days:
            reasons.append(f"data is {int(age_days[i])} days older than the rest of the universe")
        if missing_frac[i] > max_missing_frac:
            reasons.append(f"{missing_frac[i]:.0%} of features are missing")
        if reasons:
            keep[i] = False
            logger.warning("Skipping %s: %s", tkr, "; ".join(reasons))

    meta = latest.select(["date", "ticker"]).filter(pl.Series(keep))
    arr = np.nan_to_num(raw[keep], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return meta, arr
