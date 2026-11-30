"""Unit tests for features.technical and feature_pipeline.compute_features."""

from __future__ import annotations

import math
from datetime import date, timedelta

import numpy as np
import polars as pl

from feature_pipeline.compute_features import generate_inference_features
from features.technical import compute_technical_features


def _make_ohlcv(n_days: int = 60, ticker: str = "AAPL") -> pl.DataFrame:
    start = date(2024, 1, 1)
    dates = [start + timedelta(days=i) for i in range(n_days)]
    # Gentle uptrend with oscillation
    closes = [100.0 + i * 0.5 + math.sin(i / 3.0) * 2.0 for i in range(n_days)]
    return pl.DataFrame(
        {
            "date": dates,
            "ticker": [ticker] * n_days,
            "open": [c - 0.5 for c in closes],
            "high": [c + 1.5 for c in closes],
            "low": [c - 1.5 for c in closes],
            "close": closes,
            "volume": [1_000_000.0 + i * 1000.0 for i in range(n_days)],
        }
    )


def test_log_return_computation() -> None:
    df = pl.DataFrame(
        {
            "date": [date(2024, 1, 1), date(2024, 1, 2), date(2024, 1, 3)],
            "ticker": ["TEST", "TEST", "TEST"],
            "open": [100.0, 110.0, 121.0],
            "high": [101.0, 111.0, 122.0],
            "low": [99.0, 109.0, 120.0],
            "close": [100.0, 110.0, 121.0],
            "volume": [1000.0, 1000.0, 1000.0],
        }
    )
    out = compute_technical_features(df, {"windows": [5]})
    rets = out["log_return"].to_list()
    assert rets[0] is None
    assert math.isclose(rets[1], math.log(1.1), rel_tol=1e-6)
    assert math.isclose(rets[2], math.log(1.1), rel_tol=1e-6)


def test_rsi_range() -> None:
    df = _make_ohlcv(60)
    out = compute_technical_features(df, {"windows": [5, 20], "rsi_period": 14})
    rsi_vals = out["rsi_14"].drop_nulls().to_list()
    assert len(rsi_vals) > 0
    assert all(0.0 <= v <= 100.0 for v in rsi_vals)


def test_bollinger_bands_ordering() -> None:
    df = _make_ohlcv(60)
    out = compute_technical_features(df, {"windows": [5, 20], "bb_period": 20, "bb_std": 2.0})
    tail = out.tail(30)
    assert all(tail["bb_upper"][i] >= tail["bb_middle"][i] >= tail["bb_lower"][i] for i in range(tail.height))


def test_output_schema_and_pipeline_parity() -> None:
    df = _make_ohlcv(60, ticker="AAPL")
    cfg = {"windows": [5, 10, 20, 60], "rsi_period": 14}
    out = compute_technical_features(df, cfg)

    expected_cols = {
        "log_return",
        "realized_vol_5",
        "realized_vol_20",
        "rsi_14",
        "macd_line",
        "macd_signal",
        "macd_histogram",
        "bb_upper",
        "bb_lower",
        "bb_pct_b",
        "atr_14",
        "obv",
        "vwap",
        "zscore_20",
        "momentum_5",
        "volume_sma_ratio",
        "high_low_range",
        "close_to_high",
        "close_to_low",
        "gap",
        "fracdiff_close",
    }
    assert expected_cols.issubset(set(out.columns))

    # Standalone feature_pipeline parity check
    vec = generate_inference_features(
        ticker="AAPL",
        target_date="2024-02-29",
        raw_data_dict=df,
        config=cfg,
    )
    assert isinstance(vec, np.ndarray)
    assert vec.dtype == np.float32
    assert vec.shape[0] == 1
    assert vec.shape[1] == len(out.columns) - 7  # excluding base OHLCV + date + ticker
