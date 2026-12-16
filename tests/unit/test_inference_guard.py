"""Inference guard: tickers with missing / stale data must be skipped, not scored on zeros."""

from __future__ import annotations

import math
from datetime import date, timedelta

import numpy as np
import polars as pl

from feature_pipeline.compute_features import generate_universe_inference_features

START = date(2025, 1, 1)
N_DAYS = 300


def _panel(tickers: tuple[str, ...], n_days: int = N_DAYS) -> pl.DataFrame:
    rng = np.random.default_rng(0)
    rows = []
    for t in tickers:
        price = 100.0
        for i in range(n_days):
            ret = float(rng.normal(0.0005, 0.015))
            o = price
            c = price * math.exp(ret)
            rows.append(
                {
                    "date": START + timedelta(days=i),
                    "ticker": t,
                    "open": o,
                    "high": max(o, c) * 1.01,
                    "low": min(o, c) * 0.99,
                    "close": c,
                    "volume": float(rng.integers(500_000, 2_000_000)),
                }
            )
            price = c
    return pl.DataFrame(rows)


def test_healthy_tickers_are_kept_and_aligned() -> None:
    df = _panel(("AAA", "BBB", "CCC"))
    meta, arr = generate_universe_inference_features(df)
    assert meta["ticker"].to_list() == ["AAA", "BBB", "CCC"]
    assert arr.shape[0] == meta.height
    assert not np.any(np.all(arr == 0.0, axis=1)), "a healthy ticker got an all-zero feature vector"


def test_ticker_with_missing_latest_bar_is_skipped() -> None:
    df = _panel(("AAA", "BBB", "BAD"))
    last = START + timedelta(days=N_DAYS - 1)
    bad_last = (pl.col("ticker") == "BAD") & (pl.col("date") == last)
    df = df.with_columns(
        [pl.when(bad_last).then(None).otherwise(pl.col(c)).alias(c) for c in ("open", "high", "low", "close", "volume")]
    )
    meta, arr = generate_universe_inference_features(df)
    assert "BAD" not in meta["ticker"].to_list()
    assert meta["ticker"].to_list() == ["AAA", "BBB"]
    assert arr.shape[0] == 2


def test_stale_ticker_is_skipped() -> None:
    df = _panel(("AAA", "BBB", "OLD"))
    cutoff = START + timedelta(days=N_DAYS - 31)
    df = df.filter(~((pl.col("ticker") == "OLD") & (pl.col("date") > cutoff)))
    meta, arr = generate_universe_inference_features(df)
    assert "OLD" not in meta["ticker"].to_list()
    assert arr.shape[0] == meta.height == 2


def test_all_tickers_bad_returns_empty_without_crashing() -> None:
    df = _panel(("OLD1", "OLD2"))
    meta, arr = generate_universe_inference_features(df, max_stale_days=-1)
    assert meta.height == 0
    assert arr.shape[0] == 0
