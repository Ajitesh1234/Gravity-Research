"""Regression tests: a ticker whose prices stop must not earn phantom returns, and lost members are sold."""

from __future__ import annotations

import pandas as pd
import polars as pl
import pytest

from arena.lab import portfolio_signals
from simulation.engine import run_backtest

ZERO = {
    "cost_models": {
        "us_equity": {
            "spread_bps": 0,
            "commission_pct": 0,
            "slippage_bps": 0,
            "min_commission": 0,
            "short_borrow_rate": 0,
        }
    },
    "risk": {"max_position_pct": 1.0, "max_gross_exposure": 1.0},
}


def test_stale_ticker_earns_exactly_zero_after_its_data_ends() -> None:
    dates = pd.bdate_range("2020-01-01", periods=30)
    rows = []
    for i, d in enumerate(dates):
        rows.append({"date": d.date(), "ticker": "LIVE", "open": 100.0, "close": 100.0, "volume": 1e6})
        if i < 10:  # STALE stops trading after day 10; its last bar has open != close
            o, c = (50.0, 80.0) if i == 9 else (50.0, 50.0)
            rows.append({"date": d.date(), "ticker": "STALE", "open": o, "close": c, "volume": 1e6})
    prices = pl.DataFrame(rows)
    sig = pl.DataFrame({"date": [dates[0].date()] * 2, "ticker": ["STALE", "LIVE"], "signal": [1.0, -1.0]})
    port = run_backtest(prices, sig, ZERO, use_hysteresis=False, use_vol_kelly=False)
    after = port.returns()["STALE"].iloc[11:]
    assert (after.abs() < 1e-12).all(), "a held stock with no new prices must earn nothing"


def test_portfolio_signals_exit_tickers_that_left_the_universe() -> None:
    preds = pl.DataFrame(
        {
            "date": ["2020-01-06", "2020-01-06", "2020-01-13"],
            "ticker": ["A", "B", "A"],  # B has no prediction on the second date: it left the index
            "pred": [0.9, 0.1, 0.8],
        }
    ).with_columns(pl.col("date").str.to_date())
    sig = portfolio_signals(preds, k=1, every=1)
    second = sig.filter(pl.col("date") == pl.date(2020, 1, 13)).sort("ticker")
    assert dict(zip(second["ticker"], second["signal"], strict=True)) == {"A": 1.0, "B": -1.0}


def test_buffer_keeps_holdings_between_k_and_buffer() -> None:
    preds = pl.DataFrame(
        {"date": ["2020-01-06"] * 4, "ticker": ["A", "B", "C", "D"], "pred": [0.9, 0.8, 0.7, 0.1]}
    ).with_columns(pl.col("date").str.to_date())
    sig = portfolio_signals(preds, k=1, every=1, buffer=3).sort("ticker")
    assert dict(zip(sig["ticker"], sig["signal"], strict=True)) == {"A": 1.0, "B": 0.0, "C": 0.0, "D": -1.0}


@pytest.mark.parametrize("n", [1])
def test_engine_normal_returns_unchanged(n: int) -> None:
    dates = pd.bdate_range("2020-01-01", periods=5)
    prices = pl.DataFrame(
        [
            {"date": d.date(), "ticker": "X", "open": 100.0 * 1.01**i, "close": 100.0 * 1.01 ** (i + 1), "volume": 1e6}
            for i, d in enumerate(dates)
        ]
    )
    sig = pl.DataFrame({"date": [dates[0].date()], "ticker": ["X"], "signal": [1.0]})
    port = run_backtest(prices, sig, ZERO, use_hysteresis=False, use_vol_kelly=False)
    assert port.returns()["X"].iloc[1] == pytest.approx(0.01)
