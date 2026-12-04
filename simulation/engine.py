"""VectorBT backtesting engine with custom cost models."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import polars as pl

logger = logging.getLogger(__name__)


def _build_cost_function(cost_config: dict) -> float:
    """Calculate total one-way transaction cost in decimal.

    Combines spread, commission, and slippage into a single cost per trade.
    """
    spread_bps = cost_config.get("spread_bps", 0)
    commission_pct = cost_config.get("commission_pct", 0)
    commission_bps = cost_config.get("commission_bps", 0)
    slippage_bps = cost_config.get("slippage_bps", 0)
    stt_pct = cost_config.get("stt_pct", 0)

    total_bps = spread_bps / 2 + slippage_bps  # half spread + slippage
    total_pct = commission_pct + stt_pct + commission_bps / 10000 + total_bps / 10000

    return total_pct


def run_backtest(
    prices: pl.DataFrame,
    signals: pl.DataFrame,
    config: dict,
) -> Any:
    """Run a vectorized backtest using VectorBT.

    Parameters
    ----------
    prices : pl.DataFrame
        Daily prices with columns: date, ticker, close.
    signals : pl.DataFrame
        Signal data with columns: date, ticker, signal (float, -1 to 1).
    config : dict
        Simulation config from simulation.yaml.

    Returns
    -------
    vbt.Portfolio
        VectorBT portfolio object with full analytics.
    """
    import pandas as pd
    import vectorbt as vbt

    # Determine asset class for cost model
    cost_config = config.get("cost_models", {}).get("us_equity", {})
    fees = _build_cost_function(cost_config)

    sim_config = config.get("simulation", {})
    initial_capital = sim_config.get("initial_capital", 1_000_000)

    risk_config = config.get("risk", {})
    max_position_pct = risk_config.get("max_position_pct", 0.05)

    # Pivot to wide format for VectorBT with DatetimeIndex (needed by QuantStats)
    close_wide = prices.pivot(on="ticker", index="date", values="close").sort("date")
    dates = pd.to_datetime(close_wide["date"].to_list())
    tickers = [c for c in close_wide.columns if c != "date"]
    close_df = pd.DataFrame(close_wide.select(tickers).to_numpy(), index=dates, columns=tickers).ffill()

    # Pivot and align signals on exact dates & tickers
    signal_wide = signals.pivot(on="ticker", index="date", values="signal").sort("date")
    sig_dates = pd.to_datetime(signal_wide["date"].to_list())
    sig_tickers = [c for c in signal_wide.columns if c != "date"]
    signal_df = (
        pd.DataFrame(signal_wide.select(sig_tickers).to_numpy(), index=sig_dates, columns=sig_tickers)
        .reindex(index=dates, columns=tickers)
        .fillna(0.0)
    )

    # Generate entry/exit signals
    entries = signal_df > 0.0
    exits = signal_df < 0.0

    # Build portfolio
    portfolio = vbt.Portfolio.from_signals(
        close=close_df,
        entries=entries,
        exits=exits,
        fees=fees,
        init_cash=initial_capital,
        size=max_position_pct,
        size_type="percent",
        freq="1D",
    )

    mean_ret = float(np.nanmean(portfolio.total_return()))
    mean_sharpe = float(np.nanmean(portfolio.sharpe_ratio()))
    logger.info(
        "Backtest complete. Mean asset return: %.2f%%, Mean Sharpe: %.3f",
        mean_ret * 100,
        mean_sharpe,
    )

    return portfolio
