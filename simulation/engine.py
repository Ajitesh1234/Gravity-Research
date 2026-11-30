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
    import vectorbt as vbt

    # Determine asset class for cost model
    cost_config = config.get("cost_models", {}).get("us_equity", {})
    fees = _build_cost_function(cost_config)

    sim_config = config.get("simulation", {})
    initial_capital = sim_config.get("initial_capital", 1_000_000)

    risk_config = config.get("risk", {})
    max_position_pct = risk_config.get("max_position_pct", 0.05)

    # Pivot to wide format for VectorBT
    close_wide = prices.pivot(on="ticker", index="date", values="close").sort("date")
    dates = close_wide["date"].to_list()
    tickers = [c for c in close_wide.columns if c != "date"]
    close_np = close_wide.select(tickers).to_numpy()

    # Pivot signals similarly
    signal_wide = signals.pivot(on="ticker", index="date", values="signal").sort("date")

    # Align signal columns with price columns
    signal_np = np.zeros_like(close_np)
    for i, ticker in enumerate(tickers):
        if ticker in signal_wide.columns:
            sig_col = signal_wide[ticker].to_numpy()
            # Align lengths
            min_len = min(len(sig_col), signal_np.shape[0])
            signal_np[:min_len, i] = sig_col[:min_len]

    # Generate entry/exit signals
    entries = signal_np > 0.0  # Long when signal positive
    exits = signal_np < 0.0  # Exit when signal negative

    # Build portfolio
    portfolio = vbt.Portfolio.from_signals(
        close=close_np,
        entries=entries,
        exits=exits,
        fees=fees,
        init_cash=initial_capital,
        size=max_position_pct,
        size_type="targetpercent",
        freq="1D",
    )

    logger.info(
        "Backtest complete. Total return: %.2f%%, Sharpe: %.3f",
        portfolio.total_return() * 100,
        portfolio.sharpe_ratio(),
    )

    return portfolio
