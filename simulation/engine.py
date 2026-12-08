"""VectorBT backtesting engine with custom cost models, hysteresis, and Kelly sizing."""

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

    return float(total_pct)


def apply_hysteresis_signals(
    probs: np.ndarray,
    entry_threshold: float = 0.58,
    exit_threshold: float = 0.48,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate turnover-buffered long entry/exit booleans from probability matrix.

    Enters long when probability exceeds ``entry_threshold`` and holds until
    probability drops below ``exit_threshold`` — reducing unnecessary whipsaw.
    """
    n_dates, n_assets = probs.shape
    entries = np.zeros((n_dates, n_assets), dtype=bool)
    exits = np.zeros((n_dates, n_assets), dtype=bool)

    for j in range(n_assets):
        in_pos = False
        for i in range(n_dates):
            p = probs[i, j]
            if not np.isfinite(p):
                continue
            if not in_pos and p >= entry_threshold:
                entries[i, j] = True
                in_pos = True
            elif in_pos and p <= exit_threshold:
                exits[i, j] = True
                in_pos = False

    return entries, exits


def compute_volatility_kelly_weights(
    close_np: np.ndarray,
    probs_np: np.ndarray | None = None,
    max_position_pct: float = 0.05,
    vol_target: float = 0.15,
    kelly_fraction: float = 0.25,
    vol_window: int = 20,
) -> np.ndarray:
    """Compute volatility-targeted, quarter-Kelly position size matrix (in [0, max_position_pct])."""
    n_dates, n_assets = close_np.shape
    rets = np.zeros_like(close_np, dtype=np.float64)
    rets[1:] = np.diff(close_np, axis=0) / np.maximum(close_np[:-1], 1e-10)

    # Trailing 20d annualized vol per asset
    weights = np.full((n_dates, n_assets), max_position_pct, dtype=np.float64)
    for i in range(vol_window, n_dates):
        ann_vol = np.nanstd(rets[i - vol_window : i], axis=0) * (252.0**0.5)
        inv_vol = vol_target / np.maximum(ann_vol, 0.05) / max(n_assets, 1)
        if probs_np is not None:
            # Map probability confidence (p > 0.5) to fractional Kelly multiplier
            edge = np.clip((probs_np[i] - 0.5) * 2.0, 0.0, 1.0)
            kelly_mult = np.clip(edge * kelly_fraction * 4.0, 0.1, 1.0)
            inv_vol = inv_vol * kelly_mult
        weights[i] = np.clip(inv_vol, 0.005, max_position_pct)

    return weights


def run_backtest(
    prices: pl.DataFrame,
    signals: pl.DataFrame,
    config: dict,
    asset_class: str = "us_equity",
    use_hysteresis: bool = False,
    use_vol_kelly: bool = False,
) -> Any:
    """Run a vectorized backtest using VectorBT.

    Parameters
    ----------
    prices : pl.DataFrame
        Daily prices with columns: date, ticker, close.
    signals : pl.DataFrame
        Signal data with columns: date, ticker, signal (and optional ``probability``).
    config : dict
        Simulation config from simulation.yaml.
    asset_class : str
        Cost model key in ``simulation.yaml`` (default ``"us_equity"``).
    use_hysteresis : bool
        If True and ``probability`` is present, apply hysteresis entry/exit buffer.
    use_vol_kelly : bool
        If True, size entries dynamically with volatility-targeted fractional Kelly.

    Returns
    -------
    vbt.Portfolio
        VectorBT portfolio object with full analytics.
    """
    import pandas as pd
    import vectorbt as vbt

    cost_config = config.get("cost_models", {}).get(asset_class, {})
    fees = _build_cost_function(cost_config)

    sim_config = config.get("simulation", {})
    initial_capital = sim_config.get("initial_capital", 1_000_000)

    risk_config = config.get("risk", {})
    max_position_pct = risk_config.get("max_position_pct", 0.05)
    vol_target = risk_config.get("vol_target", 0.15)
    kelly_fraction = risk_config.get("kelly_fraction", 0.25)
    entry_threshold = risk_config.get("entry_threshold", 0.58)
    exit_threshold = risk_config.get("exit_threshold", 0.48)

    # Pivot to wide format for VectorBT with DatetimeIndex (needed by QuantStats)
    close_wide = prices.pivot(on="ticker", index="date", values="close").sort("date")
    dates = pd.to_datetime(close_wide["date"].to_list())
    tickers = [c for c in close_wide.columns if c != "date"]
    close_df = pd.DataFrame(close_wide.select(tickers).to_numpy(), index=dates, columns=tickers).ffill()

    has_prob = "probability" in signals.columns
    if use_hysteresis and has_prob:
        prob_wide = signals.pivot(on="ticker", index="date", values="probability").sort("date")
        p_dates = pd.to_datetime(prob_wide["date"].to_list())
        p_tickers = [c for c in prob_wide.columns if c != "date"]
        prob_np = (
            pd.DataFrame(prob_wide.select(p_tickers).to_numpy(), index=p_dates, columns=p_tickers)
            .reindex(index=dates, columns=tickers)
            .fillna(0.5)
            .to_numpy()
        )
        ent_np, ex_np = apply_hysteresis_signals(prob_np, entry_threshold=entry_threshold, exit_threshold=exit_threshold)
        entries = pd.DataFrame(ent_np, index=dates, columns=tickers)
        exits = pd.DataFrame(ex_np, index=dates, columns=tickers)
    else:
        prob_np = None
        signal_wide = signals.pivot(on="ticker", index="date", values="signal").sort("date")
        sig_dates = pd.to_datetime(signal_wide["date"].to_list())
        sig_tickers = [c for c in signal_wide.columns if c != "date"]
        signal_df = (
            pd.DataFrame(signal_wide.select(sig_tickers).to_numpy(), index=sig_dates, columns=sig_tickers)
            .reindex(index=dates, columns=tickers)
            .fillna(0.0)
        )
        entries = signal_df > 0.0
        exits = signal_df < 0.0

    if use_vol_kelly:
        size_np = compute_volatility_kelly_weights(
            close_df.to_numpy(dtype=np.float64),
            probs_np=prob_np,
            max_position_pct=max_position_pct,
            vol_target=vol_target,
            kelly_fraction=kelly_fraction,
        )
        size_arg: Any = pd.DataFrame(size_np, index=dates, columns=tickers)
    else:
        size_arg = max_position_pct

    portfolio = vbt.Portfolio.from_signals(
        close=close_df,
        entries=entries,
        exits=exits,
        fees=fees,
        init_cash=initial_capital,
        size=size_arg,
        size_type="percent",
        freq="1D",
    )

    mean_ret = float(np.nanmean(portfolio.total_return()))
    mean_sharpe = float(np.nanmean(portfolio.sharpe_ratio()))
    logger.info(
        "Backtest complete (%s). Mean asset return: %.2f%%, Mean Sharpe: %.3f",
        asset_class,
        mean_ret * 100,
        mean_sharpe,
    )

    return portfolio
