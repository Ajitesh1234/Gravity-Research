"""Next-open execution backtesting engine with gap risk, liquidity slippage, and Kelly sizing.

Signal computed at close[t] always executes at open[t+1] (strictly causal).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

logger = logging.getLogger(__name__)


@dataclass
class NextOpenPortfolio:
    """Lightweight portfolio simulation result compatible with reporting & QuantStats."""

    daily_returns: pd.DataFrame
    weights: pd.DataFrame
    turnover_series: pd.Series
    cost_series: pd.Series

    def returns(self) -> pd.DataFrame:
        return self.daily_returns

    def total_return(self) -> pd.Series:
        return (1.0 + self.daily_returns).prod(axis=0) - 1.0

    def sharpe_ratio(self, annualization: float = 252.0) -> pd.Series:
        mu = self.daily_returns.mean(axis=0)
        sd = self.daily_returns.std(axis=0, ddof=1).replace(0.0, np.nan)
        return (mu / sd) * np.sqrt(annualization)


def _build_cost_components(cost_config: dict[str, Any]) -> dict[str, float]:
    """Extract granular one-way transaction cost components."""
    spread_bps = float(cost_config.get("spread_bps", 0.0))
    commission_pct = float(cost_config.get("commission_pct", 0.0))
    commission_bps = float(cost_config.get("commission_bps", 0.0))
    slippage_bps = float(cost_config.get("slippage_bps", 0.0))
    stt_pct = float(cost_config.get("stt_pct", 0.0))
    gst_pct = float(cost_config.get("gst_pct", 0.0))
    stamp_duty_pct = float(cost_config.get("stamp_duty_pct", 0.0))

    comm_rate = commission_pct + commission_bps / 10000.0
    taxes_and_duties = stt_pct + gst_pct * comm_rate + stamp_duty_pct
    return {
        "half_spread": (spread_bps / 2.0) / 10000.0,
        "commission": comm_rate,
        "base_slippage": slippage_bps / 10000.0,
        "taxes": taxes_and_duties,
    }


def apply_hysteresis_signals(
    probs: np.ndarray,
    entry_threshold: float = 0.58,
    exit_threshold: float = 0.48,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate turnover-buffered long entry/exit booleans from probability matrix."""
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

    weights = np.full((n_dates, n_assets), max_position_pct, dtype=np.float64)
    for i in range(vol_window, n_dates):
        ann_vol = np.nanstd(rets[i - vol_window : i], axis=0) * (252.0**0.5)
        inv_vol = vol_target / np.maximum(ann_vol, 0.05) / max(n_assets, 1)
        if probs_np is not None:
            edge = np.clip((probs_np[i] - 0.5) * 2.0, 0.0, 1.0)
            kelly_mult = np.clip(edge * kelly_fraction * 4.0, 0.1, 1.0)
            inv_vol = inv_vol * kelly_mult
        weights[i] = np.clip(inv_vol, 0.005, max_position_pct)

    return weights


def _pivot_aligned(
    df: pl.DataFrame, col: str, dates: pd.DatetimeIndex, tickers: list[str], fill: float | None = None
) -> np.ndarray:
    wide = df.pivot(on="ticker", index="date", values=col).sort("date")
    d_idx = pd.to_datetime(wide["date"].to_list())
    cols = [c for c in wide.columns if c != "date"]
    pdf = pd.DataFrame(wide.select(cols).to_numpy(), index=d_idx, columns=cols).reindex(index=dates, columns=tickers)
    pdf = pdf.ffill() if fill is None else pdf.fillna(fill)
    return pdf.to_numpy(dtype=np.float64)


def run_backtest(
    prices: pl.DataFrame,
    signals: pl.DataFrame,
    config: dict[str, Any],
    asset_class: str = "us_equity",
    use_hysteresis: bool = False,
    use_vol_kelly: bool = False,
) -> NextOpenPortfolio:
    """Run a strictly causal next-open (signal[t] -> open[t+1]) backtest.

    Models half-spread, commission, India/US taxes, liquidity-scaled slippage,
    and overnight gap-risk slippage when |open[t+1]/close[t] - 1| > 2%.
    """
    cost_config = config.get("cost_models", {}).get(asset_class, {})
    costs = _build_cost_components(cost_config)
    risk_config = config.get("risk", {})
    max_position_pct = float(risk_config.get("max_position_pct", 0.05))
    vol_target = float(risk_config.get("vol_target", 0.15))
    kelly_fraction = float(risk_config.get("kelly_fraction", 0.25))
    entry_threshold = float(risk_config.get("entry_threshold", 0.58))
    exit_threshold = float(risk_config.get("exit_threshold", 0.48))

    close_wide = prices.pivot(on="ticker", index="date", values="close").sort("date")
    dates = pd.to_datetime(close_wide["date"].to_list())
    tickers = [c for c in close_wide.columns if c != "date"]
    close_raw = pd.DataFrame(close_wide.select(tickers).to_numpy(), index=dates, columns=tickers)
    no_bar = close_raw.isna().to_numpy()  # days on which this ticker has no price bar at all
    close_np = close_raw.ffill().to_numpy(dtype=np.float64)

    if "open" in prices.columns:
        open_np = _pivot_aligned(prices, "open", dates, tickers)
        # A missing bar must be a flat day. Filling open and close separately would leave a stale open that differs
        # from the stale close and create a phantom return every single day.
        open_np = np.where(no_bar, close_np, open_np)
    else:
        logger.warning("'open' missing from prices; falling back to close (not recommended for production)")
        open_np = close_np.copy()

    if "volume" in prices.columns:
        vol_np = _pivot_aligned(prices, "volume", dates, tickers, fill=0.0)
        dollar_vol = np.maximum(vol_np * close_np, 1.0)
        # Past-20-day average dollar volume (shifted 1 day: no same-day volume, no full-sample median)
        dv_df = pd.DataFrame(dollar_vol, index=dates, columns=tickers)
        adv = dv_df.shift(1).rolling(20, min_periods=5).mean()
        liq_mult = np.clip(adv.rdiv(adv.median(axis=1), axis=0).fillna(1.0).to_numpy(dtype=np.float64), 0.5, 5.0)
    else:
        liq_mult = np.ones_like(close_np)

    has_prob = "probability" in signals.columns
    if use_hysteresis and has_prob:
        prob_np = _pivot_aligned(signals, "probability", dates, tickers, fill=0.5)
        ent_np, ex_np = apply_hysteresis_signals(
            prob_np, entry_threshold=entry_threshold, exit_threshold=exit_threshold
        )
        target_pos = np.zeros_like(close_np)
        for j in range(len(tickers)):
            state = 0.0
            for i in range(len(dates)):
                if ent_np[i, j]:
                    state = 1.0
                elif ex_np[i, j]:
                    state = 0.0
                target_pos[i, j] = state
    else:
        prob_np = None
        sig_np = _pivot_aligned(signals, "signal", dates, tickers, fill=0.0)
        # Long-only / long-short discrete target state from signal
        target_pos = np.where(sig_np > 0.0, 1.0, np.where(sig_np < 0.0, 0.0, np.nan))
        # Forward-fill flat/hold between entry (>0) and exit (<0), starting at 0
        for j in range(len(tickers)):
            state = 0.0
            for i in range(len(dates)):
                if np.isfinite(target_pos[i, j]):
                    state = target_pos[i, j]
                target_pos[i, j] = state

    if use_vol_kelly:
        size_np = compute_volatility_kelly_weights(
            close_np,
            probs_np=prob_np,
            max_position_pct=max_position_pct,
            vol_target=vol_target,
            kelly_fraction=kelly_fraction,
        )
    else:
        size_np = np.full_like(close_np, max_position_pct)

    target_weights = target_pos * size_np
    # Gross exposure cap (default 100% of capital)
    gross = np.abs(target_weights).sum(axis=1, keepdims=True)
    max_gross = float(risk_config.get("max_gross_exposure", 1.0))
    target_weights = target_weights * np.minimum(1.0, max_gross / np.maximum(gross, 1e-12))
    n_dates, n_assets = close_np.shape

    # Signal decided at close[t-1] executes at open[t] -> strict 1-bar shift
    exec_weights = np.zeros_like(target_weights)
    exec_weights[1:] = target_weights[:-1]

    asset_rets = np.zeros((n_dates, n_assets), dtype=np.float64)
    turnover = np.zeros(n_dates, dtype=np.float64)
    total_cost = np.zeros(n_dates, dtype=np.float64)

    base_fixed = costs["half_spread"] + costs["commission"] + costs["taxes"]

    for t in range(1, n_dates):
        w_prev = exec_weights[t - 1]
        w_curr = exec_weights[t]
        dw = w_curr - w_prev
        abs_dw = np.abs(dw)

        o_t = np.maximum(open_np[t], 1e-10)
        c_t = np.maximum(close_np[t], 1e-10)
        c_prev = np.maximum(close_np[t - 1], 1e-10)

        overnight_ret = (o_t / c_prev) - 1.0
        intraday_ret = (c_t / o_t) - 1.0

        # Held weight w_prev earns overnight gap; target weight w_curr earns open[t] -> close[t]
        gross_ret = w_prev * overnight_ret + w_curr * intraday_ret

        gap_penalty = np.where(np.abs(overnight_ret) > 0.02, 0.1 * np.abs(overnight_ret), 0.0)
        per_unit_cost = base_fixed + costs["base_slippage"] * liq_mult[t] + gap_penalty
        trade_cost = abs_dw * per_unit_cost

        asset_rets[t] = gross_ret - trade_cost
        turnover[t] = float(np.sum(abs_dw))
        total_cost[t] = float(np.sum(trade_cost))

    rets_df = pd.DataFrame(asset_rets, index=dates, columns=tickers)
    weights_df = pd.DataFrame(exec_weights, index=dates, columns=tickers)
    port = NextOpenPortfolio(
        daily_returns=rets_df,
        weights=weights_df,
        turnover_series=pd.Series(turnover, index=dates),
        cost_series=pd.Series(total_cost, index=dates),
    )

    mean_ret = float(np.nanmean(port.total_return()))
    sr = port.sharpe_ratio().to_numpy(dtype=float)
    mean_sharpe = float(np.nanmean(sr)) if np.isfinite(sr).any() else float("nan")
    logger.info(
        "Next-open backtest (%s): mean asset return=%.2f%%, mean Sharpe=%.3f", asset_class, mean_ret * 100, mean_sharpe
    )
    return port
