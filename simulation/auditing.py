"""Live out-of-sample signal auditing against realized forward returns."""

from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl
from scipy.stats import spearmanr


def audit_live_signals(
    signals_history: pl.DataFrame,
    prices_df: pl.DataFrame,
    horizon_days: int = 5,
    ic_drift_threshold: float = 0.0,
) -> dict[str, Any]:
    """Compare historical signal predictions against realized forward returns.

    Parameters
    ----------
    signals_history : pl.DataFrame
        Concatenated ``signals_*.csv`` frames with [date, ticker, probability, signal].
    prices_df : pl.DataFrame
        OHLCV prices with [date, ticker, close].
    horizon_days : int
        Forward return horizon in trading days for realized evaluation.
    ic_drift_threshold : float
        Minimum acceptable Rank IC before flagging ``RETRAIN_RECOMMENDED``.

    Returns
    -------
    dict[str, Any]
        Metrics: n_scored, mean_rank_ic, hit_rate, long_short_spread, status.
    """
    if signals_history.height == 0 or prices_df.height == 0:
        return {
            "n_scored": 0,
            "mean_rank_ic": None,
            "hit_rate": None,
            "long_short_spread": None,
            "status": "INSUFFICIENT_DATA",
        }

    prices = (
        prices_df.with_columns(pl.col("date").cast(pl.Date))
        .sort(["ticker", "date"])
        .with_columns(
            (pl.col("close").shift(-horizon_days).over("ticker") / pl.col("close") - 1.0).alias("realized_fwd_ret")
        )
        .select(["date", "ticker", "realized_fwd_ret"])
    )

    sigs = signals_history.with_columns(pl.col("date").cast(pl.Date)).unique(subset=["date", "ticker"], keep="last")
    joined = sigs.join(prices, on=["date", "ticker"], how="inner").drop_nulls(
        subset=["probability", "realized_fwd_ret"]
    )

    if joined.height < 10:
        return {
            "n_scored": int(joined.height),
            "mean_rank_ic": None,
            "hit_rate": None,
            "long_short_spread": None,
            "status": "AWAITING_FORWARD_HORIZON",
        }

    # Overall & per-date Spearman Rank IC
    date_ics: list[float] = []
    for _, sub in joined.group_by("date"):
        if sub.height >= 5:
            corr, _ = spearmanr(sub["probability"].to_numpy(), sub["realized_fwd_ret"].to_numpy())
            if np.isfinite(corr):
                date_ics.append(float(corr))

    if date_ics:
        mean_ic = float(np.mean(date_ics))
    else:
        corr, _ = spearmanr(joined["probability"].to_numpy(), joined["realized_fwd_ret"].to_numpy())
        mean_ic = float(corr) if np.isfinite(corr) else 0.0

    active = joined.filter(pl.col("signal") != 0)
    if active.height > 0:
        hits = ((active["signal"].to_numpy() * active["realized_fwd_ret"].to_numpy()) > 0.0).mean()
        hit_rate = float(hits)
    else:
        hit_rate = float(((joined["probability"].to_numpy() - 0.5) * joined["realized_fwd_ret"].to_numpy() > 0).mean())

    longs = joined.filter(pl.col("signal") > 0)["realized_fwd_ret"].to_numpy()
    shorts = joined.filter(pl.col("signal") < 0)["realized_fwd_ret"].to_numpy()
    long_mean = float(np.nanmean(longs)) if len(longs) > 0 else 0.0
    short_mean = float(np.nanmean(shorts)) if len(shorts) > 0 else 0.0
    ls_spread = long_mean - short_mean

    status = "OK" if mean_ic >= ic_drift_threshold else "RETRAIN_RECOMMENDED"
    return {
        "n_scored": int(joined.height),
        "mean_rank_ic": round(mean_ic, 4),
        "hit_rate": round(hit_rate, 4),
        "long_short_spread": round(ls_spread, 5),
        "status": status,
    }
