"""Institutional-style analysis for the Model Arena: style attribution, quintile spreads, risk report.

Plain-language questions these answer:
  * Quintile spread: do stocks the model likes really beat the ones it dislikes (a market-neutral view of the signal)?
  * Style attribution: after removing market, momentum, short-term reversal and low-volatility exposure, is anything left?
  * Risk report: how much market risk did the portfolio carry, and what did it cost in drawdowns and tracking error?
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

from arena.stats import mean_excess_interval

TRADING_DAYS = 252
FACTOR_NAMES = ("MKT", "MOM", "REV", "LOWVOL")


# ----------------------------------------------------------------------------------------------
# Style factors from prices (index members only, equal weight, formed on yesterday's information)
# ----------------------------------------------------------------------------------------------
def style_factors(bars: pl.DataFrame, quantile: float = 0.2) -> pd.DataFrame:
    """Daily factor returns: MKT (equal-weight members), MOM (winners minus losers over 12-1 months),
    REV (last month's losers minus winners), LOWVOL (calm minus volatile stocks). Return of day t+1 uses ranks of day t.

    `bars` needs date, ticker, close, in_sp500.
    """
    c = pl.col("close")
    d = (
        bars.select("date", "ticker", "close", "in_sp500")
        .sort(["ticker", "date"])
        .with_columns(
            (c.shift(-1).over("ticker") / c - 1).alias("r_next"),
            (c.shift(21).over("ticker") / c.shift(252).over("ticker") - 1).alias("s_MOM"),
            (-(c / c.shift(21).over("ticker") - 1)).alias("s_REV"),
            (-(c / c.shift(1).over("ticker")).log().rolling_std(60, min_samples=40).over("ticker")).alias("s_LOWVOL"),
        )
    )
    d = d.filter(pl.col("in_sp500") & pl.col("r_next").is_not_null() & pl.col("r_next").is_finite())
    parts = [pl.col("r_next").mean().alias("MKT")]
    for name in ("MOM", "REV", "LOWVOL"):
        s = pl.col(f"s_{name}")
        n = s.is_not_null().sum().over("date")
        pct = (s.rank("average").over("date") - 1) / (n - 1).clip(lower_bound=1)
        d = d.with_columns(pct.alias(f"p_{name}"))
        parts.append(
            (
                pl.col("r_next").filter(pl.col(f"p_{name}") >= 1 - quantile).mean()
                - pl.col("r_next").filter(pl.col(f"p_{name}") <= quantile).mean()
            ).alias(name)
        )
    by_date = d.group_by("date").agg(parts).sort("date")
    out = by_date.to_pandas().set_index("date")
    dates = pd.to_datetime(out.index)
    # the portfolio formed at the close of day t earns on the NEXT trading day
    shifted = out.iloc[:-1].copy()
    shifted.index = dates[1:]
    return shifted[list(FACTOR_NAMES)]


# ----------------------------------------------------------------------------------------------
# Regression with block-bootstrap intervals
# ----------------------------------------------------------------------------------------------
def _block_indices(t: int, block: int, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    block = max(1, min(block, t))
    n_blocks = -(-t // block)
    starts = rng.integers(0, t, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]) % t
    return np.asarray(idx.reshape(n_boot, -1)[:, :t])


def attribution(
    y: np.ndarray,
    factors: np.ndarray,
    names: tuple[str, ...] = FACTOR_NAMES,
    block: int = 10,
    n_boot: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    """Regress daily returns on factor returns. Alpha is annualised. Intervals come from a block bootstrap."""
    y = np.asarray(y, dtype=float)
    x = np.column_stack([np.ones(len(y)), np.asarray(factors, dtype=float)])
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    resid = y - x @ beta
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - float((resid**2).sum()) / ss_tot if ss_tot > 0 else float("nan")
    rng = np.random.default_rng(seed)
    idx = _block_indices(len(y), block, n_boot, rng)
    boots = np.empty((n_boot, x.shape[1]))
    for i in range(n_boot):
        bi = idx[i]
        boots[i], *_ = np.linalg.lstsq(x[bi], y[bi], rcond=None)
    lo, hi = np.quantile(boots, [0.025, 0.975], axis=0)
    p_alpha = float(np.mean((boots[:, 0] - beta[0]) >= beta[0]))  # one-sided: is alpha above zero beyond luck?
    out: dict[str, Any] = {
        "alpha_per_year": float(beta[0] * TRADING_DAYS),
        "alpha_low": float(lo[0] * TRADING_DAYS),
        "alpha_high": float(hi[0] * TRADING_DAYS),
        "alpha_p": p_alpha,
        "r2": r2,
        "n_days": len(y),
        "betas": {
            n: {"beta": float(beta[i + 1]), "low": float(lo[i + 1]), "high": float(hi[i + 1])}
            for i, n in enumerate(names)
        },
    }
    return out


# ----------------------------------------------------------------------------------------------
# Quintile table
# ----------------------------------------------------------------------------------------------
def quintile_table(preds: pl.DataFrame, pred_col: str, n_q: int = 5) -> dict[str, Any]:
    """Average 20-day excess return of each prediction quintile (1 = least liked, n_q = most liked) and the top-bottom spread.

    `preds` needs date, ticker, fwd_ex and the prediction column.
    """
    p = preds.select("date", pl.col(pred_col).alias("pred"), "fwd_ex").drop_nulls()
    n = pl.len().over("date")
    q = (((pl.col("pred").rank("ordinal").over("date") - 1) * n_q) // n).clip(0, n_q - 1) + 1
    t = (
        p.filter(n >= 5 * n_q)
        .with_columns(q.alias("q"))
        .group_by(["date", "q"])
        .agg(pl.col("fwd_ex").mean())
        .sort("date")
    )
    wide = t.pivot(on="q", index="date", values="fwd_ex").sort("date").to_pandas().set_index("date")
    wide = wide[[c for c in sorted(wide.columns, key=int)]]
    spread = (wide[wide.columns[-1]] - wide[wide.columns[0]]).dropna()
    iv = mean_excess_interval(spread.to_numpy(), block=4, n_boot=2000)
    return {
        "quintile_means": [float(v) for v in wide.mean().to_numpy()],
        "spread": {k: float(v) for k, v in iv.items()},
        "n_dates": len(spread),
        "monotone_steps": int(np.sum(np.diff(wide.mean().to_numpy()) > 0)),
    }


# ----------------------------------------------------------------------------------------------
# Risk report
# ----------------------------------------------------------------------------------------------
def risk_report(model: pd.Series, bench: pd.Series) -> dict[str, float]:
    """Market risk and shortfall numbers for one daily return series against the equal-weight benchmark."""
    df = pd.concat([model.rename("m"), bench.rename("b")], axis=1).dropna()
    m, b = df["m"].to_numpy(), df["b"].to_numpy()
    var_b = float(np.var(b, ddof=1))
    beta = float(np.cov(m, b, ddof=1)[0, 1] / var_b) if var_b > 0 else float("nan")
    eq = np.cumprod(1 + m)
    dd = float((eq / np.maximum.accumulate(eq) - 1).min())
    cutoff = float(np.quantile(m, 0.05))
    te = float(np.std(m - b, ddof=1) * math.sqrt(TRADING_DAYS))
    up, down = b > 0, b < 0
    return {
        "beta": beta,
        "ann_vol": float(np.std(m, ddof=1) * math.sqrt(TRADING_DAYS)),
        "downside_dev": float(np.sqrt(np.mean(np.minimum(m, 0.0) ** 2)) * math.sqrt(TRADING_DAYS)),
        "max_drawdown": dd,
        "cvar_95": float(m[m <= cutoff].mean()),
        "tracking_error": te,
        "info_ratio": float((m - b).mean() * TRADING_DAYS / te) if te > 0 else float("nan"),
        "up_capture": float(m[up].mean() / b[up].mean()) if up.any() else float("nan"),
        "down_capture": float(m[down].mean() / b[down].mean()) if down.any() else float("nan"),
        "n_days": float(len(df)),
    }
