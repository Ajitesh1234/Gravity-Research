"""Fundamental features for the development experiment (Step 10): ratios built from point-in-time SEC data.

Every ratio is ranked across the S&P 500 members of the same day (-0.5 to +0.5); missing stays missing.
"""

from __future__ import annotations

import polars as pl

FUND_COLS = ["f_btm", "f_ey", "f_cfy", "f_sy", "f_gp", "f_roe", "f_acc", "f_ag", "f_lev"]
MAX_AGE_DAYS = 400  # a filing older than this means the company stopped reporting under this ticker: treat as missing


def fundamental_features(grid: pl.DataFrame, fund: pl.DataFrame, prices: pl.DataFrame) -> pl.DataFrame:
    """`grid` has date and ticker (members only); `fund` is the point-in-time table; `prices` has date, ticker, close
    (split-adjusted, NOT dividend-adjusted, so shares x close is the market value). Returns date, ticker and the f_* columns."""
    g = grid.select("date", "ticker").sort("date")
    f = fund.sort("available_date")
    j = g.join_asof(f, left_on="date", right_on="available_date", by="ticker", strategy="backward")
    j = j.join(prices.select("date", "ticker", "close"), on=["date", "ticker"], how="left")
    fresh = (pl.col("date") - pl.col("available_date")).dt.total_days() <= MAX_AGE_DAYS
    mcap = pl.when((pl.col("shares") > 0) & (pl.col("close") > 0) & fresh).then(pl.col("shares") * pl.col("close"))
    assets = pl.when((pl.col("assets") > 0) & fresh).then(pl.col("assets"))
    equity = pl.when(fresh).then(pl.col("equity"))
    raw = {
        "f_btm": equity / mcap,
        "f_ey": pl.when(fresh).then(pl.col("net_income_ttm")) / mcap,
        "f_cfy": pl.when(fresh).then(pl.col("cfo_ttm")) / mcap,
        "f_sy": pl.when(fresh).then(pl.col("revenue_ttm")) / mcap,
        "f_gp": pl.when(fresh).then(pl.col("gross_profit_ttm")) / assets,
        "f_roe": pl.when(fresh & (pl.col("equity") > 0)).then(pl.col("net_income_ttm") / pl.col("equity")),
        "f_acc": pl.when(fresh).then(pl.col("net_income_ttm") - pl.col("cfo_ttm")) / assets,
        "f_ag": pl.when((pl.col("assets_prev") > 0) & fresh).then(pl.col("assets") / pl.col("assets_prev") - 1),
        "f_lev": (assets - equity) / assets,
    }
    j = j.with_columns([e.alias(n) for n, e in raw.items()]).with_columns(
        [pl.when(pl.col(n).is_finite()).then(pl.col(n)).alias(n) for n in FUND_COLS]
    )
    ranked = []
    for n in FUND_COLS:
        count = pl.col(n).is_not_null().sum().over("date")
        ranked.append(((pl.col(n).rank("average").over("date") - 1) / (count - 1).clip(lower_bound=1) - 0.5).alias(n))
    return j.select("date", "ticker", *ranked)
