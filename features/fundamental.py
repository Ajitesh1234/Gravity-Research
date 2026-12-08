"""Fundamental features — financial, quality, and accruals ratios with PIT alignment.

Joins quarterly SEC EDGAR / SimFin fundamentals to daily prices via backward
``join_asof`` on ``pit_date`` to strictly prevent lookahead bias.
"""

from __future__ import annotations

import polars as pl


def compute_fundamental_features(
    prices: pl.DataFrame,
    fundamentals: pl.DataFrame,
    config: dict | None = None,
) -> pl.DataFrame:
    """Compute fundamental quality, value, and accruals features with PIT alignment."""
    cfg = config or {}
    default_cols = [
        "f_pe",
        "f_pb",
        "f_ps",
        "f_ev_ebitda",
        "f_roe",
        "f_roa",
        "f_debt_equity",
        "f_current_ratio",
        "f_gross_margin",
        "f_operating_margin",
        "f_fcf_yield",
        "f_gross_profitability",
        "f_sloan_accruals",
    ]
    if fundamentals is None or fundamentals.height == 0:
        for name in default_cols:
            if name not in prices.columns:
                prices = prices.with_columns(pl.lit(None, dtype=pl.Float64).alias(name))
        return prices

    fundamentals = fundamentals.with_columns(pl.col("pit_date").cast(pl.Date)).sort(["ticker", "pit_date"])
    prices = prices.with_columns(pl.col("date").cast(pl.Date)).sort(["ticker", "date"])

    eps = 1e-10
    exprs: list[pl.Expr] = [
        (pl.col("net_income") / pl.col("shares_outstanding").clip(lower_bound=eps)).alias("_eps"),
        (pl.col("total_equity") / pl.col("shares_outstanding").clip(lower_bound=eps)).alias("_bvps"),
        (pl.col("revenue") / pl.col("shares_outstanding").clip(lower_bound=eps)).alias("_rps"),
        (pl.col("net_income") / pl.col("total_equity").clip(lower_bound=eps)).alias("f_roe"),
        (pl.col("net_income") / pl.col("total_assets").clip(lower_bound=eps)).alias("f_roa"),
        (pl.col("total_debt") / pl.col("total_equity").clip(lower_bound=eps)).alias("f_debt_equity"),
        (pl.col("current_assets") / pl.col("current_liabilities").clip(lower_bound=eps)).alias("f_current_ratio"),
        (pl.col("gross_profit") / pl.col("revenue").clip(lower_bound=eps)).alias("f_gross_margin"),
        (pl.col("operating_income") / pl.col("revenue").clip(lower_bound=eps)).alias("f_operating_margin"),
        # Novy-Marx (2013) Gross Profitability factor
        (pl.col("gross_profit") / pl.col("total_assets").clip(lower_bound=eps)).alias("f_gross_profitability"),
    ]
    if "operating_cash_flow" in fundamentals.columns:
        exprs.append(
            ((pl.col("net_income") - pl.col("operating_cash_flow")) / pl.col("total_assets").clip(lower_bound=eps)).alias(
                "f_sloan_accruals"
            )
        )
    else:
        exprs.append(pl.lit(None, dtype=pl.Float64).alias("f_sloan_accruals"))

    if "free_cash_flow" in fundamentals.columns:
        exprs.append(
            (pl.col("free_cash_flow") / pl.col("shares_outstanding").clip(lower_bound=eps)).alias("_fcf_ps")
        )
    if "total_debt" in fundamentals.columns:
        exprs.append(
            (pl.col("total_debt") / pl.col("shares_outstanding").clip(lower_bound=eps)).alias("_debt_ps")
        )
    if "operating_income" in fundamentals.columns:
        exprs.append(
            (pl.col("operating_income") / pl.col("shares_outstanding").clip(lower_bound=eps)).alias("_ebit_ps")
        )

    fund_features = fundamentals.with_columns(exprs)
    keep_cols = [
        c
        for c in [
            "ticker",
            "pit_date",
            "_eps",
            "_bvps",
            "_rps",
            "_fcf_ps",
            "_debt_ps",
            "_ebit_ps",
            "f_roe",
            "f_roa",
            "f_debt_equity",
            "f_current_ratio",
            "f_gross_margin",
            "f_operating_margin",
            "f_gross_profitability",
            "f_sloan_accruals",
        ]
        if c in fund_features.columns
    ]

    result = prices.join_asof(
        fund_features.select(keep_cols),
        left_on="date",
        right_on="pit_date",
        by="ticker",
        strategy="backward",
    )

    result = result.with_columns(
        (pl.col("close") / pl.col("_eps").clip(lower_bound=eps)).alias("f_pe"),
        (pl.col("close") / pl.col("_bvps").clip(lower_bound=eps)).alias("f_pb"),
        (pl.col("close") / pl.col("_rps").clip(lower_bound=eps)).alias("f_ps"),
    )

    if "_fcf_ps" in result.columns:
        result = result.with_columns(
            (pl.col("_fcf_ps") / pl.col("close").clip(lower_bound=eps)).alias("f_fcf_yield")
        )
    else:
        result = result.with_columns(pl.lit(None, dtype=pl.Float64).alias("f_fcf_yield"))

    if "_debt_ps" in result.columns and "_ebit_ps" in result.columns:
        result = result.with_columns(
            ((pl.col("close") + pl.col("_debt_ps")) / pl.col("_ebit_ps").clip(lower_bound=eps)).alias("f_ev_ebitda")
        )
    else:
        result = result.with_columns(pl.lit(None, dtype=pl.Float64).alias("f_ev_ebitda"))

    temp_cols = [c for c in result.columns if c.startswith("_")]
    return result.drop(temp_cols)
