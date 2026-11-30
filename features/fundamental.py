"""Fundamental features — financial ratios with Point-in-Time alignment.

Joins quarterly fundamentals to daily prices via asof join to prevent lookahead.
"""

from __future__ import annotations

import polars as pl


def compute_fundamental_features(
    prices: pl.DataFrame,
    fundamentals: pl.DataFrame,
    config: dict,
) -> pl.DataFrame:
    """Compute fundamental ratio features with PIT alignment.

    Parameters
    ----------
    prices : pl.DataFrame
        Daily prices with columns: date, ticker, close, volume (+ others).
    fundamentals : pl.DataFrame
        Quarterly data with columns: ticker, pit_date (publish date),
        revenue, net_income, total_equity, total_assets, total_debt,
        current_assets, current_liabilities, gross_profit, operating_income,
        free_cash_flow, shares_outstanding, book_value_per_share.
    config : dict
        Feature config from features.yaml ``fundamental`` section.

    Returns
    -------
    pl.DataFrame
        Prices with fundamental feature columns appended.
    """
    if fundamentals is None or fundamentals.height == 0:
        # Return prices with null fundamental columns
        ratio_names = config.get("ratios", [
            "pe", "pb", "ps", "ev_ebitda", "roe", "roa",
            "debt_equity", "current_ratio", "gross_margin",
            "operating_margin", "fcf_yield",
        ])
        for name in ratio_names:
            prices = prices.with_columns(pl.lit(None, dtype=pl.Float64).alias(f"f_{name}"))
        return prices

    # Ensure date types
    fundamentals = fundamentals.with_columns(pl.col("pit_date").cast(pl.Date))
    prices = prices.with_columns(pl.col("date").cast(pl.Date))

    # Sort for asof join
    fundamentals = fundamentals.sort(["ticker", "pit_date"])
    prices = prices.sort(["ticker", "date"])

    # Compute ratios on fundamentals data
    eps = 1e-10  # avoid division by zero

    fund_features = fundamentals.with_columns(
        # Earnings per share
        (pl.col("net_income") / pl.col("shares_outstanding").clip(lower_bound=eps)).alias("_eps"),
        # Book value per share
        (pl.col("total_equity") / pl.col("shares_outstanding").clip(lower_bound=eps)).alias("_bvps"),
        # Revenue per share
        (pl.col("revenue") / pl.col("shares_outstanding").clip(lower_bound=eps)).alias("_rps"),
        # ROE
        (pl.col("net_income") / pl.col("total_equity").clip(lower_bound=eps)).alias("f_roe"),
        # ROA
        (pl.col("net_income") / pl.col("total_assets").clip(lower_bound=eps)).alias("f_roa"),
        # Debt to equity
        (pl.col("total_debt") / pl.col("total_equity").clip(lower_bound=eps)).alias("f_debt_equity"),
        # Current ratio
        (pl.col("current_assets") / pl.col("current_liabilities").clip(lower_bound=eps)).alias("f_current_ratio"),
        # Gross margin
        (pl.col("gross_profit") / pl.col("revenue").clip(lower_bound=eps)).alias("f_gross_margin"),
        # Operating margin
        (pl.col("operating_income") / pl.col("revenue").clip(lower_bound=eps)).alias("f_operating_margin"),
    )

    # Select only feature columns for the join
    join_cols = [
        "ticker",
        "pit_date",
        "_eps",
        "_bvps",
        "_rps",
        "f_roe",
        "f_roa",
        "f_debt_equity",
        "f_current_ratio",
        "f_gross_margin",
        "f_operating_margin",
    ]

    # Add optional columns if they exist
    if "free_cash_flow" in fundamentals.columns:
        fund_features = fund_features.with_columns(
            pl.col("free_cash_flow").alias("_fcf")
        )
        join_cols.append("_fcf")

    available_cols = [c for c in join_cols if c in fund_features.columns]
    fund_subset = fund_features.select(available_cols)

    # Asof join: for each price date, find the most recent fundamental data
    # This ensures point-in-time correctness (no lookahead bias)
    result = prices.join_asof(
        fund_subset,
        left_on="date",
        right_on="pit_date",
        by="ticker",
        strategy="backward",
    )

    # Compute price-dependent ratios
    result = result.with_columns(
        # P/E ratio
        (pl.col("close") / pl.col("_eps").clip(lower_bound=eps)).alias("f_pe"),
        # P/B ratio
        (pl.col("close") / pl.col("_bvps").clip(lower_bound=eps)).alias("f_pb"),
        # P/S ratio
        (pl.col("close") / pl.col("_rps").clip(lower_bound=eps)).alias("f_ps"),
    )

    # FCF yield if available
    if "_fcf" in result.columns:
        result = result.with_columns(
            (pl.col("_fcf") / (pl.col("close") * pl.col("_eps").clip(lower_bound=eps))).alias("f_fcf_yield")
        )
    else:
        result = result.with_columns(pl.lit(None, dtype=pl.Float64).alias("f_fcf_yield"))

    # EV/EBITDA placeholder (requires market cap and enterprise value)
    result = result.with_columns(pl.lit(None, dtype=pl.Float64).alias("f_ev_ebitda"))

    # Drop temporary columns
    temp_cols = [c for c in result.columns if c.startswith("_")]
    result = result.drop(temp_cols)

    return result
