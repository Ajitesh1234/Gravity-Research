"""Macro features — yield curve, VIX, dollar, inflation indicators.

Cross-joins macro time series to daily price dates via asof join.
"""

from __future__ import annotations

import polars as pl

from ._compat import min_kw


def compute_macro_features(
    prices: pl.DataFrame,
    macro_data: pl.DataFrame,
    config: dict,
) -> pl.DataFrame:
    """Compute macro-derived features and join to price data.

    Parameters
    ----------
    prices : pl.DataFrame
        Daily prices with columns: date, ticker, close, ...
    macro_data : pl.DataFrame
        FRED long-format with columns: date, series_id, value.
    config : dict
        Feature config from features.yaml ``macro`` section.

    Returns
    -------
    pl.DataFrame
        Prices with macro feature columns appended.
    """
    if macro_data is None or macro_data.height == 0:
        for col_name in [
            "m_yield_curve_slope",
            "m_yield_curve_curvature",
            "m_vix_zscore",
            "m_real_rate",
            "m_ted_spread_proxy",
            "m_dollar_momentum",
        ]:
            prices = prices.with_columns(pl.lit(None, dtype=pl.Float64).alias(col_name))
        return prices

    vix_sma_window: int = config.get("vix_sma_window", 20)
    dollar_window: int = config.get("dollar_momentum_window", 20)

    # Pivot macro data from long to wide format
    macro_wide = macro_data.pivot(on="series_id", index="date", values="value")
    macro_wide = macro_wide.sort("date")

    # Compute macro features on the wide table
    feature_exprs: list[pl.Expr] = []

    # Yield Curve Slope: 10Y - 2Y
    if "DGS10" in macro_wide.columns and "DGS2" in macro_wide.columns:
        feature_exprs.append((pl.col("DGS10") - pl.col("DGS2")).alias("m_yield_curve_slope"))

    # Yield Curve Curvature: 2*10Y - 2Y - 30Y
    if all(c in macro_wide.columns for c in ["DGS10", "DGS2", "DGS30"]):
        feature_exprs.append(
            (2 * pl.col("DGS10") - pl.col("DGS2") - pl.col("DGS30")).alias("m_yield_curve_curvature")
        )

    # VIX Z-Score
    if "VIXCLS" in macro_wide.columns:
        feature_exprs.append(
            (
                (
                    pl.col("VIXCLS")
                    - pl.col("VIXCLS").rolling_mean(window_size=vix_sma_window, **min_kw(1))
                )
                / pl.col("VIXCLS")
                .rolling_std(window_size=vix_sma_window, **min_kw(2))
                .clip(lower_bound=1e-10)
            ).alias("m_vix_zscore")
        )

    # Real Rate: 10Y - CPI YoY
    if "DGS10" in macro_wide.columns and "CPIAUCSL" in macro_wide.columns:
        feature_exprs.append(
            (
                pl.col("DGS10")
                - (pl.col("CPIAUCSL") / pl.col("CPIAUCSL").shift(252) - 1) * 100
            ).alias("m_real_rate")
        )

    # TED Spread Proxy: 2Y - Fed Funds
    if "DGS2" in macro_wide.columns and "DFF" in macro_wide.columns:
        feature_exprs.append((pl.col("DGS2") - pl.col("DFF")).alias("m_ted_spread_proxy"))

    # Dollar Momentum
    if "DTWEXBGS" in macro_wide.columns:
        feature_exprs.append(
            (pl.col("DTWEXBGS") / pl.col("DTWEXBGS").shift(dollar_window) - 1).alias("m_dollar_momentum")
        )

    if feature_exprs:
        macro_wide = macro_wide.with_columns(feature_exprs)

    # Select only feature columns + date
    macro_feature_cols = [c for c in macro_wide.columns if c.startswith("m_")]
    macro_subset = macro_wide.select(["date"] + macro_feature_cols)
    macro_subset = macro_subset.with_columns(pl.col("date").cast(pl.Date))

    # Asof join to price dates (each price date gets the latest macro data)
    prices = prices.sort("date")
    macro_subset = macro_subset.sort("date")

    # For asof join, we need a unique key — join on date only, then broadcast
    # Get unique dates from prices
    unique_dates = prices.select("date").unique().sort("date")

    merged_dates = unique_dates.join_asof(
        macro_subset,
        on="date",
        strategy="backward",
    )

    # Join back to prices
    result = prices.join(merged_dates, on="date", how="left")

    # Fill any missing macro columns
    for col_name in [
        "m_yield_curve_slope",
        "m_yield_curve_curvature",
        "m_vix_zscore",
        "m_real_rate",
        "m_ted_spread_proxy",
        "m_dollar_momentum",
    ]:
        if col_name not in result.columns:
            result = result.with_columns(pl.lit(None, dtype=pl.Float64).alias(col_name))

    return result
