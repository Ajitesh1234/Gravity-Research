"""Microstructure features — causal, start-date-invariant OHLCV expressions.

Implements: Amihud illiquidity, Roll spread, causal trailing volume bucket,
Kyle's lambda proxy, and rolling VWAP distance. Zero full-sample maxima.
"""

from __future__ import annotations

import polars as pl

from ._compat import min_kw


def compute_microstructure_features(
    df: pl.DataFrame,
    config: dict,
) -> pl.DataFrame:
    """Compute strictly causal microstructure features from OHLCV data."""
    amihud_window: int = int(config.get("amihud_window", 20))
    roll_window: int = int(config.get("roll_window", 20))
    kyle_window: int = int(config.get("kyle_lambda_window", 20))
    vpin_buckets: int = int(config.get("vpin_buckets", 50))
    vol_window: int = int(config.get("volume_bucket_window", 60))

    df = df.sort(["ticker", "date"])

    if "log_return" not in df.columns:
        df = df.with_columns(
            (pl.col("close") / pl.col("close").shift(1).over("ticker")).log().alias("log_return")
        )

    # ── 1. Amihud Illiquidity ───────────────────────────────────────────────
    df = df.with_columns(
        (
            (pl.col("log_return").abs() / (pl.col("volume") * pl.col("close")).clip(lower_bound=1e-10))
            .rolling_mean(window_size=amihud_window, **min_kw(1))
            .over("ticker")
            * 1e6
        ).alias("ms_amihud_illiquidity")
    )

    # ── 2. Roll Spread Estimator (Roll, 1984) ───────────────────────────────
    df = df.with_columns((pl.col("close") - pl.col("close").shift(1).over("ticker")).alias("_delta_p"))
    df = df.with_columns(pl.col("_delta_p").shift(1).over("ticker").alias("_delta_p_lag1"))
    df = df.with_columns((pl.col("_delta_p") * pl.col("_delta_p_lag1")).alias("_dp_cross"))
    df = df.with_columns(
        (
            pl.col("_dp_cross").rolling_mean(window_size=roll_window, **min_kw(2)).over("ticker")
            - (
                pl.col("_delta_p").rolling_mean(window_size=roll_window, **min_kw(2)).over("ticker")
                * pl.col("_delta_p_lag1").rolling_mean(window_size=roll_window, **min_kw(2)).over("ticker")
            )
        ).alias("_roll_cov")
    )
    df = df.with_columns(
        pl.when(pl.col("_roll_cov") < 0)
        .then(2.0 * (-pl.col("_roll_cov")).sqrt())
        .otherwise(0.0)
        .alias("ms_roll_spread")
    )
    df = df.drop(["_delta_p", "_delta_p_lag1", "_dp_cross", "_roll_cov"])

    # ── 3. Causal Rolling Volume Intensity Bucket (no future .max() leak) ───
    df = df.with_columns(
        pl.col("volume").rolling_max(window_size=vol_window, **min_kw(1)).over("ticker").alias("_vol_rmax")
    )
    df = df.with_columns(
        (
            (pl.col("volume") / pl.col("_vol_rmax").clip(lower_bound=1.0)).clip(lower_bound=0.0, upper_bound=0.9999)
            * vpin_buckets
        )
        .floor()
        .cast(pl.Int64)
        .alias("ms_volume_bucket")
    )
    df = df.drop(["_vol_rmax"])

    # ── 4. Kyle's Lambda Proxy ──────────────────────────────────────────────
    df = df.with_columns(
        (
            pl.when(pl.col("close") > pl.col("close").shift(1).over("ticker"))
            .then(pl.col("volume"))
            .when(pl.col("close") < pl.col("close").shift(1).over("ticker"))
            .then(-pl.col("volume"))
            .otherwise(0.0)
        ).alias("_signed_vol"),
        (pl.col("close") - pl.col("close").shift(1).over("ticker")).alias("_price_change"),
    )
    df = df.with_columns((pl.col("_price_change") * pl.col("_signed_vol")).alias("_pv_cross"))
    df = df.with_columns(
        (
            pl.col("_pv_cross").rolling_mean(window_size=kyle_window, **min_kw(2)).over("ticker")
            - (
                pl.col("_price_change").rolling_mean(window_size=kyle_window, **min_kw(2)).over("ticker")
                * pl.col("_signed_vol").rolling_mean(window_size=kyle_window, **min_kw(2)).over("ticker")
            )
        ).alias("_cov_pv"),
        pl.col("_signed_vol").rolling_var(window_size=kyle_window, **min_kw(2)).over("ticker").alias("_var_sv"),
    )
    df = df.with_columns((pl.col("_cov_pv") / pl.col("_var_sv").clip(lower_bound=1e-10)).alias("ms_kyle_lambda"))
    df = df.drop(["_signed_vol", "_price_change", "_pv_cross", "_cov_pv", "_var_sv"])

    # ── 5. Close-to-VWAP Distance (20-day rolling VWAP fallback) ────────────
    if "vwap" in df.columns:
        df = df.with_columns(
            ((pl.col("close") - pl.col("vwap")) / pl.col("close").clip(lower_bound=1e-10)).alias("ms_close_to_vwap")
        )
    else:
        df = df.with_columns(
            (((pl.col("high") + pl.col("low") + pl.col("close")) / 3.0) * pl.col("volume")).alias("_pv_inline")
        )
        df = df.with_columns(
            (
                pl.col("_pv_inline").rolling_sum(window_size=20, **min_kw(1)).over("ticker")
                / pl.col("volume").rolling_sum(window_size=20, **min_kw(1)).over("ticker").clip(lower_bound=1.0)
            ).alias("_vwap_inline")
        )
        df = df.with_columns(
            ((pl.col("close") - pl.col("_vwap_inline")) / pl.col("close").clip(lower_bound=1e-10)).alias(
                "ms_close_to_vwap"
            )
        )
        df = df.drop(["_pv_inline", "_vwap_inline"])

    return df
