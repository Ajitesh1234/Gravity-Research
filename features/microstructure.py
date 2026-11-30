"""Microstructure features — computed from OHLCV data only.

Implements: Amihud illiquidity, Roll spread, volume clock, Kyle's lambda proxy,
and close-to-VWAP distance.
"""

from __future__ import annotations

import polars as pl

from ._compat import min_kw


def compute_microstructure_features(
    df: pl.DataFrame,
    config: dict,
) -> pl.DataFrame:
    """Compute microstructure features from OHLCV data.

    Parameters
    ----------
    df : pl.DataFrame
        Must have columns: date, ticker, open, high, low, close, volume.
        Should already have ``log_return`` column (from technical features).
    config : dict
        Feature config from features.yaml ``microstructure`` section.

    Returns
    -------
    pl.DataFrame
        Original data with microstructure feature columns appended.
    """
    amihud_window: int = config.get("amihud_window", 20)
    roll_window: int = config.get("roll_window", 20)
    kyle_window: int = config.get("kyle_lambda_window", 20)
    vpin_buckets: int = config.get("vpin_buckets", 50)

    df = df.sort(["ticker", "date"])

    # Ensure log_return exists
    if "log_return" not in df.columns:
        df = df.with_columns(
            (pl.col("close") / pl.col("close").shift(1).over("ticker")).log().alias("log_return")
        )

    # ── 1. Amihud Illiquidity ──────────────────────────────────────────────
    # λ_Amihud = E[ |r_t| / (V_t * P_t) ]  (rolling mean)
    # Higher = more illiquid
    df = df.with_columns(
        (
            (
                pl.col("log_return").abs()
                / (pl.col("volume") * pl.col("close")).clip(lower_bound=1e-10)
            )
            .rolling_mean(window_size=amihud_window, **min_kw(1))
            .over("ticker")
            * 1e6  # Scale for readability
        ).alias("ms_amihud_illiquidity")
    )

    # ── 2. Roll Spread Estimator (Roll, 1984) ──────────────────────────────
    # Spread = 2 * sqrt( -Cov(ΔP_t, ΔP_{t-1}) )  if cov < 0, else 0
    # Using price changes (not returns) for Roll's original formulation
    df = df.with_columns(
        (pl.col("close") - pl.col("close").shift(1).over("ticker")).alias("_delta_p"),
    )
    df = df.with_columns(
        pl.col("_delta_p").shift(1).over("ticker").alias("_delta_p_lag1"),
    )

    # Rolling covariance: Cov(X,Y) = E[XY] - E[X]*E[Y]
    df = df.with_columns(
        (pl.col("_delta_p") * pl.col("_delta_p_lag1")).alias("_dp_cross"),
    )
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
        (
            pl.when(pl.col("_roll_cov") < 0)
            .then(2 * (-pl.col("_roll_cov")).sqrt())
            .otherwise(0.0)
        ).alias("ms_roll_spread")
    )
    df = df.drop(["_delta_p", "_delta_p_lag1", "_dp_cross", "_roll_cov"])

    # ── 3. Volume Clock (cumulative volume bucket indicator) ───────────────
    # Assign each bar to a volume bucket based on cumulative volume
    df = df.with_columns(
        pl.col("volume").cum_sum().over("ticker").alias("_cum_vol"),
    )
    df = df.with_columns(
        (
            pl.col("_cum_vol")
            / (pl.col("_cum_vol").max().over("ticker").clip(lower_bound=1) / vpin_buckets)
        )
        .floor()
        .cast(pl.Int64)
        .alias("ms_volume_bucket")
    )
    df = df.drop(["_cum_vol"])

    # ── 4. Kyle's Lambda Proxy ─────────────────────────────────────────────
    # Simplified: rolling ratio of |price change| to signed volume
    # λ ≈ Cov(ΔP, SignedVol) / Var(SignedVol)
    df = df.with_columns(
        (
            pl.when(pl.col("close") > pl.col("close").shift(1).over("ticker"))
            .then(pl.col("volume"))
            .when(pl.col("close") < pl.col("close").shift(1).over("ticker"))
            .then(-pl.col("volume"))
            .otherwise(0)
        ).alias("_signed_vol"),
        (pl.col("close") - pl.col("close").shift(1).over("ticker")).alias("_price_change"),
    )

    # Rolling covariance of price change and signed volume
    df = df.with_columns(
        (pl.col("_price_change") * pl.col("_signed_vol")).alias("_pv_cross"),
    )
    df = df.with_columns(
        (
            pl.col("_pv_cross").rolling_mean(window_size=kyle_window, **min_kw(2)).over("ticker")
            - (
                pl.col("_price_change").rolling_mean(window_size=kyle_window, **min_kw(2)).over("ticker")
                * pl.col("_signed_vol").rolling_mean(window_size=kyle_window, **min_kw(2)).over("ticker")
            )
        ).alias("_cov_pv"),
        (
            pl.col("_signed_vol").rolling_var(window_size=kyle_window, **min_kw(2)).over("ticker")
        ).alias("_var_sv"),
    )
    df = df.with_columns(
        (pl.col("_cov_pv") / pl.col("_var_sv").clip(lower_bound=1e-10)).alias("ms_kyle_lambda")
    )
    df = df.drop(["_signed_vol", "_price_change", "_pv_cross", "_cov_pv", "_var_sv"])

    # ── 5. Close-to-VWAP Distance ─────────────────────────────────────────
    # Normalized distance: (close - vwap) / close
    if "vwap" in df.columns:
        df = df.with_columns(
            ((pl.col("close") - pl.col("vwap")) / pl.col("close").clip(lower_bound=1e-10)).alias(
                "ms_close_to_vwap"
            )
        )
    else:
        # Compute inline VWAP
        df = df.with_columns(
            (
                (
                    ((pl.col("high") + pl.col("low") + pl.col("close")) / 3 * pl.col("volume"))
                    .cum_sum()
                    .over("ticker")
                )
                / pl.col("volume").cum_sum().over("ticker").clip(lower_bound=1)
            ).alias("_vwap_inline")
        )
        df = df.with_columns(
            (
                (pl.col("close") - pl.col("_vwap_inline")) / pl.col("close").clip(lower_bound=1e-10)
            ).alias("ms_close_to_vwap")
        )
        df = df.drop(["_vwap_inline"])

    return df
