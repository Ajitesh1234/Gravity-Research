"""Cross-sectional & relative-strength factors — pure Polars expressions.

All cross-sectional ranks and market-residual metrics are computed per ``date``
using ``.over("date")`` with zero lookahead leakage.
"""

from __future__ import annotations

import polars as pl

from ._compat import min_kw


def compute_cross_sectional_features(
    df: pl.DataFrame,
    config: dict | None = None,
) -> pl.DataFrame:
    """Compute cross-sectional percentile ranks, beta, and idiosyncratic vol.

    Parameters
    ----------
    df : pl.DataFrame
        Feature matrix sorted by (ticker, date) containing ``log_return`` and
        technical/microstructure columns.
    config : dict | None
        Optional config dictionary from ``features.yaml`` ``cross_sectional``.

    Returns
    -------
    pl.DataFrame
        DataFrame with ``cs_*`` cross-sectional factor columns appended.
    """
    cfg = config or {}
    beta_window: int = int(cfg.get("beta_window", 60))
    idio_window: int = int(cfg.get("idio_window", 20))

    df = df.sort(["ticker", "date"])

    if "log_return" not in df.columns:
        df = df.with_columns(
            (pl.col("close") / pl.col("close").shift(1).over("ticker")).log().alias("log_return")
        )

    # 1. Equal-weight cross-sectional market proxy return per date
    df = df.with_columns(
        pl.col("log_return").mean().over("date").alias("_mkt_ret"),
        pl.len().over("date").cast(pl.Float64).alias("_n_assets"),
    )

    # 2. Cross-sectional excess return & 1-day reversal Z-score
    df = df.with_columns(
        (pl.col("log_return") - pl.col("_mkt_ret")).alias("_excess_ret_1d"),
        (
            (pl.col("log_return") - pl.col("_mkt_ret"))
            / pl.col("log_return").std().over("date").clip(lower_bound=1e-10)
        ).alias("cs_zscore_ret_1d"),
    )

    # 3. Rolling beta to universe proxy & idiosyncratic volatility
    df = df.with_columns(
        (pl.col("log_return") * pl.col("_mkt_ret")).alias("_rm_cross"),
    )
    df = df.with_columns(
        (
            pl.col("_rm_cross").rolling_mean(window_size=beta_window, **min_kw(10)).over("ticker")
            - (
                pl.col("log_return").rolling_mean(window_size=beta_window, **min_kw(10)).over("ticker")
                * pl.col("_mkt_ret").rolling_mean(window_size=beta_window, **min_kw(10)).over("ticker")
            )
        ).alias("_cov_rm"),
        pl.col("_mkt_ret").rolling_var(window_size=beta_window, **min_kw(10)).over("ticker").alias("_var_m"),
    )
    df = df.with_columns(
        (pl.col("_cov_rm") / pl.col("_var_m").clip(lower_bound=1e-10))
        .clip(lower_bound=-3.0, upper_bound=3.0)
        .alias(f"cs_beta_{beta_window}")
    )
    df = df.with_columns(
        (pl.col("log_return") - pl.col(f"cs_beta_{beta_window}") * pl.col("_mkt_ret")).alias("_idio_ret")
    )
    df = df.with_columns(
        (
            pl.col("_idio_ret").rolling_std(window_size=idio_window, **min_kw(5)).over("ticker")
            * (252**0.5)
        ).alias(f"cs_idio_vol_{idio_window}")
    )

    # 4. Volatility-adjusted momentum (Sharpe-like trend score)
    if "momentum_60" in df.columns and "realized_vol_60" in df.columns:
        df = df.with_columns(
            (pl.col("momentum_60") / pl.col("realized_vol_60").clip(lower_bound=1e-4)).alias("cs_risk_adj_mom_60")
        )
    if "momentum_20" in df.columns and "realized_vol_20" in df.columns:
        df = df.with_columns(
            (pl.col("momentum_20") / pl.col("realized_vol_20").clip(lower_bound=1e-4)).alias("cs_risk_adj_mom_20")
        )

    # 5. Cross-sectional percentile ranks centered in [-0.5, +0.5] per date
    rank_candidates = {
        "momentum_20": "cs_rank_mom_20",
        "momentum_60": "cs_rank_mom_60",
        "realized_vol_20": "cs_rank_vol_20",
        "rsi_14": "cs_rank_rsi_14",
        "volume_sma_ratio": "cs_rank_volume_ratio",
        "ms_amihud_illiquidity": "cs_rank_amihud",
    }
    rank_exprs = [
        (
            (pl.col(src).rank(method="average").over("date") - 1.0)
            / (pl.col("_n_assets") - 1.0).clip(lower_bound=1.0)
            - 0.5
        ).alias(dst)
        for src, dst in rank_candidates.items()
        if src in df.columns
    ]
    if rank_exprs:
        df = df.with_columns(rank_exprs)

    drop_tmp = [
        "_mkt_ret",
        "_n_assets",
        "_excess_ret_1d",
        "_rm_cross",
        "_cov_rm",
        "_var_m",
        "_idio_ret",
    ]
    return df.drop([c for c in drop_tmp if c in df.columns])
