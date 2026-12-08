"""Standalone inference feature pipeline (zero Colab/training dependencies).

Produces the exact same technical, microstructure, cross-sectional, and macro
feature schema used in training, with strict point-in-time cutoff safety.
"""

from __future__ import annotations

import inspect
import json
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

_MIN_KEY = "min_samples" if "min_samples" in inspect.signature(pl.Expr.rolling_mean).parameters else "min_periods"


def _min_kw(n: int) -> dict[str, int]:
    return {_MIN_KEY: n}


DEFAULT_TECHNICAL_CONFIG: dict[str, Any] = {
    "windows": [5, 10, 20, 60, 120, 252],
    "rsi_period": 14,
    "macd": {"fast": 12, "slow": 26, "signal": 9},
    "bb_period": 20,
    "bb_std": 2.0,
    "atr_period": 14,
    "zscore_window": 20,
    "volume_sma_window": 20,
    "fracdiff_d": 0.4,
    "fracdiff_thres": 0.001,
}

DEFAULT_MICROSTRUCTURE_CONFIG: dict[str, Any] = {
    "vpin_buckets": 50,
    "amihud_window": 20,
    "roll_window": 20,
    "kyle_lambda_window": 20,
}

OHLCV_BASE_COLS = {"date", "ticker", "open", "high", "low", "close", "volume"}


def _fracdiff_weights(d: float = 0.4, thres: float = 1e-3, max_width: int = 100) -> np.ndarray:
    weights: list[float] = [1.0]
    k = 1
    while k < max_width:
        w_k = -weights[-1] * ((d - k + 1.0) / k)
        if abs(w_k) < thres:
            break
        weights.append(w_k)
        k += 1
    return np.array(weights[::-1], dtype=np.float64)


def _fracdiff_log_series(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    n = len(values)
    width = len(weights)
    out = np.full(n, np.nan, dtype=np.float64)
    if n < width:
        return out
    safe_vals = np.where(values > 0, np.log(values), np.nan)
    windows = np.lib.stride_tricks.sliding_window_view(safe_vals, window_shape=width)
    out[width - 1 :] = windows @ weights
    return out


def _compute_technical_polars(df: pl.DataFrame, config: dict[str, Any]) -> pl.DataFrame:
    """Pure Polars technical feature computation matching features/technical.py schema."""
    windows: list[int] = config.get("windows", [5, 10, 20, 60, 120, 252])
    rsi_period: int = config.get("rsi_period", 14)
    macd_cfg = config.get("macd", {"fast": 12, "slow": 26, "signal": 9})
    if isinstance(macd_cfg, list):
        macd_fast, macd_slow, macd_signal = macd_cfg[0], macd_cfg[1], macd_cfg[2]
    else:
        macd_fast = macd_cfg.get("fast", 12)
        macd_slow = macd_cfg.get("slow", 26)
        macd_signal = macd_cfg.get("signal", 9)
    bb_period: int = config.get("bb_period", 20)
    bb_std: float = config.get("bb_std", 2.0)
    atr_period: int = config.get("atr_period", 14)
    zscore_window: int = config.get("zscore_window", 20)
    vol_sma_window: int = config.get("volume_sma_window", 20)
    fracdiff_d: float = float(config.get("fracdiff_d", 0.4))
    fracdiff_thres: float = float(config.get("fracdiff_thres", 1e-3))

    df = df.sort(["ticker", "date"])
    df = df.with_columns(pl.col("close").shift(1).over("ticker").alias("_prev_close"))

    df = df.with_columns((pl.col("close") / pl.col("_prev_close")).log().alias("log_return"))

    for w in windows:
        df = df.with_columns(
            (
                pl.col("log_return")
                .rolling_std(window_size=w, **_min_kw(max(2, w // 2)))
                .over("ticker")
                * (252**0.5)
            ).alias(f"realized_vol_{w}")
        )

    df = df.with_columns(
        pl.col("log_return").clip(lower_bound=0.0).alias("_gain"),
        (-pl.col("log_return").clip(upper_bound=0.0)).alias("_loss"),
    )
    df = df.with_columns(
        pl.col("_gain").ewm_mean(span=rsi_period, ignore_nulls=True).over("ticker").alias("_avg_gain"),
        pl.col("_loss").ewm_mean(span=rsi_period, ignore_nulls=True).over("ticker").alias("_avg_loss"),
    )
    df = df.with_columns(
        (100.0 - 100.0 / (1.0 + pl.col("_avg_gain") / pl.col("_avg_loss").clip(lower_bound=1e-10))).alias(
            f"rsi_{rsi_period}"
        )
    )
    df = df.drop(["_gain", "_loss", "_avg_gain", "_avg_loss"])

    df = df.with_columns(
        pl.col("close").ewm_mean(span=macd_fast, ignore_nulls=True).over("ticker").alias("_ema_fast"),
        pl.col("close").ewm_mean(span=macd_slow, ignore_nulls=True).over("ticker").alias("_ema_slow"),
    )
    df = df.with_columns(
        ((pl.col("_ema_fast") - pl.col("_ema_slow")) / pl.col("close").clip(lower_bound=1e-10)).alias("macd_line")
    )
    df = df.with_columns(
        pl.col("macd_line").ewm_mean(span=macd_signal, ignore_nulls=True).over("ticker").alias("macd_signal")
    )
    df = df.with_columns((pl.col("macd_line") - pl.col("macd_signal")).alias("macd_histogram"))
    df = df.drop(["_ema_fast", "_ema_slow"])

    df = df.with_columns(
        pl.col("close").rolling_mean(window_size=bb_period, **_min_kw(1)).over("ticker").alias("bb_middle"),
        pl.col("close").rolling_std(window_size=bb_period, **_min_kw(2)).over("ticker").alias("_bb_std"),
    )
    df = df.with_columns(
        (pl.col("bb_middle") + bb_std * pl.col("_bb_std")).alias("bb_upper"),
        (pl.col("bb_middle") - bb_std * pl.col("_bb_std")).alias("bb_lower"),
    )
    df = df.with_columns(
        (
            (pl.col("close") - pl.col("bb_lower"))
            / (pl.col("bb_upper") - pl.col("bb_lower")).clip(lower_bound=1e-10)
        ).alias("bb_pct_b")
    )
    df = df.drop(["_bb_std"])

    df = df.with_columns(
        pl.max_horizontal(
            pl.col("high") - pl.col("low"),
            (pl.col("high") - pl.col("_prev_close")).abs(),
            (pl.col("low") - pl.col("_prev_close")).abs(),
        ).alias("_true_range")
    )
    df = df.with_columns(
        (
            pl.col("_true_range").ewm_mean(span=atr_period, ignore_nulls=True).over("ticker")
            / pl.col("close").clip(lower_bound=1e-10)
        ).alias(f"atr_{atr_period}")
    )
    df = df.drop(["_true_range"])

    df = df.with_columns(
        pl.when(pl.col("close") > pl.col("_prev_close"))
        .then(pl.col("volume"))
        .when(pl.col("close") < pl.col("_prev_close"))
        .then(-pl.col("volume"))
        .otherwise(0.0)
        .alias("_obv_delta")
    )
    df = df.with_columns(pl.col("_obv_delta").cum_sum().over("ticker").alias("obv"))
    df = df.with_columns(
        (
            (pl.col("obv") - pl.col("obv").rolling_mean(window_size=20, **_min_kw(1)).over("ticker"))
            / pl.col("obv").rolling_std(window_size=20, **_min_kw(2)).over("ticker").clip(lower_bound=1.0)
        ).alias("obv_zscore_20")
    )
    df = df.drop(["_obv_delta"])

    df = df.with_columns(
        (
            ((pl.col("high") + pl.col("low") + pl.col("close")) / 3.0 * pl.col("volume")).cum_sum().over("ticker")
            / pl.col("volume").cum_sum().over("ticker").clip(lower_bound=1.0)
        ).alias("vwap")
    )
    df = df.with_columns(
        ((pl.col("close") - pl.col("vwap")) / pl.col("close").clip(lower_bound=1e-10)).alias("close_to_vwap")
    )

    df = df.with_columns(
        (
            (pl.col("close") - pl.col("close").rolling_mean(window_size=zscore_window, **_min_kw(1)).over("ticker"))
            / pl.col("close")
            .rolling_std(window_size=zscore_window, **_min_kw(2))
            .over("ticker")
            .clip(lower_bound=1e-10)
        ).alias(f"zscore_{zscore_window}")
    )

    for w in windows:
        df = df.with_columns(
            (pl.col("close") / pl.col("close").shift(w).over("ticker") - 1.0).alias(f"momentum_{w}")
        )

    df = df.with_columns(
        (
            pl.col("volume")
            / pl.col("volume").rolling_mean(window_size=vol_sma_window, **_min_kw(1)).over("ticker").clip(lower_bound=1.0)
        ).alias("volume_sma_ratio")
    )

    df = df.with_columns(
        ((pl.col("high") - pl.col("low")) / pl.col("close").clip(lower_bound=1e-10)).alias("high_low_range"),
        ((pl.col("close") - pl.col("high")) / pl.col("high").clip(lower_bound=1e-10)).alias("close_to_high"),
        ((pl.col("close") - pl.col("low")) / pl.col("low").clip(lower_bound=1e-10)).alias("close_to_low"),
    )

    df = df.with_columns((pl.col("open") / pl.col("_prev_close") - 1.0).alias("gap"))

    weights = _fracdiff_weights(d=fracdiff_d, thres=fracdiff_thres)
    df = df.with_columns(
        pl.col("close")
        .map_batches(lambda s: pl.Series(_fracdiff_log_series(s.to_numpy(), weights)), return_dtype=pl.Float64)
        .over("ticker")
        .alias("fracdiff_close")
    )

    return df.drop(["_prev_close"])


def _compute_microstructure_polars(df: pl.DataFrame, config: dict[str, Any]) -> pl.DataFrame:
    """Pure Polars microstructure features matching features/microstructure.py schema."""
    amihud_window = int(config.get("amihud_window", 20))
    roll_window = int(config.get("roll_window", 20))
    kyle_window = int(config.get("kyle_lambda_window", 20))
    vpin_buckets = int(config.get("vpin_buckets", 50))

    df = df.sort(["ticker", "date"])
    df = df.with_columns(
        (
            (pl.col("log_return").abs() / (pl.col("volume") * pl.col("close")).clip(lower_bound=1e-10))
            .rolling_mean(window_size=amihud_window, **_min_kw(1))
            .over("ticker")
            * 1e6
        ).alias("ms_amihud_illiquidity"),
        (pl.col("close") - pl.col("close").shift(1).over("ticker")).alias("_delta_p"),
    )
    df = df.with_columns(pl.col("_delta_p").shift(1).over("ticker").alias("_delta_p_lag1"))
    df = df.with_columns((pl.col("_delta_p") * pl.col("_delta_p_lag1")).alias("_dp_cross"))
    df = df.with_columns(
        (
            pl.col("_dp_cross").rolling_mean(window_size=roll_window, **_min_kw(2)).over("ticker")
            - (
                pl.col("_delta_p").rolling_mean(window_size=roll_window, **_min_kw(2)).over("ticker")
                * pl.col("_delta_p_lag1").rolling_mean(window_size=roll_window, **_min_kw(2)).over("ticker")
            )
        ).alias("_roll_cov")
    )
    df = df.with_columns(
        pl.when(pl.col("_roll_cov") < 0).then(2.0 * (-pl.col("_roll_cov")).sqrt()).otherwise(0.0).alias(
            "ms_roll_spread"
        ),
        pl.col("volume").cum_sum().over("ticker").alias("_cum_vol"),
    )
    df = df.with_columns(
        (pl.col("_cum_vol") / (pl.col("_cum_vol").max().over("ticker").clip(lower_bound=1.0) / vpin_buckets))
        .floor()
        .cast(pl.Int64)
        .alias("ms_volume_bucket"),
        (
            pl.when(pl.col("close") > pl.col("close").shift(1).over("ticker"))
            .then(pl.col("volume"))
            .when(pl.col("close") < pl.col("close").shift(1).over("ticker"))
            .then(-pl.col("volume"))
            .otherwise(0.0)
        ).alias("_signed_vol"),
    )
    df = df.with_columns((pl.col("_delta_p") * pl.col("_signed_vol")).alias("_pv_cross"))
    df = df.with_columns(
        (
            pl.col("_pv_cross").rolling_mean(window_size=kyle_window, **_min_kw(2)).over("ticker")
            - (
                pl.col("_delta_p").rolling_mean(window_size=kyle_window, **_min_kw(2)).over("ticker")
                * pl.col("_signed_vol").rolling_mean(window_size=kyle_window, **_min_kw(2)).over("ticker")
            )
        ).alias("_cov_pv"),
        pl.col("_signed_vol").rolling_var(window_size=kyle_window, **_min_kw(2)).over("ticker").alias("_var_sv"),
    )
    df = df.with_columns(
        (pl.col("_cov_pv") / pl.col("_var_sv").clip(lower_bound=1e-10)).alias("ms_kyle_lambda"),
        ((pl.col("close") - pl.col("vwap")) / pl.col("close").clip(lower_bound=1e-10)).alias("ms_close_to_vwap"),
    )
    return df.drop(["_delta_p", "_delta_p_lag1", "_dp_cross", "_roll_cov", "_cum_vol", "_signed_vol", "_pv_cross", "_cov_pv", "_var_sv"])


def _compute_cross_sectional_polars(df: pl.DataFrame) -> pl.DataFrame:
    """Standalone cross-sectional features matching features/cross_sectional.py."""
    df = df.sort(["ticker", "date"]).with_columns(
        pl.col("log_return").mean().over("date").alias("_mkt_ret"),
        pl.len().over("date").cast(pl.Float64).alias("_n_assets"),
    )
    df = df.with_columns(
        (
            (pl.col("log_return") - pl.col("_mkt_ret"))
            / pl.col("log_return").std().over("date").clip(lower_bound=1e-10)
        ).alias("cs_zscore_ret_1d"),
        (pl.col("log_return") * pl.col("_mkt_ret")).alias("_rm_cross"),
    )
    df = df.with_columns(
        (
            pl.col("_rm_cross").rolling_mean(window_size=60, **_min_kw(10)).over("ticker")
            - (
                pl.col("log_return").rolling_mean(window_size=60, **_min_kw(10)).over("ticker")
                * pl.col("_mkt_ret").rolling_mean(window_size=60, **_min_kw(10)).over("ticker")
            )
        ).alias("_cov_rm"),
        pl.col("_mkt_ret").rolling_var(window_size=60, **_min_kw(10)).over("ticker").alias("_var_m"),
    )
    df = df.with_columns(
        (pl.col("_cov_rm") / pl.col("_var_m").clip(lower_bound=1e-10))
        .clip(lower_bound=-3.0, upper_bound=3.0)
        .alias("cs_beta_60")
    )
    df = df.with_columns(
        (pl.col("log_return") - pl.col("cs_beta_60") * pl.col("_mkt_ret")).alias("_idio_ret")
    )
    df = df.with_columns(
        (pl.col("_idio_ret").rolling_std(window_size=20, **_min_kw(5)).over("ticker") * (252**0.5)).alias(
            "cs_idio_vol_20"
        ),
        (pl.col("momentum_60") / pl.col("realized_vol_60").clip(lower_bound=1e-4)).alias("cs_risk_adj_mom_60"),
        (pl.col("momentum_20") / pl.col("realized_vol_20").clip(lower_bound=1e-4)).alias("cs_risk_adj_mom_20"),
    )
    rank_candidates = {
        "momentum_20": "cs_rank_mom_20",
        "momentum_60": "cs_rank_mom_60",
        "realized_vol_20": "cs_rank_vol_20",
        "rsi_14": "cs_rank_rsi_14",
        "volume_sma_ratio": "cs_rank_volume_ratio",
        "ms_amihud_illiquidity": "cs_rank_amihud",
    }
    df = df.with_columns(
        [
            (
                (pl.col(src).rank(method="average").over("date") - 1.0)
                / (pl.col("_n_assets") - 1.0).clip(lower_bound=1.0)
                - 0.5
            ).alias(dst)
            for src, dst in rank_candidates.items()
            if src in df.columns
        ]
    )
    return df.drop(["_mkt_ret", "_n_assets", "_rm_cross", "_cov_rm", "_var_m", "_idio_ret"])


def _join_macro_polars(prices: pl.DataFrame, macro_data: pl.DataFrame | None) -> pl.DataFrame:
    """Standalone macro feature join matching features/macro.py."""
    macro_cols = [
        "m_yield_curve_slope",
        "m_yield_curve_curvature",
        "m_vix_zscore",
        "m_real_rate",
        "m_ted_spread_proxy",
        "m_dollar_momentum",
    ]
    if macro_data is None or macro_data.height == 0:
        return prices.with_columns([pl.lit(None, dtype=pl.Float64).alias(c) for c in macro_cols])

    macro_wide = macro_data.pivot(on="series_id", index="date", values="value").sort("date")
    exprs: list[pl.Expr] = []
    if "DGS10" in macro_wide.columns and "DGS2" in macro_wide.columns:
        exprs.append((pl.col("DGS10") - pl.col("DGS2")).alias("m_yield_curve_slope"))
    if all(c in macro_wide.columns for c in ("DGS10", "DGS2", "DGS30")):
        exprs.append((2 * pl.col("DGS10") - pl.col("DGS2") - pl.col("DGS30")).alias("m_yield_curve_curvature"))
    if "VIXCLS" in macro_wide.columns:
        exprs.append(
            (
                (pl.col("VIXCLS") - pl.col("VIXCLS").rolling_mean(window_size=20, **_min_kw(1)))
                / pl.col("VIXCLS").rolling_std(window_size=20, **_min_kw(2)).clip(lower_bound=1e-10)
            ).alias("m_vix_zscore")
        )
    if "DGS10" in macro_wide.columns and "CPIAUCSL" in macro_wide.columns:
        exprs.append(
            (pl.col("DGS10") - (pl.col("CPIAUCSL") / pl.col("CPIAUCSL").shift(252) - 1.0) * 100.0).alias(
                "m_real_rate"
            )
        )
    if "DGS2" in macro_wide.columns and "DFF" in macro_wide.columns:
        exprs.append((pl.col("DGS2") - pl.col("DFF")).alias("m_ted_spread_proxy"))
    if "DTWEXBGS" in macro_wide.columns:
        exprs.append((pl.col("DTWEXBGS") / pl.col("DTWEXBGS").shift(20) - 1.0).alias("m_dollar_momentum"))
    if exprs:
        macro_wide = macro_wide.with_columns(exprs)

    avail_m = [c for c in macro_cols if c in macro_wide.columns]
    macro_sub = macro_wide.select(["date"] + avail_m).with_columns(pl.col("date").cast(pl.Date)).sort("date")
    unique_dates = prices.select("date").unique().sort("date").join_asof(macro_sub, on="date", strategy="backward")
    out = prices.join(unique_dates, on="date", how="left")
    for c in macro_cols:
        if c not in out.columns:
            out = out.with_columns(pl.lit(None, dtype=pl.Float64).alias(c))
    return out


def _coerce_raw_data(ticker: str, raw_data_dict: dict[str, Any] | pl.DataFrame) -> pl.DataFrame:
    if isinstance(raw_data_dict, pl.DataFrame):
        df = raw_data_dict.clone()
    elif "ohlcv" in raw_data_dict and isinstance(raw_data_dict["ohlcv"], pl.DataFrame):
        df = raw_data_dict["ohlcv"].clone()
    else:
        df = pl.DataFrame(raw_data_dict)

    if "ticker" not in df.columns:
        df = df.with_columns(pl.lit(ticker).alias("ticker"))

    return df.with_columns(
        pl.col("date").cast(pl.Date),
        pl.col("open").cast(pl.Float64),
        pl.col("high").cast(pl.Float64),
        pl.col("low").cast(pl.Float64),
        pl.col("close").cast(pl.Float64),
        pl.col("volume").cast(pl.Float64),
    )


def generate_inference_features(
    ticker: str,
    target_date: str | date | datetime,
    raw_data_dict: dict[str, Any] | pl.DataFrame,
    feature_list_path: str | Path | None = None,
    config: dict[str, Any] | None = None,
    include_microstructure: bool = False,
    macro_data: pl.DataFrame | None = None,
) -> np.ndarray:
    """Compute aligned ONNX inference feature vector for a single ticker & date."""
    cfg = config or DEFAULT_TECHNICAL_CONFIG
    df = _coerce_raw_data(ticker, raw_data_dict)

    if isinstance(target_date, datetime):
        cutoff = target_date.date()
    elif isinstance(target_date, str):
        cutoff = date.fromisoformat(target_date[:10])
    else:
        cutoff = target_date

    df = df.filter((pl.col("ticker") == ticker) & (pl.col("date") <= cutoff)).sort("date")
    if df.height == 0:
        raise ValueError(f"No OHLCV rows found for ticker={ticker!r} up to {cutoff.isoformat()}")

    featured = _compute_technical_polars(df, cfg)
    if include_microstructure:
        featured = _compute_microstructure_polars(featured, DEFAULT_MICROSTRUCTURE_CONFIG)
    if macro_data is not None:
        featured = _join_macro_polars(featured, macro_data)

    if feature_list_path is not None and Path(feature_list_path).exists():
        with open(feature_list_path, "r", encoding="utf-8") as f:
            feature_names: list[str] = json.load(f)
    else:
        feature_names = [c for c in featured.columns if c not in OHLCV_BASE_COLS]

    missing = [c for c in feature_names if c not in featured.columns]
    if missing:
        featured = featured.with_columns([pl.lit(0.0, dtype=pl.Float64).alias(c) for c in missing])

    latest = featured.sort("date").tail(1)
    arr = latest.select(feature_names).fill_null(0.0).fill_nan(0.0).to_numpy()
    return arr.astype(np.float32)


def generate_universe_inference_features(
    ohlcv_df: pl.DataFrame,
    macro_df: pl.DataFrame | None = None,
    feature_list_path: str | Path | None = None,
    config: dict[str, Any] | None = None,
    min_history: int = 30,
) -> tuple[pl.DataFrame, np.ndarray]:
    """Compute aligned inference features across the full universe at once.

    Preserves exact cross-sectional ranking, microstructure, and macro parity
    with Colab training.

    Returns
    -------
    tuple[pl.DataFrame, np.ndarray]
        (latest_rows_meta_df with [date, ticker], float32 matrix of shape (n_tickers, n_features))
    """
    cfg = config or DEFAULT_TECHNICAL_CONFIG
    df = _coerce_raw_data("UNKNOWN", ohlcv_df)

    # Filter tickers with enough history
    counts = df.group_by("ticker").len().filter(pl.col("len") >= min_history)
    df = df.join(counts.select("ticker"), on="ticker", how="inner")
    if df.height == 0:
        return pl.DataFrame(schema={"date": pl.Date, "ticker": pl.Utf8}), np.empty((0, 0), dtype=np.float32)

    featured = _compute_technical_polars(df, cfg)
    featured = _compute_microstructure_polars(featured, DEFAULT_MICROSTRUCTURE_CONFIG)
    featured = _compute_cross_sectional_polars(featured)
    if macro_df is not None and macro_df.height > 0:
        featured = _join_macro_polars(featured, macro_df)

    if feature_list_path is not None and Path(feature_list_path).exists():
        with open(feature_list_path, "r", encoding="utf-8") as f:
            feature_names: list[str] = json.load(f)
    else:
        feature_names = [c for c in featured.columns if c not in OHLCV_BASE_COLS]

    missing = [c for c in feature_names if c not in featured.columns]
    if missing:
        featured = featured.with_columns([pl.lit(0.0, dtype=pl.Float64).alias(c) for c in missing])

    # Latest observation per ticker
    latest = featured.sort(["ticker", "date"]).group_by("ticker", maintain_order=True).tail(1).sort("ticker")
    meta = latest.select(["date", "ticker"])
    arr = latest.select(feature_names).fill_null(0.0).fill_nan(0.0).to_numpy().astype(np.float32)
    return meta, arr
