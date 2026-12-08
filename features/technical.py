"""Technical features — pure Polars expressions + Fixed-Width Fractional Differentiation.

No pandas, no TA-Lib. All rolling/ewm computations via pl.Expr within .over("ticker").
"""

from __future__ import annotations

import numpy as np
import polars as pl

from ._compat import min_kw


def fracdiff_weights(d: float = 0.4, thres: float = 1e-4, max_width: int = 100) -> np.ndarray:
    """Compute Fixed-Width Window Fractional Differentiation (FFD) weights.

    Based on López de Prado (2018), Ch. 5: preserves long-term memory while
    achieving stationarity without requiring an external ``fracdiff`` package.
    """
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
    """Apply FFD convolution to log(close) for a single ticker series."""
    n = len(values)
    width = len(weights)
    out = np.full(n, np.nan, dtype=np.float64)
    if n < width:
        return out
    safe_vals = np.where(values > 0, np.log(values), np.nan)
    # Vectorized sliding dot product where window has no NaNs
    windows = np.lib.stride_tricks.sliding_window_view(safe_vals, window_shape=width)
    dots = windows @ weights
    out[width - 1 :] = dots
    return out


def compute_technical_features(
    df: pl.DataFrame,
    config: dict,
) -> pl.DataFrame:
    """Compute stationary technical features for OHLCV data.

    Parameters
    ----------
    df : pl.DataFrame
        Must have columns: date, ticker, open, high, low, close, volume.
    config : dict
        Feature config (from features.yaml ``technical`` section).

    Returns
    -------
    pl.DataFrame
        Original data with stationary technical feature columns appended.
    """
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

    # Precompute previous close once to avoid nested .over("ticker") expressions
    df = df.with_columns(
        pl.col("close").shift(1).over("ticker").alias("_prev_close")
    )

    # ── 1. Log Returns ──────────────────────────────────────────────────────
    df = df.with_columns(
        (pl.col("close") / pl.col("_prev_close")).log().alias("log_return")
    )

    # ── 2. Realized Volatility (annualized) for each window ─────────────────
    for w in windows:
        df = df.with_columns(
            (
                pl.col("log_return")
                .rolling_std(window_size=w, **min_kw(max(2, w // 2)))
                .over("ticker")
                * (252**0.5)
            ).alias(f"realized_vol_{w}")
        )

    # ── 3. RSI (Wilder's) ──────────────────────────────────────────────────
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

    # ── 4. MACD (normalized by close for cross-asset stationarity) ─────────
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

    # ── 5. Bollinger Bands ─────────────────────────────────────────────────
    df = df.with_columns(
        pl.col("close").rolling_mean(window_size=bb_period, **min_kw(1)).over("ticker").alias("bb_middle"),
        pl.col("close").rolling_std(window_size=bb_period, **min_kw(2)).over("ticker").alias("_bb_std"),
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

    # ── 6. ATR (normalized by close) ───────────────────────────────────────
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

    # ── 7. OBV & Stationary OBV Z-Score ────────────────────────────────────
    df = df.with_columns(
        pl.when(pl.col("close") > pl.col("_prev_close"))
        .then(pl.col("volume"))
        .when(pl.col("close") < pl.col("_prev_close"))
        .then(-pl.col("volume"))
        .otherwise(0.0)
        .alias("_obv_delta")
    )
    df = df.with_columns(
        pl.col("_obv_delta").cum_sum().over("ticker").alias("obv")
    )
    df = df.with_columns(
        (
            (pl.col("obv") - pl.col("obv").rolling_mean(window_size=20, **min_kw(1)).over("ticker"))
            / pl.col("obv").rolling_std(window_size=20, **min_kw(2)).over("ticker").clip(lower_bound=1.0)
        ).alias("obv_zscore_20")
    )
    df = df.drop(["_obv_delta"])

    # ── 8. VWAP & Stationary Close-to-VWAP ─────────────────────────────────
    df = df.with_columns(
        (
            ((pl.col("high") + pl.col("low") + pl.col("close")) / 3.0 * pl.col("volume")).cum_sum().over("ticker")
            / pl.col("volume").cum_sum().over("ticker").clip(lower_bound=1.0)
        ).alias("vwap")
    )
    df = df.with_columns(
        ((pl.col("close") - pl.col("vwap")) / pl.col("close").clip(lower_bound=1e-10)).alias("close_to_vwap")
    )

    # ── 9. Z-Score ─────────────────────────────────────────────────────────
    df = df.with_columns(
        (
            (
                pl.col("close")
                - pl.col("close").rolling_mean(window_size=zscore_window, **min_kw(1)).over("ticker")
            )
            / pl.col("close")
            .rolling_std(window_size=zscore_window, **min_kw(2))
            .over("ticker")
            .clip(lower_bound=1e-10)
        ).alias(f"zscore_{zscore_window}")
    )

    # ── 10. Price Momentum ─────────────────────────────────────────────────
    for w in windows:
        df = df.with_columns(
            (pl.col("close") / pl.col("close").shift(w).over("ticker") - 1.0).alias(f"momentum_{w}")
        )

    # ── 11. Volume SMA Ratio ───────────────────────────────────────────────
    df = df.with_columns(
        (
            pl.col("volume")
            / pl.col("volume")
            .rolling_mean(window_size=vol_sma_window, **min_kw(1))
            .over("ticker")
            .clip(lower_bound=1.0)
        ).alias("volume_sma_ratio")
    )

    # ── 12. Range & Position Features ──────────────────────────────────────
    df = df.with_columns(
        ((pl.col("high") - pl.col("low")) / pl.col("close").clip(lower_bound=1e-10)).alias("high_low_range"),
        ((pl.col("close") - pl.col("high")) / pl.col("high").clip(lower_bound=1e-10)).alias("close_to_high"),
        ((pl.col("close") - pl.col("low")) / pl.col("low").clip(lower_bound=1e-10)).alias("close_to_low"),
    )

    # ── 13. Gap ────────────────────────────────────────────────────────────
    df = df.with_columns(
        (pl.col("open") / pl.col("_prev_close") - 1.0).alias("gap")
    )

    # ── 14. True Fixed-Width Fractional Differentiation on log(close) ──────
    weights = fracdiff_weights(d=fracdiff_d, thres=fracdiff_thres)
    df = df.with_columns(
        pl.col("close")
        .map_batches(lambda s: pl.Series(_fracdiff_log_series(s.to_numpy(), weights)), return_dtype=pl.Float64)
        .over("ticker")
        .alias("fracdiff_close")
    )

    return df.drop(["_prev_close"])
