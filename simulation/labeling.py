"""Path-dependent Triple Barrier labeling, excess-return targets, and sample uniqueness.

Based on López de Prado (2018), Ch. 3–4.
"""

from __future__ import annotations

import numpy as np
import polars as pl


def _scan_ticker_barriers(
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    daily_vols: np.ndarray,
    pt_mult: float,
    sl_mult: float,
    max_hold: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Scan daily high/low paths for first-touch Triple Barrier hits.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        (raw_label {1, 0, -1}, barrier_ret, touch_offset, uniqueness_weight)
    """
    n = len(closes)
    raw_label = np.full(n, np.nan, dtype=np.float64)
    barrier_ret = np.full(n, np.nan, dtype=np.float64)
    touch_offset = np.zeros(n, dtype=np.int32)
    concurrency = np.zeros(n, dtype=np.float64)

    horizon_scale = np.sqrt(float(max_hold))

    for t in range(n - max_hold):
        entry = closes[t]
        vol = daily_vols[t]
        if not np.isfinite(entry) or entry <= 0 or not np.isfinite(vol) or vol <= 0:
            continue

        sigma_h = vol * horizon_scale
        pt_price = entry * (1.0 + pt_mult * sigma_h)
        sl_price = entry * (1.0 - sl_mult * sigma_h)

        hit_type = 0  # 1 = PT, -1 = SL, 0 = vertical
        hit_offset = max_hold
        exit_price = closes[t + max_hold]

        for k in range(1, max_hold + 1):
            idx = t + k
            h_k = highs[idx]
            l_k = lows[idx]
            hit_pt = np.isfinite(h_k) and h_k >= pt_price
            hit_sl = np.isfinite(l_k) and l_k <= sl_price

            if hit_pt and hit_sl:
                # Conservative tie-break: check close direction on touch day
                if closes[idx] >= entry:
                    hit_type = 1
                    exit_price = pt_price
                else:
                    hit_type = -1
                    exit_price = sl_price
                hit_offset = k
                break
            if hit_pt:
                hit_type = 1
                exit_price = pt_price
                hit_offset = k
                break
            if hit_sl:
                hit_type = -1
                exit_price = sl_price
                hit_offset = k
                break

        raw_label[t] = float(hit_type)
        barrier_ret[t] = (exit_price / entry) - 1.0
        touch_offset[t] = hit_offset
        concurrency[t : t + hit_offset + 1] += 1.0

    # Sample uniqueness: average 1 / concurrency across [t, t + touch_offset]
    uniqueness = np.ones(n, dtype=np.float64)
    valid_mask = touch_offset > 0
    for t in np.flatnonzero(valid_mask):
        span = concurrency[t : t + touch_offset[t] + 1]
        nonzero = span[span > 0]
        if len(nonzero) > 0:
            uniqueness[t] = float(np.mean(1.0 / nonzero))

    mean_u = np.nanmean(uniqueness[valid_mask]) if np.any(valid_mask) else 1.0
    if mean_u > 0:
        uniqueness[valid_mask] /= mean_u

    return raw_label, barrier_ret, touch_offset, uniqueness


def compute_triple_barrier_labels(
    df: pl.DataFrame,
    pt_mult: float = 1.5,
    sl_mult: float = 1.0,
    max_holding_days: int = 20,
    vol_col: str = "realized_vol_20",
    excess_return: bool = True,
) -> pl.DataFrame:
    """Compute path-dependent Triple Barrier labels and uniqueness sample weights.

    Parameters
    ----------
    df : pl.DataFrame
        OHLCV + volatility features sorted by (ticker, date).
    pt_mult : float
        Profit-taking barrier multiplier on horizon volatility.
    sl_mult : float
        Stop-loss barrier multiplier on horizon volatility.
    max_holding_days : int
        Vertical barrier horizon in trading days.
    vol_col : str
        Annualized realized volatility column name.
    excess_return : bool
        If True, label vertical/ambiguous outcomes relative to cross-sectional
        median barrier return per date (reduces market-beta bias).

    Returns
    -------
    pl.DataFrame
        Input DataFrame with ``tb_raw_label``, ``barrier_return``,
        ``excess_barrier_return``, ``touch_days``, ``sample_weight``, and ``label`` (0/1).
    """
    df = df.sort(["ticker", "date"])

    if vol_col not in df.columns:
        df = df.with_columns(
            (pl.col("close") / pl.col("close").shift(1).over("ticker")).log().alias("_tmp_ret")
        ).with_columns(
            (pl.col("_tmp_ret").rolling_std(window_size=20).over("ticker") * (252**0.5)).alias(vol_col)
        ).drop(["_tmp_ret"])

    chunks: list[pl.DataFrame] = []
    for _, sub in df.group_by("ticker", maintain_order=True):
        sub = sub.sort("date")
        highs = sub["high"].to_numpy().astype(np.float64)
        lows = sub["low"].to_numpy().astype(np.float64)
        closes = sub["close"].to_numpy().astype(np.float64)
        daily_vols = sub[vol_col].to_numpy().astype(np.float64) / (252.0**0.5)

        raw_lbl, bar_ret, offsets, uniq = _scan_ticker_barriers(
            highs=highs,
            lows=lows,
            closes=closes,
            daily_vols=daily_vols,
            pt_mult=pt_mult,
            sl_mult=sl_mult,
            max_hold=max_holding_days,
        )

        # Weight by both uniqueness and absolute return magnitude (downweights noise)
        abs_ret = np.where(np.isfinite(bar_ret), np.abs(bar_ret), 0.0)
        mean_abs = np.mean(abs_ret[abs_ret > 0]) if np.any(abs_ret > 0) else 1.0
        sample_w = uniq * np.clip(abs_ret / max(mean_abs, 1e-6), 0.25, 3.0)

        chunks.append(
            sub.with_columns(
                pl.Series("tb_raw_label", raw_lbl),
                pl.Series("barrier_return", bar_ret),
                pl.Series("touch_days", offsets),
                pl.Series("sample_weight", sample_w),
            )
        )

    out = pl.concat(chunks, how="vertical").sort(["date", "ticker"])

    if excess_return:
        out = out.with_columns(
            (pl.col("barrier_return") - pl.col("barrier_return").median().over("date")).alias(
                "excess_barrier_return"
            )
        )
        out = out.with_columns(
            pl.when(pl.col("tb_raw_label").is_null() | pl.col("tb_raw_label").is_nan())
            .then(None)
            .when(pl.col("tb_raw_label") == 1.0)
            .then(1)
            .when(pl.col("tb_raw_label") == -1.0)
            .then(0)
            .otherwise(pl.when(pl.col("excess_barrier_return") > 0.0).then(1).otherwise(0))
            .cast(pl.Int64)
            .alias("label")
        )
    else:
        out = out.with_columns(pl.col("barrier_return").alias("excess_barrier_return")).with_columns(
            pl.when(pl.col("tb_raw_label").is_null() | pl.col("tb_raw_label").is_nan())
            .then(None)
            .when(pl.col("tb_raw_label") == 1.0)
            .then(1)
            .when(pl.col("tb_raw_label") == -1.0)
            .then(0)
            .otherwise(pl.when(pl.col("barrier_return") > 0.0).then(1).otherwise(0))
            .cast(pl.Int64)
            .alias("label")
        )

    return out


def compute_meta_labels(
    df: pl.DataFrame,
    side_col: str = "primary_side",
) -> pl.DataFrame:
    """Create meta-labels (1 if primary side * barrier_return > 0 else 0)."""
    if side_col not in df.columns or "barrier_return" not in df.columns:
        raise ValueError(f"DataFrame must contain '{side_col}' and 'barrier_return'")

    return df.with_columns(
        pl.when(pl.col("barrier_return").is_null() | pl.col("barrier_return").is_nan())
        .then(None)
        .when((pl.col(side_col) * pl.col("barrier_return")) > 0.0)
        .then(1)
        .otherwise(0)
        .cast(pl.Int64)
        .alias("meta_label")
    )
