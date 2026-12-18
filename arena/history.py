"""Long-history stock data with point-in-time S&P 500 membership (building blocks for fetch_history.py).

Why this exists: today's S&P 500 list is a list of past WINNERS. If a model may pick any of today's members in
2005, it "knows" which companies will make it. Marking which stocks were really in the index on each date lets
the model be restricted to what was investable then. Delisted stocks that Yahoo no longer serves are still
missing, so survivorship bias is REDUCED, not removed. The fetch report says how many were missing.
"""

from __future__ import annotations

import io
import time
from collections.abc import Callable
from datetime import date
from typing import Any

import numpy as np
import polars as pl

OHLCV = ("date", "ticker", "open", "high", "low", "close", "volume")
Downloader = Callable[[list[str], str, str | None], pl.DataFrame]


def to_yahoo_symbol(symbol: str) -> str:
    """S&P lists use BRK.B / BF.B; Yahoo uses BRK-B / BF-B."""
    return symbol.strip().upper().replace(".", "-")


def load_membership_intervals(csv_text: str) -> pl.DataFrame:
    """Parse `ticker,start_date,end_date` (blank end = still a member) into Yahoo symbols and dates."""
    df = pl.read_csv(
        io.StringIO(csv_text), schema_overrides={"ticker": pl.Utf8, "start_date": pl.Utf8, "end_date": pl.Utf8}
    )
    return df.select(
        pl.col("ticker").str.strip_chars().str.to_uppercase().str.replace_all(".", "-", literal=True),
        pl.col("start_date").str.strptime(pl.Date, "%Y-%m-%d"),
        pl.col("end_date").str.strptime(pl.Date, "%Y-%m-%d", strict=False),
    )


def tickers_needed(intervals: pl.DataFrame, start: date) -> list[str]:
    """Every ticker that was in the index at some time on or after `start`."""
    keep = intervals.filter(pl.col("end_date").is_null() | (pl.col("end_date") >= start))
    return sorted(keep["ticker"].unique().to_list())


def add_membership_flag(prices: pl.DataFrame, intervals: pl.DataFrame) -> pl.DataFrame:
    """Add `in_sp500`: True when the stock was an index member on that date (end date counts as a member)."""
    keyed = prices.with_row_index("_row")
    joined = keyed.select("_row", "date", "ticker").join(intervals, on="ticker", how="left")
    inside = (
        (pl.col("start_date").is_not_null())
        & (pl.col("date") >= pl.col("start_date"))
        & (pl.col("end_date").is_null() | (pl.col("date") <= pl.col("end_date")))
    )
    flag = joined.group_by("_row").agg(inside.any().alias("in_sp500"))
    return keyed.join(flag, on="_row", how="left").with_columns(pl.col("in_sp500").fill_null(False)).drop("_row")


def _clean(df: pl.DataFrame) -> pl.DataFrame:
    """Drop empty rows (no usable close) and duplicates; sort by ticker and date."""
    if df.height == 0:
        return df
    return (
        df.filter(pl.col("close").is_not_null() & pl.col("close").is_finite() & (pl.col("close") > 0))
        .unique(subset=["ticker", "date"], keep="last")
        .sort(["ticker", "date"])
    )


def fetch_history(
    tickers: list[str],
    start: str,
    end: str | None,
    download: Downloader,
    min_rows: int = 20,
    retry_single: int = 1,
    sleep: float = 1.0,
    log: Callable[[str], None] = print,
) -> tuple[pl.DataFrame, list[str]]:
    """Download in batches, then retry each ticker that came back empty on its own. Returns (prices, failed)."""
    df = _clean(download(tickers, start, end))
    counts = df.group_by("ticker").len() if df.height else pl.DataFrame({"ticker": [], "len": []})
    have = set(counts.filter(pl.col("len") >= min_rows)["ticker"].to_list()) if df.height else set()
    missing = [t for t in tickers if t not in have]
    log(f"batch download: {len(have)} of {len(tickers)} tickers have data; retrying {len(missing)} one by one")

    frames = [df.filter(pl.col("ticker").is_in(sorted(have)))] if df.height else []
    failed: list[str] = []
    for t in missing:
        got = pl.DataFrame()
        for attempt in range(retry_single):
            if sleep:
                time.sleep(sleep * (attempt + 1))
            try:
                got = _clean(download([t], start, end))
            except Exception as exc:  # network hiccup: count as a failed attempt
                log(f"  {t}: attempt {attempt + 1} failed ({exc})")
                continue
            if got.height >= min_rows:
                break
        if got.height >= min_rows:
            frames.append(got)
        else:
            failed.append(t)
    out = pl.concat(frames, how="diagonal_relaxed") if frames else pl.DataFrame(schema={c: pl.Utf8 for c in OHLCV})
    return (out.sort(["ticker", "date"]) if out.height else out), sorted(failed)


def quality_report(prices: pl.DataFrame, requested: list[str], failed: list[str], jump: float = 1.0) -> dict[str, Any]:
    """Plain facts about the download, including suspicious one-day moves (likely bad data or split errors)."""
    if prices.height == 0:
        return {"requested": len(requested), "fetched": 0, "failed": len(failed), "failed_tickers": failed}
    w = prices.sort(["ticker", "date"]).with_columns(
        (pl.col("close") / pl.col("close").shift(1).over("ticker") - 1).alias("_r")
    )
    jumps = w.filter(pl.col("_r").abs() > jump).select("ticker", "date", "_r")
    per = prices.group_by("ticker").agg(
        pl.len().alias("rows"), pl.col("date").min().alias("first"), pl.col("date").max().alias("last")
    )
    return {
        "requested": len(requested),
        "fetched": per.height,
        "failed": len(failed),
        "failed_tickers": failed,
        "rows": prices.height,
        "first_date": str(prices["date"].min()),
        "last_date": str(prices["date"].max()),
        "median_history_days": int(np.median(per["rows"].to_numpy())),
        "tickers_with_a_daily_move_over_100pct": sorted(set(jumps["ticker"].to_list())),
        "n_moves_over_100pct": jumps.height,
    }
