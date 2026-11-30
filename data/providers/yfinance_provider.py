"""Yahoo Finance data provider — returns Polars DataFrames.

Batch-downloads OHLCV via yfinance with auto-adjust and multi-threading.
No state, no caching, no pandas dependency in module code.
"""

from __future__ import annotations

import logging
from datetime import date
from typing import Any, Optional

import polars as pl
import yfinance as yf

logger = logging.getLogger(__name__)

# Canonical output schema
OHLCV_SCHEMA = {
    "date": pl.Date,
    "ticker": pl.Utf8,
    "open": pl.Float64,
    "high": pl.Float64,
    "low": pl.Float64,
    "close": pl.Float64,
    "volume": pl.Float64,
}


def _empty_frame() -> pl.DataFrame:
    """Return an empty DataFrame with the canonical OHLCV schema."""
    return pl.DataFrame(schema=OHLCV_SCHEMA)


def _is_multi_index(columns: Any) -> bool:
    """Duck-typed check for multi-level columns without importing pandas."""
    return getattr(columns, "nlevels", 1) > 1


def _to_polars_single(raw: Any, ticker: str) -> pl.DataFrame:
    """Convert a single-ticker yfinance result to Polars."""
    if raw.empty:
        return _empty_frame()

    pdf = raw.reset_index()
    if _is_multi_index(pdf.columns):
        pdf.columns = ["_".join(str(c) for c in col).strip("_") for col in pdf.columns]

    pdf.columns = [str(c).lower().replace(" ", "_") for c in pdf.columns]

    rename_map: dict[str, str] = {}
    for col in pdf.columns:
        if "date" in col or "datetime" in col or col == "index":
            rename_map[col] = "date"
        elif col in ("adj_close", "adj close"):
            rename_map[col] = "adj_close"

    pdf = pdf.rename(columns=rename_map)
    pdf["ticker"] = ticker

    keep = [c for c in ["date", "ticker", "open", "high", "low", "close", "volume"] if c in pdf.columns]
    df = pl.from_pandas(pdf[keep])
    return df.with_columns(
        pl.col("date").cast(pl.Date),
        pl.col("open").cast(pl.Float64),
        pl.col("high").cast(pl.Float64),
        pl.col("low").cast(pl.Float64),
        pl.col("close").cast(pl.Float64),
        pl.col("volume").cast(pl.Float64),
    )


def _to_polars_multi(raw: Any, tickers: list[str]) -> pl.DataFrame:
    """Convert a multi-ticker yfinance result (MultiIndex columns) to Polars."""
    if raw.empty:
        return _empty_frame()

    frames: list[pl.DataFrame] = []

    for ticker in tickers:
        try:
            if _is_multi_index(raw.columns):
                try:
                    subset = raw.xs(ticker, level=1, axis=1)
                except KeyError:
                    try:
                        subset = raw.xs(ticker, level=0, axis=1)
                    except KeyError:
                        logger.warning("Ticker %s not found in MultiIndex columns", ticker)
                        continue
            else:
                subset = raw

            sub_pdf = subset.reset_index()
            sub_pdf.columns = [str(c).lower().replace(" ", "_") for c in sub_pdf.columns]

            for col in list(sub_pdf.columns):
                if "date" in col or col == "index":
                    sub_pdf = sub_pdf.rename(columns={col: "date"})
                    break

            sub_pdf["ticker"] = ticker
            keep = [c for c in ["date", "ticker", "open", "high", "low", "close", "volume"] if c in sub_pdf.columns]
            df = pl.from_pandas(sub_pdf[keep])
            df = df.with_columns(
                pl.col("date").cast(pl.Date),
                pl.col("open").cast(pl.Float64),
                pl.col("high").cast(pl.Float64),
                pl.col("low").cast(pl.Float64),
                pl.col("close").cast(pl.Float64),
                pl.col("volume").cast(pl.Float64),
            )
            frames.append(df)

        except Exception as exc:
            logger.warning("Skipping %s: %s", ticker, exc)
            continue

    if not frames:
        return _empty_frame()

    return pl.concat(frames, how="diagonal_relaxed")


def fetch_yfinance_data(
    tickers: list[str],
    start: str = "2010-01-01",
    end: Optional[str] = None,
    interval: str = "1d",
    batch_size: int = 50,
) -> pl.DataFrame:
    """Batch-download OHLCV data via yfinance, return a Polars DataFrame.

    Parameters
    ----------
    tickers : list[str]
        List of ticker symbols (e.g. ["AAPL", "MSFT"]).
    start : str
        Start date in ISO format.
    end : str | None
        End date in ISO format; defaults to today.
    interval : str
        Bar interval (default "1d").
    batch_size : int
        Number of tickers per yfinance batch call.

    Returns
    -------
    pl.DataFrame
        Columns: date, ticker, open, high, low, close, volume.
        Sorted by (ticker, date).
    """
    if end is None:
        end = date.today().isoformat()

    all_frames: list[pl.DataFrame] = []

    for i in range(0, len(tickers), batch_size):
        batch = tickers[i : i + batch_size]
        batch_num = i // batch_size + 1
        logger.info("Fetching batch %d: %d tickers", batch_num, len(batch))

        try:
            raw = yf.download(
                tickers=batch,
                start=start,
                end=end,
                interval=interval,
                auto_adjust=True,
                threads=True,
                progress=False,
            )

            if raw.empty:
                logger.warning("Empty data for batch %d", batch_num)
                continue

            if len(batch) == 1:
                df = _to_polars_single(raw, batch[0])
            else:
                df = _to_polars_multi(raw, batch)

            if df.height > 0:
                all_frames.append(df)

        except Exception as exc:
            logger.error("Failed to fetch batch %d: %s", batch_num, exc)
            continue

    if not all_frames:
        return _empty_frame()

    result = pl.concat(all_frames, how="diagonal_relaxed")
    return result.sort(["ticker", "date"])
