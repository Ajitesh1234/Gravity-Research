"""NSE Bhavcopy data provider — downloads daily equity bhavcopy CSVs.

Downloads from archives.nseindia.com, extracts ZIP, parses CSV, returns Polars.
Handles 404s (holidays), weekends, and connection errors gracefully.
"""

from __future__ import annotations

import io
import logging
import zipfile
from datetime import date, datetime, timedelta
from typing import Optional

import polars as pl
import requests

logger = logging.getLogger(__name__)

_BASE_URL = "https://archives.nseindia.com/content/historical/EQUITIES"
_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.5",
    "Referer": "https://www.nseindia.com/",
}
_TIMEOUT = 30
_MAX_RETRIES = 3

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
    return pl.DataFrame(schema=OHLCV_SCHEMA)


def _build_url(d: date) -> str:
    """Build bhavcopy URL for a given date.

    URL pattern: .../EQUITIES/{YYYY}/{MON}/cm{DDMONYYYY}bhav.csv.zip
    Example: .../EQUITIES/2024/JAN/cm01JAN2024bhav.csv.zip
    """
    year = d.strftime("%Y")
    month = d.strftime("%b").upper()
    day_str = d.strftime("%d%b%Y").upper()
    return f"{_BASE_URL}/{year}/{month}/cm{day_str}bhav.csv.zip"


def _fetch_single_day(d: date, session: requests.Session) -> Optional[pl.DataFrame]:
    """Download and parse bhavcopy for a single trading day."""
    # Skip weekends
    if d.weekday() >= 5:
        return None

    url = _build_url(d)

    for attempt in range(1, _MAX_RETRIES + 1):
        try:
            resp = session.get(url, headers=_HEADERS, timeout=_TIMEOUT)

            if resp.status_code == 404:
                logger.debug("Holiday or no data for %s (404)", d.isoformat())
                return None

            resp.raise_for_status()

            # Extract CSV from ZIP
            with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
                csv_names = [n for n in zf.namelist() if n.endswith(".csv")]
                if not csv_names:
                    logger.warning("No CSV found in ZIP for %s", d.isoformat())
                    return None

                csv_bytes = zf.read(csv_names[0])

            # Parse CSV with Polars
            df = pl.read_csv(io.BytesIO(csv_bytes))

            # Standardize column names
            col_map = {}
            for col in df.columns:
                col_lower = col.strip().lower()
                if col_lower == "symbol":
                    col_map[col] = "ticker"
                elif col_lower == "open":
                    col_map[col] = "open"
                elif col_lower == "high":
                    col_map[col] = "high"
                elif col_lower == "low":
                    col_map[col] = "low"
                elif col_lower in ("close", "last"):
                    if "close" not in col_map.values():
                        col_map[col] = "close"
                elif col_lower in ("tottrdqty", "total_trade_quantity"):
                    col_map[col] = "volume"

            df = df.rename(col_map)

            # Filter to EQ series only (skip BE, BL, etc.)
            series_col = None
            for col in df.columns:
                if col.strip().lower() == "series":
                    series_col = col
                    break

            if series_col:
                df = df.filter(pl.col(series_col).str.strip_chars() == "EQ")

            # Add date and select canonical columns
            df = df.with_columns(pl.lit(d).alias("date"))

            available = [c for c in ["date", "ticker", "open", "high", "low", "close", "volume"] if c in df.columns]
            df = df.select(available)

            # Cast types
            for col in ["open", "high", "low", "close", "volume"]:
                if col in df.columns:
                    df = df.with_columns(pl.col(col).cast(pl.Float64))

            df = df.with_columns(pl.col("date").cast(pl.Date))

            logger.info("Fetched %d rows for %s", df.height, d.isoformat())
            return df

        except requests.exceptions.HTTPError as exc:
            if exc.response is not None and exc.response.status_code == 404:
                return None
            logger.warning("HTTP error for %s (attempt %d/%d): %s", d.isoformat(), attempt, _MAX_RETRIES, exc)
        except requests.exceptions.ConnectionError as exc:
            logger.warning("Connection error for %s (attempt %d/%d): %s", d.isoformat(), attempt, _MAX_RETRIES, exc)
        except Exception as exc:
            logger.error("Unexpected error for %s (attempt %d/%d): %s", d.isoformat(), attempt, _MAX_RETRIES, exc)

    logger.error("Failed to fetch bhavcopy for %s after %d retries", d.isoformat(), _MAX_RETRIES)
    return None


def fetch_nse_bhavcopy(
    start: str = "2020-01-01",
    end: Optional[str] = None,
    tickers: Optional[list[str]] = None,
) -> pl.DataFrame:
    """Download NSE Bhavcopy data for a date range.

    Parameters
    ----------
    start : str
        Start date in ISO format.
    end : str | None
        End date in ISO format; defaults to today.
    tickers : list[str] | None
        Optional filter list of NSE symbols (e.g. ["RELIANCE", "TCS"]).
        If None, returns all EQ-series stocks.

    Returns
    -------
    pl.DataFrame
        Columns: date, ticker, open, high, low, close, volume.
        Sorted by (ticker, date).
    """
    start_date = datetime.strptime(start, "%Y-%m-%d").date()
    end_date = datetime.strptime(end, "%Y-%m-%d").date() if end else date.today()

    all_frames: list[pl.DataFrame] = []
    session = requests.Session()

    current = start_date
    while current <= end_date:
        df = _fetch_single_day(current, session)
        if df is not None and df.height > 0:
            all_frames.append(df)
        current += timedelta(days=1)

    session.close()

    if not all_frames:
        return _empty_frame()

    result = pl.concat(all_frames, how="diagonal_relaxed")

    # Optional ticker filter
    if tickers:
        # Strip .NS suffix for matching
        clean_tickers = [t.replace(".NS", "") for t in tickers]
        result = result.filter(pl.col("ticker").is_in(clean_tickers))

    return result.sort(["ticker", "date"])
