"""FRED data provider — fetches macro time series via pandas-datareader.

Converts to Polars long-format DataFrame.
Requires FRED_API_KEY (free, email-only registration).
"""

from __future__ import annotations

import logging
import os
from datetime import date
from typing import Optional

import polars as pl

logger = logging.getLogger(__name__)

MACRO_SCHEMA = {
    "date": pl.Date,
    "series_id": pl.Utf8,
    "value": pl.Float64,
}


def _empty_frame() -> pl.DataFrame:
    return pl.DataFrame(schema=MACRO_SCHEMA)


def fetch_fred_series(
    series_ids: list[str],
    start: str = "2010-01-01",
    end: Optional[str] = None,
    api_key: Optional[str] = None,
) -> pl.DataFrame:
    """Fetch FRED time series and return a long-format Polars DataFrame.

    Parameters
    ----------
    series_ids : list[str]
        FRED series IDs (e.g. ["DGS10", "VIXCLS"]).
    start : str
        Start date ISO format.
    end : str | None
        End date ISO format; defaults to today.
    api_key : str | None
        FRED API key. Falls back to FRED_API_KEY env var.

    Returns
    -------
    pl.DataFrame
        Columns: date, series_id, value.
    """
    key = api_key or os.environ.get("FRED_API_KEY", "")
    if not key:
        logger.error("FRED_API_KEY not set. Get a free key at https://fred.stlouisfed.org/docs/api/api_key.html")
        return _empty_frame()

    # Set the API key for pandas-datareader
    os.environ["FRED_API_KEY"] = key

    if end is None:
        end = date.today().isoformat()

    try:
        import pandas_datareader.data as web
    except ImportError:
        logger.error("pandas-datareader not installed. Run: pip install pandas-datareader")
        return _empty_frame()

    all_frames: list[pl.DataFrame] = []

    for sid in series_ids:
        try:
            pdf = web.DataReader(sid, "fred", start, end)
            pdf = pdf.reset_index()
            pdf.columns = ["date", "value"]
            pdf["series_id"] = sid
            pdf = pdf[["date", "series_id", "value"]]
            pdf = pdf.dropna(subset=["value"])

            df = pl.from_pandas(pdf)
            df = df.with_columns(
                pl.col("date").cast(pl.Date),
                pl.col("value").cast(pl.Float64),
            )
            all_frames.append(df)
            logger.info("Fetched %d rows for %s", df.height, sid)

        except Exception as exc:
            logger.warning("Failed to fetch %s: %s", sid, exc)
            continue

    if not all_frames:
        return _empty_frame()

    return pl.concat(all_frames, how="diagonal_relaxed").sort(["series_id", "date"])
