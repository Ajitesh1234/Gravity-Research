"""SimFin bulk CSV loader — loads from local path (Colab/GDrive).

Handles Point-in-Time alignment using Publish Date (not Fiscal Period end date).
"""

from __future__ import annotations

import logging
from pathlib import Path

import polars as pl

logger = logging.getLogger(__name__)


def load_simfin_data(
    csv_path: str | Path,
    dataset: str = "income",
) -> pl.DataFrame:
    """Load SimFin bulk CSV and apply point-in-time alignment.

    Parameters
    ----------
    csv_path : str | Path
        Path to the SimFin bulk CSV (e.g. on Google Drive).
    dataset : str
        Dataset type: "income", "balance", "cashflow", "derived".

    Returns
    -------
    pl.DataFrame
        With a ``pit_date`` column = Publish Date (the date data was
        actually available to investors), not the fiscal period end.
    """
    path = Path(csv_path)
    if not path.exists():
        logger.error("SimFin CSV not found: %s", path)
        return pl.DataFrame()

    # SimFin CSVs use semicolon delimiter
    df = pl.read_csv(str(path), separator=";", infer_schema_length=10000)

    # Normalize column names
    df = df.rename({col: col.strip().lower().replace(" ", "_") for col in df.columns})

    # Identify key columns
    ticker_col = next((c for c in df.columns if c in ("ticker", "symbol")), None)
    publish_col = next((c for c in df.columns if "publish" in c), None)
    fiscal_col = next((c for c in df.columns if "fiscal" in c and "period" not in c), None)

    if publish_col:
        # Point-in-Time: use publish date as the alignment date
        df = df.with_columns(pl.col(publish_col).str.to_date("%Y-%m-%d").alias("pit_date"))
        logger.info("Using '%s' as PIT date", publish_col)
    elif fiscal_col:
        # Fallback: add ~90 day lag to fiscal period end for conservative PIT
        df = df.with_columns(
            (pl.col(fiscal_col).str.to_date("%Y-%m-%d") + pl.duration(days=90)).alias("pit_date")
        )
        logger.warning("No publish date found, using fiscal date + 90 day lag for PIT")
    else:
        logger.error("Cannot determine date columns in SimFin data")
        return df

    if ticker_col and ticker_col != "ticker":
        df = df.rename({ticker_col: "ticker"})

    return df.sort(["ticker", "pit_date"] if "ticker" in df.columns else ["pit_date"])
