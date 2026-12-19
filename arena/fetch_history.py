"""Download long-history prices (2000 onward) for every stock that was ever in the S&P 500, with membership flags.

Run in Colab (Yahoo Finance is blocked in some environments):

    python -m arena.fetch_history --out data_long
    python -m arena.fetch_history --out data_long --max-tickers 30     # quick test

Writes to --out:
    us_equity_sp500_long.parquet   date, ticker, open, high, low, close, volume, in_sp500
    sp500_membership.parquet       ticker, start_date, end_date
    fetch_report.json              what was fetched, what failed, suspicious data
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from arena.history import (  # noqa: E402
    Downloader,
    add_membership_flag,
    fetch_history,
    load_membership_intervals,
    quality_report,
    tickers_needed,
)

MEMBERSHIP_URL = "https://raw.githubusercontent.com/fja05680/sp500/master/sp500_ticker_start_end.csv"


def _default_downloader() -> Downloader:
    from data.providers.yfinance_provider import fetch_yfinance_data

    def download(tickers: list[str], start: str, end: str | None) -> pl.DataFrame:
        return fetch_yfinance_data(tickers, start=start, end=end, batch_size=40)

    return download


def run(
    out_dir: str | Path,
    start: str = "2000-01-01",
    end: str | None = None,
    membership_csv: str | None = None,
    download: Downloader | None = None,
    max_tickers: int | None = None,
    sleep: float = 1.0,
) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if membership_csv is None:
        print("downloading S&P 500 membership history ...")
        with urllib.request.urlopen(MEMBERSHIP_URL, timeout=60) as resp:
            membership_csv = resp.read().decode("utf-8")
    intervals = load_membership_intervals(membership_csv)
    tickers = tickers_needed(intervals, pl.Series([start]).str.strptime(pl.Date, "%Y-%m-%d")[0])
    if max_tickers:
        tickers = tickers[:max_tickers]
    print(f"{len(tickers)} tickers to download from {start}")

    prices, failed = fetch_history(tickers, start, end, download or _default_downloader(), sleep=sleep)
    flagged = add_membership_flag(prices, intervals) if prices.height else prices
    report = quality_report(prices, tickers, failed)
    if prices.height:
        share = flagged.select(pl.col("in_sp500").cast(pl.Float64).mean()).item()
        report["share_of_rows_in_sp500_at_the_time"] = round(float(share), 3)

    flagged.write_parquet(out / "us_equity_sp500_long.parquet")
    intervals.write_parquet(out / "sp500_membership.parquet")
    (out / "fetch_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "failed_tickers"}, indent=2))
    print(f"failed (no data on Yahoo): {len(failed)} e.g. {failed[:10]}")
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data_long")
    ap.add_argument("--start", default="2000-01-01")
    ap.add_argument("--end", default=None)
    ap.add_argument("--membership-file", default=None, help="local CSV instead of downloading it")
    ap.add_argument("--max-tickers", type=int, default=None, help="only the first N tickers (quick test)")
    args = ap.parse_args()
    csv = Path(args.membership_file).read_text(encoding="utf-8") if args.membership_file else None
    run(args.out, args.start, args.end, csv, max_tickers=args.max_tickers)
    return 0


if __name__ == "__main__":
    sys.exit(main())
