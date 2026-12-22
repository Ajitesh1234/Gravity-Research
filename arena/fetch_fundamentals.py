"""Download point-in-time SEC fundamentals, split-only-adjusted prices and splits for the long-history tickers.

Run in Colab. SEC requires a contact in the request header, e.g. "Jane Doe jane@example.com":

    python -m arena.fetch_fundamentals --user-agent "$SEC_USER_AGENT" --out data_fund --max-tickers 20
    python -m arena.fetch_fundamentals --user-agent "$SEC_USER_AGENT" --out data_fund
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from arena.fundamentals import PIT_COLUMNS, extract_facts, point_in_time  # noqa: E402

CIK_URL = "https://www.sec.gov/files/company_tickers.json"
FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
HISTORY_URL = "https://github.com/{user}/Gravity-Research/releases/download/history-data/us_equity_sp500_long.parquet"
Getter = Callable[[str], Any]


def sec_getter(user_agent: str) -> Getter:
    """JSON GET with the SEC's required contact header; None for 404."""

    def get(url: str) -> Any:
        req = urllib.request.Request(url, headers={"User-Agent": user_agent})
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                return json.loads(resp.read())
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None
            raise

    return get


def parse_price_download(data: pd.DataFrame, tickers: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a yfinance(auto_adjust=False, actions=True, group_by='ticker') frame into closes and splits."""
    closes, splits = [], []
    for t in tickers:
        if isinstance(data.columns, pd.MultiIndex):
            if t not in data.columns.get_level_values(0):
                continue
            sub = data[t]
        else:
            sub = data
        c = sub["Close"].dropna()
        if c.empty:
            continue
        closes.append(pd.DataFrame({"date": c.index, "ticker": t, "close": c.to_numpy()}))
        if "Stock Splits" in sub.columns:
            s = sub["Stock Splits"].fillna(0)
            s = s[s > 0]
            splits.append(pd.DataFrame({"date": s.index, "ticker": t, "ratio": s.to_numpy()}))
    empty_c = pd.DataFrame(columns=["date", "ticker", "close"])
    empty_s = pd.DataFrame(columns=["date", "ticker", "ratio"])
    return (pd.concat(closes) if closes else empty_c), (pd.concat(splits) if splits else empty_s)


def yahoo_prices(tickers: list[str], batch: int = 40) -> tuple[pd.DataFrame, pd.DataFrame]:
    import yfinance as yf

    closes, splits = [], []
    for i in range(0, len(tickers), batch):
        part = tickers[i : i + batch]
        data = yf.download(
            part, start="2008-01-01", auto_adjust=False, actions=True, group_by="ticker", progress=False, threads=True
        )
        c, s = parse_price_download(data, part)
        closes.append(c)
        splits.append(s)
        print(f"  prices {min(i + batch, len(tickers))}/{len(tickers)}", flush=True)
    return pd.concat(closes), pd.concat(splits)


def run(
    out_dir: str | Path,
    tickers: list[str],
    get: Getter,
    prices: Callable[[list[str]], tuple[pd.DataFrame, pd.DataFrame]] = yahoo_prices,
    sleep: float = 0.15,
    log: Callable[[str], None] = print,
) -> dict[str, Any]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    closes, splits = prices(tickers)
    closes["date"] = pd.to_datetime(closes["date"]).dt.date
    splits["date"] = pd.to_datetime(splits["date"]).dt.date
    by_ticker: dict[str, list[tuple[date, float]]] = {
        str(t): list(zip(g["date"], g["ratio"].astype(float), strict=True)) for t, g in splits.groupby("ticker")
    }
    mapping = {str(e["ticker"]).upper().replace(".", "-"): int(e["cik_str"]) for e in get(CIK_URL).values()}
    rows: list[dict[str, Any]] = []
    no_cik, failed, empty = [], [], []
    for n, t in enumerate(tickers, 1):
        cik = mapping.get(t)
        if cik is None:
            no_cik.append(t)
            continue
        try:
            payload = get(FACTS_URL.format(cik=cik))
        except Exception as exc:  # one bad company must not stop the run
            log(f"  {t}: {exc}")
            failed.append(t)
            continue
        got = point_in_time(t, extract_facts(payload), by_ticker.get(t, [])) if payload else []
        if got:
            rows += got
        else:
            empty.append(t)
        if sleep:
            time.sleep(sleep)
        if n % 50 == 0:
            log(f"  companies {n}/{len(tickers)}")
    schema = {c: pl.Float64 for c in PIT_COLUMNS} | {"ticker": pl.Utf8, "available_date": pl.Date}
    table = pl.DataFrame(rows, schema=schema) if rows else pl.DataFrame(schema=schema)
    table.sort(["ticker", "available_date"]).write_parquet(out / "fundamentals_pit.parquet")
    closes.to_parquet(out / "prices_split_adjusted.parquet", index=False)
    splits.to_parquet(out / "splits.parquet", index=False)
    values = [c for c in PIT_COLUMNS if c not in ("ticker", "available_date")]
    report = {
        "tickers": len(tickers),
        "with_prices": int(closes["ticker"].nunique()),
        "with_fundamentals": int(table["ticker"].n_unique()) if table.height else 0,
        "rows": table.height,
        "first_date": str(table["available_date"].min()) if table.height else None,
        "last_date": str(table["available_date"].max()) if table.height else None,
        "share_of_rows_filled": {c: round(1 - table[c].null_count() / table.height, 2) for c in values}
        if table.height
        else {},
        "no_sec_id": len(no_cik),
        "no_data": len(empty),
        "failed": len(failed),
        "no_sec_id_examples": no_cik[:15],
    }
    (out / "fundamentals_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    log(json.dumps(report, indent=2))
    return report


def long_history_tickers(user: str, cache: Path) -> list[str]:
    """Every ticker that was an index member at some time since 2009 and has price data."""
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / "us_equity_sp500_long.parquet"
    if not path.exists():
        urllib.request.urlretrieve(HISTORY_URL.format(user=user), path)
    scan = pl.scan_parquet(path).filter(pl.col("in_sp500") & (pl.col("date") >= date(2009, 1, 1)))
    return sorted(scan.select("ticker").unique().collect()["ticker"].to_list())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--user-agent", required=True, help="your name and email, required by the SEC")
    ap.add_argument("--out", default="data_fund")
    ap.add_argument("--user", default="Ajitesh1234")
    ap.add_argument("--max-tickers", type=int)
    args = ap.parse_args()
    if "@" not in args.user_agent:
        ap.error("--user-agent must contain a contact email (SEC fair-access rule)")
    tickers = long_history_tickers(args.user, Path("data_cache"))
    if args.max_tickers:
        tickers = tickers[: args.max_tickers]
    print(f"{len(tickers)} tickers")
    run(args.out, tickers, sec_getter(args.user_agent))
    return 0


if __name__ == "__main__":
    sys.exit(main())
