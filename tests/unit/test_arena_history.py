"""Tests for the long-history data tools (symbols, membership flags, download retries, quality report)."""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

import polars as pl

from arena.fetch_history import run
from arena.history import (
    add_membership_flag,
    fetch_history,
    load_membership_intervals,
    quality_report,
    tickers_needed,
    to_yahoo_symbol,
)

MEMBERS = """ticker,start_date,end_date
AAA,1996-01-02,
BRK.B,2010-02-16,
OLD,1996-01-02,2003-06-30
OLD,2010-01-04,2012-01-02
GONE,1998-05-01,1999-12-31
"""


def _prices(tickers: list[str], n: int = 60, start: date = date(2003, 1, 1)) -> pl.DataFrame:
    rows = []
    for t in tickers:
        for i in range(n):
            px = 100.0 + i
            rows.append(
                {
                    "date": start + timedelta(days=i),
                    "ticker": t,
                    "open": px,
                    "high": px + 1,
                    "low": px - 1,
                    "close": px,
                    "volume": 1e6,
                }
            )
    return pl.DataFrame(rows)


def test_yahoo_symbol_conversion() -> None:
    assert to_yahoo_symbol("BRK.B") == "BRK-B"
    assert to_yahoo_symbol(" bf.b ") == "BF-B"


def test_membership_parsing_and_needed_tickers() -> None:
    iv = load_membership_intervals(MEMBERS)
    assert set(iv["ticker"]) == {"AAA", "BRK-B", "OLD", "GONE"}
    assert iv.filter(pl.col("ticker") == "AAA")["end_date"][0] is None  # still a member
    need = tickers_needed(iv, date(2000, 1, 1))
    assert need == ["AAA", "BRK-B", "OLD"]  # GONE left the index before 2000


def test_membership_flag_dates_and_reused_ticker() -> None:
    iv = load_membership_intervals(MEMBERS)
    p = pl.DataFrame(
        {
            "date": [date(2003, 6, 30), date(2003, 7, 1), date(2011, 5, 5), date(2012, 1, 3), date(2005, 1, 3)],
            "ticker": ["OLD", "OLD", "OLD", "OLD", "BRK-B"],
            "open": 1.0,
            "high": 1.0,
            "low": 1.0,
            "close": 1.0,
            "volume": 1.0,
        }
    )
    out = add_membership_flag(p, iv)
    assert out["in_sp500"].to_list() == [
        True,
        False,
        True,
        False,
        False,
    ]  # end date counts; gap between spells; BRK-B joined 2010
    assert out.height == p.height  # no rows duplicated by the join
    assert add_membership_flag(p.with_columns(pl.lit("UNKNOWN").alias("ticker")), iv)["in_sp500"].sum() == 0


def test_fetch_history_retries_empty_tickers_and_reports_failures() -> None:
    calls: list[list[str]] = []

    def fake(tickers: list[str], start: str, end: str | None) -> pl.DataFrame:
        calls.append(list(tickers))
        if len(tickers) > 1:  # the batch call: only A and B come back; C is empty (flaky), D does not exist
            return _prices([t for t in tickers if t in ("A", "B")])
        if tickers[0] == "C":
            return _prices(["C"])  # works on the single retry
        return pl.DataFrame(schema=_prices(["Z"]).schema)  # D: nothing, ever

    df, failed = fetch_history(["A", "B", "C", "D"], "2003-01-01", None, fake, sleep=0.0, log=lambda _m: None)
    assert sorted(df["ticker"].unique().to_list()) == ["A", "B", "C"]
    assert failed == ["D"]
    assert ["C"] in calls and ["D"] in calls
    assert df.select(pl.col("close").is_null().sum()).item() == 0


def test_fetch_history_drops_empty_rows_and_duplicates() -> None:
    base = _prices(["A"], n=40)
    bad = base.head(3).with_columns(pl.lit(None, dtype=pl.Float64).alias("close"))  # empty rows
    dup = base.head(5)
    df, failed = fetch_history(
        ["A"], "2003-01-01", None, lambda *_a: pl.concat([base, bad, dup]), sleep=0.0, log=lambda _m: None
    )
    assert failed == []
    assert df.height == 40
    assert df.select(pl.struct("ticker", "date").is_duplicated().sum()).item() == 0


def test_fetch_history_survives_a_failing_download() -> None:
    def flaky(tickers: list[str], start: str, end: str | None) -> pl.DataFrame:
        if len(tickers) == 1:
            raise RuntimeError("network down")
        return _prices(["A"])

    df, failed = fetch_history(["A", "B"], "2003-01-01", None, flaky, sleep=0.0, log=lambda _m: None)
    assert df["ticker"].unique().to_list() == ["A"]
    assert failed == ["B"]


def test_quality_report_flags_suspicious_moves() -> None:
    p = _prices(["A", "B"], n=30)
    spiked = p.with_columns(
        pl.when((pl.col("ticker") == "B") & (pl.col("date") == date(2003, 1, 20)))
        .then(pl.col("close") * 5)
        .otherwise(pl.col("close"))
        .alias("close")
    )
    rep = quality_report(spiked, ["A", "B", "C"], ["C"])
    assert rep["requested"] == 3 and rep["fetched"] == 2 and rep["failed"] == 1
    assert rep["tickers_with_a_daily_move_over_100pct"] == ["B"]
    assert quality_report(pl.DataFrame(schema=_prices(["Z"]).schema), ["A"], ["A"])["fetched"] == 0


def test_run_writes_all_files(tmp_path: Path) -> None:
    def fake(tickers: list[str], start: str, end: str | None) -> pl.DataFrame:
        return _prices([t for t in tickers if t != "OLD"], n=80, start=date(2010, 1, 4))

    rep = run(tmp_path, start="2000-01-01", membership_csv=MEMBERS, download=fake, sleep=0.0)
    assert (tmp_path / "us_equity_sp500_long.parquet").exists()
    saved = pl.read_parquet(tmp_path / "us_equity_sp500_long.parquet")
    assert {"in_sp500", "close", "ticker", "date"} <= set(saved.columns)
    assert set(saved["ticker"]) == {"AAA", "BRK-B"}
    assert rep["failed_tickers"] == ["OLD"]
    assert json.loads((tmp_path / "fetch_report.json").read_text())["fetched"] == 2
    assert (tmp_path / "sp500_membership.parquet").exists()
