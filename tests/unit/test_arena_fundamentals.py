"""Tests for point-in-time fundamentals: filing-date rules, trailing twelve months, splits and the downloader."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import polars as pl
import pytest

from arena.fetch_fundamentals import CIK_URL, parse_price_download, run
from arena.fundamentals import extract_facts, point_in_time, split_factor, trailing_twelve_months


def _f(start: str | None, end: str, filed: str, val: float, form: str = "10-Q") -> dict[str, Any]:
    row = {"end": end, "filed": filed, "val": val, "form": form}
    return row if start is None else {**row, "start": start}


def _payload() -> dict[str, Any]:
    income = [
        _f("2019-01-01", "2019-03-31", "2019-05-01", 10),  # Q1 2019
        _f("2019-01-01", "2019-12-31", "2020-02-15", 100, "10-K"),  # full year 2019
        _f("2019-01-01", "2019-03-31", "2020-05-01", 11),  # restated comparative in the next year's 10-Q
        _f("2020-01-01", "2020-03-31", "2020-05-01", 30),  # Q1 2020
    ]
    assets = [_f(None, "2019-03-31", "2019-05-01", 500), _f(None, "2020-03-31", "2020-05-01", 600)]
    shares = [_f(None, "2019-04-20", "2019-05-01", 100), _f(None, "2020-04-20", "2020-05-01", 100)]
    return {"facts": {"us-gaap": {"NetIncomeLoss": {"units": {"USD": income}}, "Assets": {"units": {"USD": assets}}},
                      "dei": {"EntityCommonStockSharesOutstanding": {"units": {"shares": shares}}}}}  # fmt: skip


def test_value_appears_the_day_after_filing_and_ttm_uses_first_filed_numbers() -> None:
    rows = point_in_time("AAA", extract_facts(_payload()))
    by_day = {r["available_date"]: r for r in rows}
    assert min(by_day) == date(2019, 5, 2)  # filed 1 May, usable 2 May
    assert by_day[date(2020, 2, 16)]["net_income_ttm"] == 100
    q1 = by_day[date(2020, 5, 2)]
    assert q1["net_income_ttm"] == 100 + 30 - 10  # annual + new quarter - the quarter as FIRST reported (10, not 11)
    assert q1["assets"] == 600 and q1["assets_prev"] == 500
    assert by_day[date(2019, 5, 2)]["net_income_ttm"] is None  # no full year yet: missing, not guessed


def test_future_filings_never_change_the_past() -> None:
    facts = extract_facts(_payload())
    full = point_in_time("AAA", facts)
    cut = point_in_time("AAA", [r for r in facts if r["filed"] <= date(2020, 3, 1)])
    assert full[: len(cut)] == cut


def test_share_counts_move_to_todays_split_basis() -> None:
    splits = [(date(2019, 9, 1), 4.0)]
    assert split_factor(splits, date(2019, 5, 1)) == 4.0 and split_factor(splits, date(2020, 5, 1)) == 1.0
    rows = {r["available_date"]: r for r in point_in_time("AAA", extract_facts(_payload()), splits)}
    assert rows[date(2019, 5, 2)]["shares"] == 400  # reported before the split
    assert rows[date(2020, 5, 2)]["shares"] == 100  # reported after it


def test_stale_and_incomplete_periods_are_missing() -> None:
    year = {(date(2018, 1, 1), date(2018, 12, 31)): 5.0}
    assert trailing_twelve_months(year, date(2019, 3, 1)) == 5.0
    assert trailing_twelve_months(year, date(2020, 1, 1)) is None
    assert trailing_twelve_months({(date(2019, 1, 1), date(2019, 6, 30)): 3.0}, date(2019, 8, 1)) is None


def test_revenue_history_survives_a_change_of_tag() -> None:
    payload = {"facts": {"us-gaap": {
        "SalesRevenueNet": {"units": {"USD": [_f("2016-01-01", "2016-12-31", "2017-02-01", 7, "10-K")]}},
        "RevenueFromContractWithCustomerExcludingAssessedTax": {"units": {"USD": [_f("2019-01-01", "2019-12-31", "2020-02-01", 9, "10-K")]}},
    }}}  # fmt: skip
    assert [r["revenue_ttm"] for r in point_in_time("A", extract_facts(payload))] == [7, 9]


def test_price_download_parsing() -> None:
    idx = pd.to_datetime(["2020-01-02", "2020-01-03"])
    data = pd.concat({"AAA": pd.DataFrame({"Close": [10.0, 11.0], "Stock Splits": [0.0, 2.0]}, index=idx)}, axis=1)
    closes, splits = parse_price_download(data, ["AAA", "GONE"])
    assert closes["ticker"].unique().tolist() == ["AAA"] and splits["ratio"].tolist() == [2.0]


def test_run_writes_files_and_counts_missing_companies(tmp_path: Path) -> None:
    def get(url: str) -> Any:
        return {"0": {"ticker": "AAA", "cik_str": 1}} if url == CIK_URL else _payload()

    def prices(tickers: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
        return (pd.DataFrame({"date": ["2020-01-02"], "ticker": ["AAA"], "close": [10.0]}),
                pd.DataFrame(columns=["date", "ticker", "ratio"]))  # fmt: skip

    rep = run(tmp_path, ["AAA", "DEAD"], get, prices, sleep=0.0, log=lambda _m: None)
    assert rep["with_fundamentals"] == 1 and rep["no_sec_id"] == 1
    table = pl.read_parquet(tmp_path / "fundamentals_pit.parquet")
    assert table.height > 0 and set(table["ticker"]) == {"AAA"}
    assert json.loads((tmp_path / "fundamentals_report.json").read_text())["tickers"] == 2
    assert pytest.approx(10.0) == pd.read_parquet(tmp_path / "prices_split_adjusted.parquet")["close"].iloc[0]
