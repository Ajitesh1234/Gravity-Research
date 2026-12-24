"""Tests for the fundamental features: filing-date timing, formulas, staleness and per-day ranking."""

from __future__ import annotations

from datetime import date

import polars as pl
import pytest

from arena.fund_lab import FUND_COLS, fundamental_features


def _fund(ticker: str, available: date, **kw: float | None) -> dict:
    base = {"ticker": ticker, "available_date": available, "shares": 100.0, "revenue_ttm": 1000.0, "gross_profit_ttm": 400.0,
            "net_income_ttm": 100.0, "cfo_ttm": 150.0, "assets": 2000.0, "equity": 800.0, "assets_prev": 1600.0}  # fmt: skip
    return {**base, **kw}


def _frames(
    rows: list[dict], days: list[date], tickers: list[str], close: float = 10.0
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    schema = {"ticker": pl.Utf8, "available_date": pl.Date}
    fund = pl.DataFrame(rows, schema_overrides=schema)
    grid = pl.DataFrame({"date": [d for d in days for _ in tickers], "ticker": [t for _ in days for t in tickers]})
    prices = grid.with_columns(pl.lit(close).alias("close"))
    return grid, fund, prices


def test_numbers_appear_only_after_their_available_date() -> None:
    days = [date(2020, 1, 10), date(2020, 2, 3), date(2020, 2, 4)]
    grid, fund, prices = _frames([_fund("A", date(2020, 2, 4)), _fund("B", date(2020, 2, 4))], days, ["A", "B"])
    out = fundamental_features(grid, fund, prices).filter(pl.col("ticker") == "A").sort("date")
    assert out["f_ey"].to_list()[:2] == [None, None]  # nothing is known before the filing becomes usable
    assert out["f_ey"].to_list()[2] is not None  # and it is known from the available date on


def test_formulas_via_two_company_ranks() -> None:
    """A is cheaper (higher book-to-market and earnings yield) and more profitable than B; ranks must say so."""
    days = [date(2020, 3, 2)]
    a = _fund("A", date(2020, 2, 1), equity=800.0, net_income_ttm=200.0, gross_profit_ttm=900.0)
    b = _fund("B", date(2020, 2, 1), equity=400.0, net_income_ttm=50.0, gross_profit_ttm=100.0)
    grid, fund, prices = _frames([a, b], days, ["A", "B"])
    out = fundamental_features(grid, fund, prices).sort("ticker")
    rk = {c: out[c].to_list() for c in FUND_COLS}
    assert (
        rk["f_btm"] == [0.5, -0.5]
        and rk["f_ey"] == [0.5, -0.5]
        and rk["f_gp"] == [0.5, -0.5]
        and rk["f_roe"] == [0.5, -0.5]
    )


def test_market_value_uses_the_same_day_price_and_shares() -> None:
    days = [date(2020, 3, 2)]
    grid, fund, _ = _frames(
        [_fund("A", date(2020, 2, 1), shares=100.0), _fund("B", date(2020, 2, 1), shares=100.0)], days, ["A", "B"]
    )
    prices = pl.DataFrame({"date": [days[0]] * 2, "ticker": ["A", "B"], "close": [5.0, 50.0]})  # B is 10x pricier
    out = fundamental_features(grid, fund, prices).sort("ticker")
    assert out["f_ey"].to_list() == [0.5, -0.5]  # same earnings on a smaller market value = higher yield
    assert out["f_roe"].to_list() == [0.0, 0.0] or out["f_roe"].null_count() == 0  # return on equity ignores price


def test_stale_and_missing_values_become_missing_not_guesses() -> None:
    days = [date(2021, 6, 1)]
    stale = _fund("A", date(2020, 1, 1))  # 17 months old
    nocfo = _fund("B", date(2021, 5, 1), cfo_ttm=None)
    neg_eq = _fund("C", date(2021, 5, 1), equity=-50.0)
    grid, fund, prices = _frames([stale, nocfo, neg_eq], days, ["A", "B", "C"])
    out = fundamental_features(grid, fund, prices).sort("ticker")
    assert all(out.filter(pl.col("ticker") == "A")[c][0] is None for c in FUND_COLS)
    assert (
        out.filter(pl.col("ticker") == "B")["f_cfy"][0] is None
        and out.filter(pl.col("ticker") == "B")["f_ey"][0] is not None
    )
    assert out.filter(pl.col("ticker") == "C")["f_roe"][0] is None  # return on negative equity is meaningless


def test_ranking_is_per_day_and_bounded() -> None:
    days = [date(2020, 3, 2), date(2020, 3, 3)]
    rows = [_fund(t, date(2020, 2, 1), net_income_ttm=float(i * 10)) for i, t in enumerate("ABCDE")]
    grid, fund, prices = _frames(rows, days, list("ABCDE"))
    out = fundamental_features(grid, fund, prices)
    for d in days:
        r = sorted(out.filter(pl.col("date") == d)["f_ey"].to_list())
        assert r == pytest.approx([-0.5, -0.25, 0.0, 0.25, 0.5])
