"""Tests for the forward test: which files count, exact entry/exit rules, scoring, verdicts and the page."""

from __future__ import annotations

import io
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from arena import forward as fwd

APP = Path(__file__).resolve().parents[2] / "arena" / "app.py"


# ---------------------------------------------------------------- helpers
def _prices(tickers: dict[str, float], start: str = "2026-12-01", n: int = 60, crypto: bool = False) -> pd.DataFrame:
    """Each ticker grows by its own constant daily rate (open = previous close), on weekdays or every day."""
    dates = pd.date_range(start, periods=n, freq="D" if crypto else "B")
    rows = []
    for t, r in tickers.items():
        for i, d in enumerate(dates):
            rows.append({"date": d, "ticker": t, "open": 100.0 * (1 + r) ** i, "close": 100.0 * (1 + r) ** (i + 1)})
    return pd.DataFrame(rows)


def _signals(
    run: date, data_date: str, scores: dict[str, float], buys: set[str] | None = None, ac: str = "us_equity"
) -> pd.DataFrame:
    buys = buys or set()
    return pd.DataFrame(
        {
            "run_date": pd.Timestamp(run),
            "date": pd.Timestamp(data_date),
            "asset_class": ac,
            "ticker": list(scores),
            "probability": list(scores.values()),
            "signal": [1 if t in buys else 0 for t in scores],
        }
    )


# ---------------------------------------------------------------- which files count
def test_select_snapshots_rules() -> None:
    days = [
        date(2026, 12, 4),
        date(2026, 12, 16),
        date(2026, 12, 17),
        date(2026, 12, 18),
        date(2026, 12, 20),
        date(2026, 12, 21),
        date(2026, 12, 27),
    ]
    # before the freeze: ignored; first counted = 17th; 18th is too close; 20th is 3 days later: counted; 21st too close; 27th counted
    assert fwd.select_snapshots(days) == [date(2026, 12, 17), date(2026, 12, 20), date(2026, 12, 27)]
    assert fwd.select_snapshots([]) == []
    assert fwd.select_snapshots([date(2026, 12, 4)]) == []


def test_discover_uses_file_names_not_the_api() -> None:
    existing = {
        fwd.RAW_URL.format(d="20261217"): b"date,asset_class,ticker,probability,signal\n",
        fwd.RAW_URL.format(d="20261220"): b"x",
    }
    seen: list[str] = []

    def fake(url: str) -> bytes | None:
        seen.append(url)
        return existing.get(url)

    found = fwd.discover_signal_texts(date(2026, 12, 17), date(2026, 12, 21), fake)
    assert sorted(found) == [date(2026, 12, 17), date(2026, 12, 20)]
    assert len(seen) == 5 and all(u.startswith("https://raw.githubusercontent.com/") for u in seen)


# ---------------------------------------------------------------- entry / exit rules
def test_entry_is_the_next_trading_day_open_and_exit_the_hth_close() -> None:
    prices = _prices({"A": 0.01}, start="2026-12-14")  # business days: Mon 14, Tue 15, ...
    sig = _signals(date(2026, 12, 20), "2026-12-17", {"A": 0.6})  # data date Thursday 17th
    out = fwd.forward_returns(sig, prices, horizon=3)
    assert out["entry"].iloc[0] == pd.Timestamp("2026-12-18")  # Friday: first trading day AFTER the data date
    assert out["exit"].iloc[0] == pd.Timestamp("2026-12-22")  # entry day is day 1: Fri 18, Mon 21, Tue 22
    assert out["fwd_return"].iloc[0] == pytest.approx(1.01**3 - 1)  # three days of growth, opening at the entry open


def test_incomplete_window_is_not_scored() -> None:
    prices = _prices({"A": 0.01}, start="2026-12-14", n=6)  # data only until Mon 21st
    out = fwd.forward_returns(_signals(date(2026, 12, 20), "2026-12-17", {"A": 0.6}), prices, horizon=5)
    assert np.isnan(out["fwd_return"].iloc[0]) and pd.isna(out["exit"].iloc[0])


def test_crypto_uses_its_own_seven_day_calendar_and_unknown_tickers_are_nan() -> None:
    prices = _prices({"BTC": 0.01}, start="2026-12-14", crypto=True)
    sig = _signals(date(2026, 12, 20), "2026-12-17", {"BTC": 0.6, "GHOST": 0.5}, ac="crypto")
    out = fwd.forward_returns(sig, prices, horizon=2).set_index("ticker")
    assert out.loc["BTC", "entry"] == pd.Timestamp("2026-12-18") and out.loc["BTC", "exit"] == pd.Timestamp(
        "2026-12-19"
    )
    assert np.isnan(out.loc["GHOST", "fwd_return"])


# ---------------------------------------------------------------- scoring
def _universe(n: int = 20) -> dict[str, float]:
    return {f"T{i:02d}": (i - n / 2) * 0.001 for i in range(n)}  # T19 grows fastest


def test_a_perfect_forecaster_scores_ic_one_and_positive_top_fifth() -> None:
    growth = _universe()
    prices = _prices(growth, start="2026-12-14")
    sig = _signals(date(2026, 12, 20), "2026-12-17", {t: 0.5 + g for t, g in growth.items()}, buys={"T19", "T18"})
    s = fwd.score_snapshot(fwd.forward_returns(sig, prices, 5))
    assert s["matured"] == 1.0 and s["ic"] == pytest.approx(1.0)
    assert s["top_fifth_excess"] > 0 and s["buy_excess"] > 0 and s["n_buy"] == 2


def test_an_anti_forecaster_scores_negative_and_immature_snapshots_are_flagged() -> None:
    growth = _universe()
    prices = _prices(growth, start="2026-12-14")
    sig = _signals(date(2026, 12, 20), "2026-12-17", {t: 0.5 - g for t, g in growth.items()})
    s = fwd.score_snapshot(fwd.forward_returns(sig, prices, 5))
    assert s["ic"] == pytest.approx(-1.0) and s["top_fifth_excess"] < 0
    young = fwd.score_snapshot(fwd.forward_returns(sig, prices.head(100), 40))  # window needs 40 days: not available
    assert young["matured"] == 0.0 and np.isnan(young["ic"])


# ---------------------------------------------------------------- verdicts
def _many_snapshots(n: int, skill: float, seed: int = 0) -> pd.DataFrame:
    """n weekly snapshots over 20 stocks whose returns partly follow the published probabilities."""
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2026-12-01")
    dates = pd.bdate_range(start, periods=n * 5 + 30)
    tickers = [f"T{i:02d}" for i in range(20)]
    rets = {t: rng.normal(0, 0.01, len(dates)) for t in tickers}
    sig_frames = []
    for w in range(n):
        d = dates[w * 5]
        score = {t: rng.random() for t in tickers}
        for t in tickers:  # tomorrow's return leans toward the published score
            idx = w * 5 + 1
            rets[t][idx : idx + 5] += skill * (score[t] - 0.5)
        sig_frames.append(_signals(d.date(), str(d.date()), score))
    rows = []
    for t in tickers:
        px = 100 * np.cumprod(1 + rets[t])
        prev = np.concatenate([[100.0], px[:-1]])
        rows += [{"date": d, "ticker": t, "open": o, "close": c} for d, o, c in zip(dates, prev, px, strict=True)]
    return pd.concat(sig_frames, ignore_index=True), pd.DataFrame(rows)  # type: ignore[return-value]


def test_verdict_says_too_early_until_enough_snapshots_matured() -> None:
    sig, prices = _many_snapshots(5, skill=0.0)
    per = fwd.evaluate(sig, {"us_equity": prices}, 5)
    sm = fwd.summarize(per, "us_equity", 5)
    assert sm.matured == 5 and sm.verdict.startswith("TOO EARLY")


def test_verdict_separates_real_skill_from_noise() -> None:
    sig, prices = _many_snapshots(40, skill=0.01, seed=1)
    skilled = fwd.summarize(fwd.evaluate(sig, {"us_equity": prices}, 5), "us_equity", 5, n_boot=1500)
    assert skilled.matured >= 12 and skilled.verdict.startswith("Evidence of skill")
    sig, prices = _many_snapshots(40, skill=0.0, seed=2)
    noise = fwd.summarize(fwd.evaluate(sig, {"us_equity": prices}, 5), "us_equity", 5, n_boot=1500)
    assert noise.verdict.startswith("No significant skill")


# ---------------------------------------------------------------- loading
def test_load_live_with_fake_downloads() -> None:
    growth = _universe(12)
    text = _signals(date(2026, 12, 17), "2026-12-16", {t: 0.5 + g for t, g in growth.items()}).drop(columns="run_date")
    prices = _prices(growth, start="2026-12-01")
    buf = io.BytesIO()
    prices.to_parquet(buf)

    def fake(url: str) -> bytes | None:
        if url.endswith("signals_20261217.csv"):
            return text.to_csv(index=False).encode()
        if url.endswith("_latest.parquet"):
            return buf.getvalue()
        return None

    live = fwd.load_live(today=date(2026, 12, 19), fetch=fake)
    assert live.run_dates == [date(2026, 12, 17)] and set(live.prices) == set(fwd.ASSET_CLASSES)
    per = fwd.evaluate_all(live)
    assert set(per["horizon"]) == {5, 20} and set(per["asset_class"]) == {"us_equity"}


# ---------------------------------------------------------------- the page
def test_forward_page_renders_and_survives_network_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("streamlit")
    import streamlit as st
    from streamlit.testing.v1 import AppTest

    growth = _universe(15)
    live = fwd.LiveData(
        _signals(date(2026, 12, 17), "2026-12-16", {t: 0.5 + g for t, g in growth.items()}, buys={"T14"}),
        {ac: _prices(growth, start="2026-12-01") for ac in fwd.ASSET_CLASSES},
        [date(2026, 12, 17)],
        "test",
    )
    monkeypatch.setattr(fwd, "load_live", lambda *a, **k: live)
    st.cache_data.clear()
    at = AppTest.from_file(str(APP), default_timeout=90).run()
    at.sidebar.radio[0].set_value("Forward test (live)").run()
    assert not at.exception and len(at.dataframe) >= 1
    assert any("TOO EARLY" in str(df.value) for df in at.dataframe)

    def boom(*a: object, **k: object) -> fwd.LiveData:
        raise TimeoutError("offline")

    monkeypatch.setattr(fwd, "load_live", boom)
    st.cache_data.clear()
    at = AppTest.from_file(str(APP), default_timeout=90).run()
    at.sidebar.radio[0].set_value("Forward test (live)").run()
    assert not at.exception and any("Could not reach GitHub" in e.value for e in at.error)
    st.cache_data.clear()
