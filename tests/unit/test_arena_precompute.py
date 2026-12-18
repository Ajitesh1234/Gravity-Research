"""Tests for the Model Arena precompute logic (point-in-time training, signals, backtests, output files)."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
import pytest
import yaml

from arena.core import Scenario, load_results, validate_results
from arena.precompute import (
    ArenaConfig,
    ScenarioOutput,
    buy_hold_returns,
    inner_split,
    portfolio_returns,
    random_control_draws,
    rebalance_signals,
    run_scenario,
    training_cutoff,
    write_random_draws,
    write_results,
)

ROOT = Path(__file__).resolve().parents[2]
ZERO_COST = {
    "cost_models": {
        "us_equity": {
            "spread_bps": 0,
            "commission_pct": 0,
            "slippage_bps": 0,
            "min_commission": 0,
            "short_borrow_rate": 0,
        }
    },
    "risk": {},
}


def _bdays(n: int, start: str = "2015-01-01") -> np.ndarray:
    return pd.bdate_range(start, periods=n).to_numpy().astype("datetime64[D]")


# ---------------------------------------------------------------- training cutoff
def test_training_cutoff_is_label_safe() -> None:
    cfg = ArenaConfig(embargo_days=30, horizon=20, min_train_days=100)
    dates = np.repeat(_bdays(600), 3)  # 3 tickers per date
    start = date(2016, 6, 1)
    cut = training_cutoff(dates, start, cfg)
    assert cut is not None
    unique = np.unique(dates)
    pos = int(np.searchsorted(unique, cut))
    # the label of the last training row ends `horizon` trading days later, still before start - embargo
    label_end = unique[pos + cfg.horizon]
    assert label_end <= np.datetime64(start - timedelta(days=cfg.embargo_days), "D")


def test_training_cutoff_none_when_history_is_short() -> None:
    cfg = ArenaConfig(min_train_days=750)
    dates = np.repeat(_bdays(400), 2)
    assert training_cutoff(dates, date(2016, 9, 1), cfg) is None


def test_inner_split_has_purge_gap_and_is_chronological() -> None:
    dates = np.repeat(_bdays(300), 4)
    tr, va = inner_split(dates, frac=0.85, purge_dates=20)
    assert len(set(tr) & set(va)) == 0
    unique = np.unique(dates)
    gap = np.searchsorted(unique, dates[va].min()) - np.searchsorted(unique, dates[tr].max())
    assert gap >= 20


# ---------------------------------------------------------------- signals and backtests
def _window(n_days: int = 30) -> tuple[pl.DataFrame, np.ndarray]:
    dates = pd.bdate_range("2020-03-02", periods=n_days)
    daily = {"A": 0.01, "B": 0.0, "C": -0.01, "D": 0.0}
    rows = []
    for t, r in daily.items():
        for i, d in enumerate(dates):
            prev_close = 100.0 * (1 + r) ** i
            close = 100.0 * (1 + r) ** (i + 1)
            rows.append({"date": d.date(), "ticker": t, "open": prev_close, "close": close, "volume": 1e6})
    df = pl.DataFrame(rows).sort(["date", "ticker"])
    foresight = df["ticker"].replace({"A": 3.0, "B": 2.0, "D": 1.0, "C": 0.0}).cast(pl.Float64).to_numpy()
    return df, foresight


def test_rebalance_signals_topk_and_cadence() -> None:
    df, score = _window(30)
    sig = rebalance_signals(df, score, top_k=2, every=5)
    assert sig["date"].n_unique() == 6  # 30 days, every 5th
    per_day = sig.group_by("date").agg((pl.col("signal") > 0).sum().alias("longs"))
    assert (per_day["longs"] == 2).all()
    first = sig.filter(pl.col("date") == sig["date"].min()).sort("ticker")
    assert dict(zip(first["ticker"], first["signal"], strict=True)) == {"A": 1.0, "B": 1.0, "C": -1.0, "D": -1.0}


def test_portfolio_returns_reward_good_signals_and_are_causal() -> None:
    df, score = _window(30)
    cfg = ArenaConfig(top_k=1, rebalance_every=5)
    good = portfolio_returns(df, rebalance_signals(df, score, 1, 5), ZERO_COST, cfg)
    bad = portfolio_returns(df, rebalance_signals(df, -score, 1, 5), ZERO_COST, cfg)
    assert good.iloc[0] == 0.0  # nothing can be earned before the first order executes
    assert good.iloc[1] == pytest.approx(0.01)  # held from the OPEN of day 1: earns that day's open-to-close only
    assert good.sum() > 0.2
    assert bad.sum() < -0.2


def test_costs_reduce_returns() -> None:
    df, score = _window(30)
    cfg = ArenaConfig(top_k=1, rebalance_every=5)
    sim = yaml.safe_load((ROOT / "configs" / "simulation.yaml").read_text())
    free = portfolio_returns(df, rebalance_signals(df, score, 1, 5), ZERO_COST, cfg).sum()
    costly = portfolio_returns(df, rebalance_signals(df, score, 1, 5), sim, cfg).sum()
    assert costly < free


def test_buy_hold_first_day_is_zero() -> None:
    df, _ = _window(10)
    bh = buy_hold_returns(df)
    assert bh.iloc[0] == 0.0
    assert bh.iloc[1] == pytest.approx(0.0, abs=1e-12)  # +1%, 0%, -1%, 0% average to ~0


# ---------------------------------------------------------------- output files
def _fake_output(sid: str, ret: float) -> ScenarioOutput:
    dates = pd.bdate_range("2020-03-02", periods=5)
    frames, runs = [], []
    for mid, bench in (("lgbm", False), ("buy_hold", True)):
        frames.append(pd.DataFrame({"scenario_id": sid, "model_id": mid, "date": dates, "ret": ret}))
        runs.append(
            {
                "scenario_id": sid,
                "model_id": mid,
                "train_end": None if bench else "2019-12-31",
                "data_tier": "A",
                "data_version": "t",
            }
        )
    return ScenarioOutput(pd.concat(frames, ignore_index=True), runs, date(2019, 12, 31), 10)


def test_write_results_merges_and_replaces(tmp_path: Path) -> None:
    scs = [
        Scenario("s1", "One", date(2020, 3, 2), date(2020, 3, 6)),
        Scenario("s2", "Two", date(2020, 3, 2), date(2020, 3, 6)),
    ]
    write_results(tmp_path, scs, {"s1": _fake_output("s1", 0.01)})
    write_results(tmp_path, scs, {"s2": _fake_output("s2", 0.02)})
    write_results(tmp_path, scs, {"s1": _fake_output("s1", 0.03)})  # redo s1
    res = load_results(tmp_path)
    assert not res.is_sample
    assert [s.id for s in res.scenarios] == ["s1", "s2"]
    s1 = res.returns[res.returns["scenario_id"] == "s1"]
    assert (s1["ret"] == 0.03).all()
    assert len(res.returns) == 2 * 2 * 5  # no duplicates after the redo


# ---------------------------------------------------------------- end to end (small and fast)
def test_end_to_end_small_run_matches_app_format(tmp_path: Path) -> None:
    pytest.importorskip("lightgbm")
    pytest.importorskip("xgboost")
    pytest.importorskip("catboost")

    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2015-01-01", periods=900)
    tickers = [f"T{i}" for i in range(12)]
    rows: list[dict[str, Any]] = []
    for t in tickers:
        px = 100.0
        for d in dates:
            ret = rng.normal(0, 0.01)
            rows.append(
                {
                    "date": d.date(),
                    "ticker": t,
                    "open": px,
                    "close": px * (1 + ret),
                    "volume": 1e6,
                    "f1": ret,
                    "f2": rng.normal(),
                    "f3": rng.normal(),
                }
            )
            px *= 1 + ret
    frame = pl.DataFrame(rows).sort(["date", "ticker"])
    labels = (rng.random(frame.height) > 0.5).astype(float)
    labels[-50:] = np.nan  # the most recent rows have no label yet
    X = frame.select(["f1", "f2", "f3"]).to_numpy().astype(np.float32)

    train_cfg = yaml.safe_load((ROOT / "configs" / "training.yaml").read_text())
    sim_cfg = yaml.safe_load((ROOT / "configs" / "simulation.yaml").read_text())
    cfg = ArenaConfig(top_k=3, rebalance_every=5, min_train_days=300)
    sc = Scenario("test_sc", "Test scenario", date(2018, 3, 1), date(2018, 4, 27), "historical")

    out = run_scenario(
        frame, X, labels, sc, sim_cfg, train_cfg, cfg, data_version="unit", fast=True, log=lambda _m: None
    )
    assert out is not None
    assert out.train_end <= sc.start - timedelta(
        days=cfg.embargo_days + 20
    )  # embargo plus label horizon (in calendar days)

    write_results(tmp_path, [sc], {sc.id: out})
    res = load_results(tmp_path)
    validate_results(res)
    models = set(res.returns["model_id"])
    assert models == {"lgbm", "catboost", "xgboost", "ensemble", "random_top_k", "buy_hold"}
    runs = res.runs.set_index("model_id")
    assert runs.loc["buy_hold", "train_end"] is None or pd.isna(runs.loc["buy_hold", "train_end"])
    assert runs.loc["lgbm", "train_end"] == out.train_end.isoformat()
    assert res.returns["date"].min() >= pd.Timestamp(sc.start)
    assert res.returns["date"].max() <= pd.Timestamp(sc.end)


def test_run_scenario_skips_when_history_is_too_short() -> None:
    dates = pd.bdate_range("2019-01-01", periods=100)
    frame = pl.DataFrame([{"date": d.date(), "ticker": "A", "open": 1.0, "close": 1.0, "volume": 1.0} for d in dates])
    sc = Scenario("short", "Short", date(2019, 6, 1), date(2019, 6, 3))
    out = run_scenario(
        frame, np.zeros((frame.height, 1), dtype=np.float32), np.zeros(frame.height), sc, {}, {}, log=lambda _m: None
    )
    assert out is None


# ---------------------------------------------------------------- random control
def test_random_control_draws_are_reproducible_and_varied() -> None:
    df, _ = _window(30)
    sim = yaml.safe_load((ROOT / "configs" / "simulation.yaml").read_text())
    cfg = ArenaConfig(top_k=1, rebalance_every=5)
    a = random_control_draws(df, "sc", sim, cfg, n_draws=8)
    b = random_control_draws(df, "sc", sim, cfg, n_draws=8)
    assert list(a.columns) == ["scenario_id", "draw", "total_return", "sharpe", "max_drawdown"]
    assert a["total_return"].tolist() == b["total_return"].tolist()  # same seeds, same draws
    assert a["total_return"].nunique() > 1  # different draws pick different stocks
    other = random_control_draws(df, "other_scenario", sim, cfg, n_draws=8)
    assert other["total_return"].tolist() != a["total_return"].tolist()  # seeds depend on the scenario


def test_write_random_draws_replaces_only_that_scenario(tmp_path: Path) -> None:
    def draws(sid: str, value: float) -> pd.DataFrame:
        return pd.DataFrame(
            {"scenario_id": sid, "draw": range(3), "total_return": value, "sharpe": 0.0, "max_drawdown": -0.1}
        )

    write_random_draws(tmp_path, draws("s1", 0.1))
    write_random_draws(tmp_path, draws("s2", 0.2))
    write_random_draws(tmp_path, draws("s1", 0.3))
    out = pd.read_parquet(tmp_path / "random_draws.parquet")
    assert len(out) == 6
    assert set(out.loc[out["scenario_id"] == "s1", "total_return"]) == {0.3}
    assert set(out.loc[out["scenario_id"] == "s2", "total_return"]) == {0.2}
