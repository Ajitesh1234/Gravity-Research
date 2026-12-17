"""Tests for the Model Arena core logic (no UI)."""

from __future__ import annotations

import json
import math
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from arena.core import (
    classify_run,
    compute_metrics,
    drawdown_curve,
    equity_curve,
    load_results,
    metrics_table,
    run_table,
    validate_results,
    wide_returns,
)
from arena.sample_data import make_sample_results


def test_constant_returns_metrics() -> None:
    r = pd.Series([0.01] * 10)
    m = compute_metrics(r)
    assert m["total_return"] == pytest.approx(1.01**10 - 1)
    assert m["max_drawdown"] == 0.0
    assert m["hit_rate"] == 1.0
    assert math.isnan(m["sharpe"])  # zero volatility: undefined, not infinity


def test_drawdown_known_values() -> None:
    r = pd.Series([0.10, -0.10])
    assert equity_curve(r).tolist() == pytest.approx([1.1, 0.99])
    assert compute_metrics(r)["max_drawdown"] == pytest.approx(-0.10)
    assert drawdown_curve(r).iloc[0] == 0.0


def test_empty_returns_are_nan_not_crash() -> None:
    m = compute_metrics(pd.Series([], dtype=float))
    assert math.isnan(m["total_return"])
    assert m["n_days"] == 0.0


def test_cvar_is_mean_of_worst_tail() -> None:
    r = pd.Series(np.linspace(-0.05, 0.05, 101))
    m = compute_metrics(r)
    assert m["cvar_95"] < -0.04


def test_classify_run_embargo() -> None:
    start = date(2020, 2, 19)
    assert classify_run(date(2019, 12, 31), start) == "out_of_sample"
    assert classify_run(date(2020, 2, 1), start) == "in_sample"  # inside the 30-day embargo
    assert classify_run(date(2021, 1, 1), start) == "in_sample"  # trained after the scenario
    assert classify_run(None, start) == "in_sample"  # unknown training date is never trusted
    assert classify_run(None, start, is_benchmark=True) == "benchmark"
    assert classify_run(date(2020, 2, 1), start, embargo_days=0) == "out_of_sample"


def test_sample_results_are_valid_and_labelled() -> None:
    res = make_sample_results()
    assert res.is_sample
    validate_results(res)
    assert {s.kind for s in res.scenarios} >= {"historical", "calm"}


def test_sample_data_shows_both_badges() -> None:
    res = make_sample_results()
    statuses = set()
    for sc in res.scenarios:
        table = run_table(res, sc, ["lgbm", "buy_hold"], 30)
        statuses |= set(table["_status_key"])
    assert {"out_of_sample", "in_sample", "benchmark"} <= statuses


def test_wide_returns_and_metrics_table_shapes() -> None:
    res = make_sample_results()
    wide = wide_returns(res, "covid_2020", ["lgbm", "ensemble"])
    assert list(wide.columns) == ["lgbm", "ensemble"]
    table = metrics_table(wide)
    assert list(table.index) == ["lgbm", "ensemble"]
    assert wide_returns(res, "covid_2020", ["no_such_model"]).empty


def test_validation_catches_bad_data() -> None:
    res = make_sample_results()
    res.returns.loc[0, "ret"] = float("nan")
    with pytest.raises(ValueError, match="NaN"):
        validate_results(res)

    res = make_sample_results()
    res.returns = pd.concat([res.returns, res.returns.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate"):
        validate_results(res)

    res = make_sample_results()
    res.returns.loc[0, "model_id"] = "ghost"
    with pytest.raises(ValueError, match="unknown models"):
        validate_results(res)


def test_load_results_falls_back_to_sample(tmp_path: Path) -> None:
    assert load_results(tmp_path / "does_not_exist").is_sample


def test_load_results_roundtrip(tmp_path: Path) -> None:
    sample = make_sample_results()
    (tmp_path / "scenarios.json").write_text(
        json.dumps(
            [
                {"id": s.id, "name": s.name, "start": s.start.isoformat(), "end": s.end.isoformat(), "kind": s.kind}
                for s in sample.scenarios
            ]
        )
    )
    (tmp_path / "models.json").write_text(
        json.dumps(
            [
                {"id": m.id, "name": m.name, "family": m.family, "is_benchmark": m.is_benchmark}
                for m in sample.models.values()
            ]
        )
    )
    (tmp_path / "runs.json").write_text(sample.runs.to_json(orient="records"))
    sample.returns.to_parquet(tmp_path / "returns.parquet")
    loaded = load_results(tmp_path)
    assert not loaded.is_sample
    assert len(loaded.returns) == len(sample.returns)
    assert {s.id for s in loaded.scenarios} == {s.id for s in sample.scenarios}
