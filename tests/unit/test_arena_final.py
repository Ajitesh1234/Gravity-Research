"""Tests for the final-test runner pieces (ensembling, draw bookkeeping, model recipes) and the committed v2 results."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pytest

from arena.core import DEFAULT_EMBARGO_DAYS, load_results, run_table, validate_results
from arena.final_test import (
    FINAL_MODELS,
    append_draws,
    ensemble_rank_average,
    fit_predict_recipe,
    select_feature_cols,
)

RESULTS_V2 = Path(__file__).resolve().parents[2] / "results_v2"


def test_ensemble_rank_average_is_per_date_and_scale_free() -> None:
    dates = np.array(["2020-01-01"] * 3 + ["2020-01-02"] * 3, dtype="datetime64[D]")
    a = np.array([0.1, 0.5, 0.9, 10.0, 20.0, 30.0])  # different units, same ordering
    b = np.array([1.0, 2.0, 3.0, 300.0, 200.0, 100.0])  # second day is reversed
    out = ensemble_rank_average({"a": a, "b": b}, dates)
    assert out[:3].tolist() == pytest.approx([1 / 3, 2 / 3, 1.0])
    assert out[3:].tolist() == pytest.approx([(1 / 3 + 1.0) / 2, 2 / 3, (1.0 + 1 / 3) / 2])


def test_append_draws_dedupes_by_scenario_and_draw(tmp_path: Path) -> None:
    def draws(ids: range, value: float) -> pd.DataFrame:
        return pd.DataFrame(
            {"scenario_id": "s", "draw": list(ids), "total_return": value, "sharpe": 0.0, "max_drawdown": -0.1}
        )

    append_draws(tmp_path, draws(range(0, 3), 0.1))
    n = append_draws(tmp_path, draws(range(2, 5), 0.2))  # draw 2 is replaced, 3 and 4 are new
    stored = pd.read_parquet(tmp_path / "random_draws.parquet")
    assert n == 5 and stored["draw"].tolist() == [0, 1, 2, 3, 4]
    assert stored.loc[stored["draw"] == 2, "total_return"].item() == 0.2


def test_feature_selection_refuses_label_columns() -> None:
    clean = pl.DataFrame({"date": [1], "ticker": ["A"], "close": [1.0], "rsi": [50.0], "x_mom": [0.2], "obv": [5.0]})
    assert select_feature_cols(clean) == ["rsi"]  # price columns, x_ extras and start-dependent columns are excluded
    leaky = clean.with_columns(pl.lit(1.0).alias("label"))
    with pytest.raises(AssertionError):  # a label-derived column must stop the run, not slip in quietly
        select_feature_cols(leaky)


@pytest.mark.parametrize("kind", ["rank", "binary"])
def test_fit_predict_recipe_shapes(kind: str) -> None:
    pytest.importorskip("lightgbm")
    pytest.importorskip("xgboost")
    pytest.importorskip("catboost")
    rng = np.random.default_rng(0)
    n = 3000
    x = rng.normal(size=(n, 6)).astype(np.float32)
    dates = np.repeat(np.arange("2010-01-01", "2012-01-01", dtype="datetime64[D]")[:300], 10)
    y = (x[:, 0] + rng.normal(size=n) > 0).astype(int) if kind == "binary" else rng.random(n)
    out = fit_predict_recipe(x, y, dates, x[:50], kind, fast=True)
    assert set(out) == {"lgbm", "catboost", "xgboost"}
    assert all(v.shape == (50,) and np.isfinite(v).all() for v in out.values())


def test_final_models_flag_benchmarks() -> None:
    assert {m for m, i in FINAL_MODELS.items() if i.is_benchmark} == {"buy_hold", "random_top_k"}


@pytest.mark.skipif(not (RESULTS_V2 / "returns.parquet").exists(), reason="no committed results_v2 folder")
def test_committed_final_results_are_valid_honest_and_complete() -> None:
    res = load_results(RESULTS_V2)
    validate_results(res)
    assert len(res.scenarios) == 11 and all(s.start.year >= 2015 for s in res.scenarios)
    assert res.random_draws is not None and (res.random_draws.groupby("scenario_id").size() == 200).all()
    for sc in res.scenarios:
        ids = sorted(set(res.returns.loc[res.returns["scenario_id"] == sc.id, "model_id"]))
        table = run_table(res, sc, ids, DEFAULT_EMBARGO_DAYS)
        assert not (table["_status_key"] == "in_sample").any(), sc.id
