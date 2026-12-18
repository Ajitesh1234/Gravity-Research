"""Tests for the Model Arena statistics (bootstrap intervals, reality check, random-control percentiles)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from arena.core import validate_results
from arena.sample_data import make_sample_results
from arena.stats import (
    block_bootstrap_means,
    leaderboard,
    mean_excess_interval,
    percentile_below,
    pooled_returns,
    reality_check,
    scenario_comparison,
    sign_test_p,
)


def test_block_bootstrap_means_shape_seed_and_unbiased() -> None:
    x = np.random.default_rng(0).normal(0.001, 0.01, 123)  # 123 is not a multiple of the block length on purpose
    a = block_bootstrap_means(x, block=10, n_boot=3000, seed=1)
    b = block_bootstrap_means(x, block=10, n_boot=3000, seed=1)
    assert a.shape == (3000, 1)
    assert np.array_equal(a, b)  # same seed, same answer
    assert a.mean() == pytest.approx(x.mean(), abs=2e-4)


def test_block_one_is_plain_bootstrap_width() -> None:
    x = np.random.default_rng(1).normal(0, 0.01, 400)
    sd = block_bootstrap_means(x, block=1, n_boot=4000, seed=2)[:, 0].std()
    assert sd == pytest.approx(0.01 / math.sqrt(400), rel=0.15)


def test_interval_detects_real_drift_and_ignores_noise() -> None:
    rng = np.random.default_rng(3)
    good = mean_excess_interval(rng.normal(0.002, 0.01, 500), seed=1)
    assert good["low"] > 0 and good["p_value"] < 0.01
    bad = mean_excess_interval(rng.normal(-0.002, 0.01, 500), seed=1)
    assert bad["high"] < 0 and bad["p_value"] > 0.95
    noise = [mean_excess_interval(rng.normal(0, 0.01, 300), n_boot=400, seed=i)["p_value"] for i in range(120)]
    assert 0.0 < np.mean(np.array(noise) < 0.05) < 0.15  # false-alarm rate near the nominal 5%


def test_interval_with_too_little_data_is_nan() -> None:
    assert math.isnan(mean_excess_interval(np.array([0.01, 0.02]))["p_value"])


def test_reality_check_controls_for_trying_many_models() -> None:
    rng = np.random.default_rng(4)
    false_alarms = [reality_check(rng.normal(0, 0.01, (300, 8)), n_boot=300, seed=i)["p_value"] for i in range(100)]
    assert np.mean(np.array(false_alarms) < 0.05) < 0.15  # best-of-8 noise models is NOT declared skilful
    x = rng.normal(0, 0.01, (400, 8))
    x[:, 5] += 0.003  # one genuinely good model
    res = reality_check(x, n_boot=1000, seed=0)
    assert res["p_value"] < 0.05 and res["best"] == 5


def test_reality_check_small_sample_is_nan() -> None:
    assert math.isnan(reality_check(np.zeros((5, 3)))["p_value"])


def test_percentile_and_sign_test() -> None:
    draws = np.arange(100, dtype=float)
    assert percentile_below(50.5, draws) == 51.0
    assert percentile_below(-1, draws) == 0.0
    assert math.isnan(percentile_below(1.0, np.array([])))
    assert sign_test_p(11, 11) == pytest.approx(1 / 2048)
    assert sign_test_p(0, 11) == pytest.approx(1.0)
    assert sign_test_p(6, 11) == pytest.approx(0.5)  # 6 of 11 is exactly a median result


def test_scenario_comparison_and_leaderboard_on_sample_data() -> None:
    res = make_sample_results()
    validate_results(res)
    sc = res.scenarios[0]
    cmp_ = scenario_comparison(res, sc, ["lgbm", "ensemble", "buy_hold"], n_boot=300)
    assert list(cmp_["model"]) == ["LightGBM (sample)", "Ensemble (sample)"]  # benchmark is not compared with itself
    assert cmp_["beats_random_pct"].between(0, 100).all()
    assert (cmp_["low"] <= cmp_["high"]).all()

    table, rc = leaderboard(res, ["lgbm", "ensemble", "buy_hold"], n_boot=300)
    assert len(table) == 2 and (table["scenarios"] == len(res.scenarios)).all()
    assert 0.0 <= rc["p_value"] <= 1.0 and rc["best_model"]
    pooled = pooled_returns(res, ["lgbm", "buy_hold"])
    assert len(pooled) == sum(len(pd.bdate_range(s.start, s.end)) for s in res.scenarios)


def test_scenario_comparison_without_benchmark_returns_empty() -> None:
    res = make_sample_results()
    assert scenario_comparison(res, res.scenarios[0], ["no_such_model"]).empty
