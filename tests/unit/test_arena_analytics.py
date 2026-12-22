"""Tests for the institutional analytics: style factors, attribution, quintile table and risk report."""

from __future__ import annotations

import json
import math
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pytest

from arena.analytics import FACTOR_NAMES, attribution, quintile_table, risk_report, style_factors

ROOT = Path(__file__).resolve().parents[1].parent
APP = ROOT / "arena" / "app.py"


def _panel(rates: dict[str, float], n: int = 330, seed: int = 0, noise: float = 0.0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=n)
    rows = []
    for t, r in rates.items():
        px = 100.0
        for d in dates:
            px *= 1 + r + noise * rng.normal()
            rows.append({"date": d.date(), "ticker": t, "close": px, "in_sp500": True})
    return pl.DataFrame(rows)


# ---------------------------------------------------------------- style factors
def test_style_factors_market_is_the_equal_weight_mean_and_signs_follow_persistence() -> None:
    rates = {f"T{i:02d}": (i - 10) * 0.0005 for i in range(20)}  # steady winners and losers: momentum persists
    f = style_factors(_panel(rates, noise=0.003, seed=1))
    assert list(f.columns) == list(FACTOR_NAMES)
    assert f.index.is_monotonic_increasing
    ready = f.dropna()  # the first year has no 12-month history yet
    assert len(ready) > 30
    assert abs(ready["MKT"].mean() - np.mean(list(rates.values()))) < 0.0006  # equal-weight mean drift
    assert ready["MOM"].mean() > 0  # winners keep winning
    assert ready["REV"].mean() < 0  # buying last month's losers loses when trends persist


def test_style_factors_never_use_future_prices() -> None:
    """Cutting the history short must not change any factor value that was already known."""
    rates = {f"T{i:02d}": (i - 10) * 0.0003 for i in range(20)}
    bars = _panel(rates, n=300, noise=0.01, seed=2)
    cut = bars["date"].unique().sort()[280]
    full = style_factors(bars)
    short = style_factors(bars.filter(pl.col("date") <= cut))
    common = short.index
    assert len(common) > 200
    np.testing.assert_allclose(full.loc[common].to_numpy(), short.to_numpy(), equal_nan=True, rtol=1e-9, atol=1e-12)


# ---------------------------------------------------------------- attribution
def test_attribution_recovers_known_loadings_and_alpha() -> None:
    rng = np.random.default_rng(1)
    n = 1500
    x = rng.normal(0, 0.01, (n, 4))
    y = 0.0004 + 0.8 * x[:, 0] + 0.3 * x[:, 1] - 0.2 * x[:, 3] + rng.normal(0, 0.002, n)
    a = attribution(y, x, n_boot=400, seed=3)
    b = {k: v["beta"] for k, v in a["betas"].items()}
    assert b["MKT"] == pytest.approx(0.8, abs=0.05) and b["MOM"] == pytest.approx(0.3, abs=0.05)
    assert b["REV"] == pytest.approx(0.0, abs=0.05) and b["LOWVOL"] == pytest.approx(-0.2, abs=0.05)
    assert a["alpha_per_year"] == pytest.approx(0.0004 * 252, abs=0.03)
    assert a["betas"]["MKT"]["low"] < 0.8 < a["betas"]["MKT"]["high"]
    assert a["alpha_p"] < 0.05  # a real daily alpha of 4 bps over 1500 days is detected
    assert a["r2"] > 0.9 and a["n_days"] == n


def test_attribution_finds_no_alpha_when_there_is_none() -> None:
    rng = np.random.default_rng(2)
    x = rng.normal(0, 0.01, (800, 4))
    y = 1.0 * x[:, 0] + rng.normal(0, 0.004, 800)
    a = attribution(y, x, n_boot=400, seed=4)
    assert a["alpha_low"] < 0 < a["alpha_high"] and a["alpha_p"] > 0.05


# ---------------------------------------------------------------- quintiles
def _preds(skill: float, n_dates: int = 120, n_stocks: int = 60, seed: int = 0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for d in pd.bdate_range("2020-01-01", periods=n_dates):
        score = rng.normal(size=n_stocks)
        ret = skill * score + rng.normal(0, 0.05, n_stocks)
        rows += [
            {"date": d.date(), "ticker": f"T{i}", "pred": float(score[i]), "fwd_ex": float(ret[i] - ret.mean())}
            for i in range(n_stocks)
        ]
    return pl.DataFrame(rows)


def test_quintile_table_shows_a_rising_pattern_only_for_a_real_signal() -> None:
    good = quintile_table(_preds(skill=0.02), "pred")
    assert good["monotone_steps"] == 4 and good["spread"]["mean"] > 0.02 and good["spread"]["p_value"] < 0.01
    assert good["quintile_means"][0] < 0 < good["quintile_means"][-1]
    flat = quintile_table(_preds(skill=0.0, seed=5), "pred")
    assert abs(flat["spread"]["mean"]) < 0.02 and flat["spread"]["p_value"] > 0.02
    assert good["n_dates"] == 120


# ---------------------------------------------------------------- risk report
def test_risk_report_known_values() -> None:
    rng = np.random.default_rng(0)
    bench = pd.Series(rng.normal(0.0004, 0.01, 1000), index=pd.bdate_range("2020-01-01", periods=1000))
    levered = bench * 1.5
    r = risk_report(levered, bench)
    assert (
        r["beta"] == pytest.approx(1.5)
        and r["up_capture"] == pytest.approx(1.5)
        and r["down_capture"] == pytest.approx(1.5)
    )
    assert r["ann_vol"] == pytest.approx(1.5 * bench.std() * math.sqrt(252), rel=1e-6)
    assert r["max_drawdown"] < 0 and r["tracking_error"] > 0
    same = risk_report(bench, bench)
    assert (
        same["beta"] == pytest.approx(1.0)
        and same["tracking_error"] == pytest.approx(0.0, abs=1e-12)
        and math.isnan(same["info_ratio"])
    )


# ---------------------------------------------------------------- the page and the committed report
def _tiny_report() -> dict:
    nm = {"a": "Model A", "random_top_k": "Random", "buy_hold": "Equal weight"}
    betas = {k: {"beta": 1.0, "low": 0.9, "high": 1.1} for k in FACTOR_NAMES}
    att = {
        "alpha_per_year": 0.02,
        "alpha_low": -0.03,
        "alpha_high": 0.07,
        "alpha_p": 0.2,
        "r2": 0.9,
        "n_days": 100,
        "betas": betas,
    }
    risk = {
        "beta": 1.2,
        "ann_vol": 0.3,
        "downside_dev": 0.2,
        "max_drawdown": -0.5,
        "cvar_95": -0.04,
        "tracking_error": 0.1,
        "info_ratio": 0.2,
        "up_capture": 1.2,
        "down_capture": 1.2,
        "n_days": 100.0,
    }
    cost = {
        f"{k}_{s}": 0.01 for k in ("gross", "nocomm", "net") for s in ("excess_per_year", "excess_low", "excess_high")
    }
    return {
        "names": nm,
        "quintiles": {
            "a": {
                "quintile_means": [-0.01, -0.005, 0.0, 0.004, 0.01],
                "spread": {"mean": 0.02, "low": 0.0, "high": 0.04, "p_value": 0.03, "n": 50.0},
                "n_dates": 50,
                "monotone_steps": 4,
            }
        },
        "costs": {"a": cost},
        "attribution": {"a": att, "random_top_k": att},
        "risk": {"a": risk, "random_top_k": risk, "buy_hold": risk},
    }


def test_institutional_page_renders_from_a_report_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    (tmp_path / "analytics.json").write_text(json.dumps(_tiny_report()))
    monkeypatch.setenv("ARENA_RESULTS_DIR", str(tmp_path))
    at = AppTest.from_file(str(APP), default_timeout=90).run()
    at.sidebar.radio[0].set_value("Institutional report").run()
    assert not at.exception and len(at.dataframe) == 4


def test_institutional_page_without_a_report_says_so(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("ARENA_RESULTS_DIR", str(tmp_path))
    at = AppTest.from_file(str(APP), default_timeout=90).run()
    at.sidebar.radio[0].set_value("Institutional report").run()
    assert not at.exception and any("no institutional report" in i.value for i in at.info)


@pytest.mark.skipif(not (ROOT / "results_v2" / "analytics.json").exists(), reason="no committed analytics report")
def test_committed_report_is_complete_and_finite() -> None:
    r = json.loads((ROOT / "results_v2" / "analytics.json").read_text())
    models = ["v2_lgbm", "v2_catboost", "v2_xgboost", "v2_ensemble", "v1_ensemble"]
    assert set(r["quintiles"]) == set(models) and set(r["costs"]) == set(models)
    for m in models:
        assert len(r["quintiles"][m]["quintile_means"]) == 5
        assert all(math.isfinite(v) for v in r["costs"][m].values())
        assert set(r["attribution"][m]["betas"]) == set(FACTOR_NAMES)
        c = r["costs"][m]
        assert (
            c["gross_excess_per_year"] >= c["nocomm_excess_per_year"] >= c["net_excess_per_year"]
        )  # costs can only hurt
    assert date(2015, 1, 1) <= date(2026, 1, 1)
