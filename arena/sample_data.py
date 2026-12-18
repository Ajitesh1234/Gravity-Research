"""Synthetic SAMPLE results so the app runs out of the box. These numbers are NOT real."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from arena.core import ModelInfo, Results, Scenario

# (id, name, start, end, kind, market drift per day, market vol per day)
_SCENARIOS = [
    ("covid_2020", "COVID crash (sample)", date(2020, 2, 19), date(2020, 5, 29), "historical", -0.0010, 0.030),
    ("bear_2022", "2022 bear market (sample)", date(2022, 1, 3), date(2022, 10, 14), "historical", -0.0006, 0.015),
    ("q4_2018", "Q4 2018 selloff (sample)", date(2018, 10, 1), date(2018, 12, 31), "historical", -0.0010, 0.014),
    ("calm_2017", "Calm 2017 (sample)", date(2017, 1, 3), date(2017, 12, 29), "calm", 0.0007, 0.005),
]

# (id, name, family, exposure to the market, daily skill)
_MODELS = [
    ("ensemble", "Ensemble (sample)", "ensemble", 0.40, 0.00030),
    ("lgbm", "LightGBM (sample)", "tree", 0.35, 0.00020),
    ("catboost", "CatBoost (sample)", "tree", 0.30, 0.00015),
    ("xgboost", "XGBoost (sample)", "tree", 0.35, 0.00018),
    ("mlp", "Torch MLP (sample)", "neural", 0.25, 0.00010),
]
_BENCHMARK = ("buy_hold", "Buy & hold (sample)", "benchmark")


def make_sample_results(seed: int = 7) -> Results:
    rng = np.random.default_rng(seed)
    scenarios: list[Scenario] = []
    runs: list[dict[str, object]] = []
    frames: list[pd.DataFrame] = []

    for sid, name, start, end, kind, mu, sigma in _SCENARIOS:
        scenarios.append(
            Scenario(sid, name, start, end, kind, "Synthetic demo data: numbers are random, not real results.")
        )
        dates = pd.bdate_range(start, end)
        market = rng.normal(mu, sigma, len(dates))
        # The calm-2017 scenario deliberately uses models trained AFTER it, to show the "in-sample" badge.
        train_end = date(2019, 6, 30) if sid == "calm_2017" else date(start.year - 1, 6, 30)

        series = {_BENCHMARK[0]: market}
        for mid, _, _, expo, skill in _MODELS:
            series[mid] = expo * market + skill + rng.normal(0, 0.004, len(dates))
        for mid, ret in series.items():
            frames.append(pd.DataFrame({"scenario_id": sid, "model_id": mid, "date": dates, "ret": ret}))
            is_bench = mid == _BENCHMARK[0]
            runs.append(
                {
                    "scenario_id": sid,
                    "model_id": mid,
                    "train_end": None if is_bench else train_end.isoformat(),
                    "data_tier": "A",
                    "data_version": "sample-v0",
                }
            )

    draw_rows = []
    for sc in scenarios:
        mkt = next(f for f in frames if f["scenario_id"].iloc[0] == sc.id and f["model_id"].iloc[0] == _BENCHMARK[0])
        base = float((1 + mkt["ret"]).prod() - 1)
        for i, tr in enumerate(rng.normal(base - 0.03, 0.05, 50)):
            draw_rows.append(
                {"scenario_id": sc.id, "draw": i, "total_return": float(tr), "sharpe": 0.0, "max_drawdown": -0.1}
            )

    models = {mid: ModelInfo(mid, name, family) for mid, name, family, _, _ in _MODELS}
    models[_BENCHMARK[0]] = ModelInfo(_BENCHMARK[0], _BENCHMARK[1], _BENCHMARK[2], is_benchmark=True)
    return Results(
        scenarios=scenarios,
        models=models,
        runs=pd.DataFrame(runs),
        returns=pd.concat(frames, ignore_index=True),
        is_sample=True,
        random_draws=pd.DataFrame(draw_rows),
    )
