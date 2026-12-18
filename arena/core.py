"""Pure (UI-free) logic for the Model Arena: loading results, metrics, and honesty badges.

The app only READS precomputed results (see docs/ARENA.md for the file format). Nothing here trains
or backtests, so it is fast, cheap to host and easy to test.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

TRADING_DAYS = 252
DEFAULT_EMBARGO_DAYS = 30
RETURN_COLUMNS = ("scenario_id", "model_id", "date", "ret")
RUN_COLUMNS = ("scenario_id", "model_id", "train_end", "data_tier", "data_version")
DRAW_COLUMNS = ("scenario_id", "draw", "total_return", "sharpe", "max_drawdown")

TestStatus = Literal["out_of_sample", "in_sample", "benchmark"]

STATUS_LABELS: dict[str, str] = {
    "out_of_sample": "Out-of-sample",
    "in_sample": "In-sample (inflated)",
    "benchmark": "Benchmark",
}


@dataclass(frozen=True)
class Scenario:
    id: str
    name: str
    start: date
    end: date
    kind: str = "historical"
    notes: str = ""


@dataclass(frozen=True)
class ModelInfo:
    id: str
    name: str
    family: str = ""
    is_benchmark: bool = False


@dataclass
class Results:
    scenarios: list[Scenario]
    models: dict[str, ModelInfo]
    runs: pd.DataFrame  # one row per (scenario, model): train_end, data_tier, data_version
    returns: pd.DataFrame  # long: scenario_id, model_id, date, ret (daily portfolio return)
    is_sample: bool = False
    random_draws: pd.DataFrame | None = None  # optional: scenario_id, draw, total_return, sharpe, max_drawdown


# ----------------------------------------------------------------------------------------------
# Honesty badge
# ----------------------------------------------------------------------------------------------
def classify_run(
    train_end: date | None,
    scenario_start: date,
    is_benchmark: bool = False,
    embargo_days: int = DEFAULT_EMBARGO_DAYS,
) -> TestStatus:
    """Out-of-sample only if the model finished training at least `embargo_days` before the scenario."""
    if is_benchmark:
        return "benchmark"
    if train_end is None:
        return "in_sample"
    return "out_of_sample" if train_end <= scenario_start - timedelta(days=embargo_days) else "in_sample"


# ----------------------------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------------------------
def equity_curve(returns: pd.Series) -> pd.Series:
    """Growth of 1 unit of capital."""
    return (1.0 + returns.fillna(0.0)).cumprod()


def drawdown_curve(returns: pd.Series) -> pd.Series:
    eq = equity_curve(returns)
    return eq / eq.cummax() - 1.0


def compute_metrics(returns: pd.Series, periods_per_year: int = TRADING_DAYS) -> dict[str, float]:
    """Plain performance metrics. Sharpe is measured against 0 (no risk-free rate)."""
    r = returns.dropna().astype(float)
    n = len(r)
    nan = float("nan")
    if n == 0:
        return {
            "total_return": nan,
            "ann_return": nan,
            "ann_vol": nan,
            "sharpe": nan,
            "max_drawdown": nan,
            "cvar_95": nan,
            "hit_rate": nan,
            "n_days": 0.0,
        }
    growth = float((1.0 + r).prod())
    total = growth - 1.0
    ann_return = growth ** (periods_per_year / n) - 1.0 if growth > 0 else -1.0
    std = float(r.std(ddof=1)) if n > 1 else 0.0
    ann_vol = std * math.sqrt(periods_per_year) if n > 1 else nan
    sharpe = float(r.mean()) / std * math.sqrt(periods_per_year) if std > 1e-12 else nan
    max_dd = float(drawdown_curve(r).min())
    cutoff = float(np.quantile(r.to_numpy(), 0.05))
    cvar = float(r[r <= cutoff].mean())
    return {
        "total_return": total,
        "ann_return": ann_return,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "max_drawdown": max_dd,
        "cvar_95": cvar,
        "hit_rate": float((r > 0).mean()),
        "n_days": float(n),
    }


def metrics_table(wide_returns: pd.DataFrame) -> pd.DataFrame:
    """One row per model column in a (date x model) frame of daily returns."""
    rows = {col: compute_metrics(wide_returns[col]) for col in wide_returns.columns}
    return pd.DataFrame(rows).T


# ----------------------------------------------------------------------------------------------
# Selecting data
# ----------------------------------------------------------------------------------------------
def wide_returns(results: Results, scenario_id: str, model_ids: list[str]) -> pd.DataFrame:
    """(date x model_id) daily returns for one scenario."""
    df = results.returns
    df = df[(df["scenario_id"] == scenario_id) & (df["model_id"].isin(model_ids))]
    if df.empty:
        return pd.DataFrame()
    wide = df.pivot(index="date", columns="model_id", values="ret").sort_index()
    return wide[[m for m in model_ids if m in wide.columns]]


def run_table(results: Results, scenario: Scenario, model_ids: list[str], embargo_days: int) -> pd.DataFrame:
    """Honesty table: for each model, was it out-of-sample for this scenario?"""
    runs = results.runs[results.runs["scenario_id"] == scenario.id].set_index("model_id")
    rows = []
    for mid in model_ids:
        info = results.models[mid]
        run = runs.loc[mid] if mid in runs.index else None
        train_end = None if run is None or pd.isna(run["train_end"]) else pd.Timestamp(run["train_end"]).date()
        status = classify_run(train_end, scenario.start, info.is_benchmark, embargo_days)
        rows.append(
            {
                "model": info.name,
                "status": STATUS_LABELS[status],
                "train_end": "" if train_end is None else train_end.isoformat(),
                "data_tier": "" if run is None else str(run["data_tier"]),
                "data_version": "" if run is None else str(run["data_version"]),
                "_status_key": status,
            }
        )
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------
# Loading and validation
# ----------------------------------------------------------------------------------------------
def validate_results(results: Results) -> None:
    """Raise ValueError with a clear message if the results files are inconsistent."""
    missing = [c for c in RETURN_COLUMNS if c not in results.returns.columns]
    if missing:
        raise ValueError(f"returns table is missing columns: {missing}")
    missing_runs = [c for c in RUN_COLUMNS if c not in results.runs.columns]
    if missing_runs:
        raise ValueError(f"runs table is missing columns: {missing_runs}")
    scenario_ids = {s.id for s in results.scenarios}
    if len(scenario_ids) != len(results.scenarios):
        raise ValueError("duplicate scenario ids")
    unknown_s = set(results.returns["scenario_id"]) - scenario_ids
    if unknown_s:
        raise ValueError(f"returns refer to unknown scenarios: {sorted(unknown_s)}")
    unknown_m = set(results.returns["model_id"]) - set(results.models)
    if unknown_m:
        raise ValueError(f"returns refer to unknown models: {sorted(unknown_m)}")
    if results.returns.duplicated(["scenario_id", "model_id", "date"]).any():
        raise ValueError("duplicate (scenario_id, model_id, date) rows in returns")
    if not np.isfinite(results.returns["ret"].to_numpy(dtype=float)).all():
        raise ValueError("returns contain NaN or infinite values")
    if results.random_draws is not None:
        draws = results.random_draws
        missing_d = [c for c in DRAW_COLUMNS if c not in draws.columns]
        if missing_d:
            raise ValueError(f"random_draws table is missing columns: {missing_d}")
        unknown_d = set(draws["scenario_id"]) - scenario_ids
        if unknown_d:
            raise ValueError(f"random_draws refer to unknown scenarios: {sorted(unknown_d)}")
        if not np.isfinite(draws["total_return"].to_numpy(dtype=float)).all():
            raise ValueError("random_draws contain NaN or infinite total returns")
    keys = set(zip(results.returns["scenario_id"], results.returns["model_id"], strict=True))
    run_keys = set(zip(results.runs["scenario_id"], results.runs["model_id"], strict=True))
    no_run = keys - run_keys
    if no_run:
        raise ValueError(f"returns without a matching run (train_end/data_version) row: {sorted(no_run)[:5]}")


def _parse_date(value: str) -> date:
    return date.fromisoformat(value)


def load_results(results_dir: str | Path) -> Results:
    """Load precomputed results. Falls back to clearly-labelled SAMPLE data if the folder has none."""
    base = Path(results_dir)
    needed = ["scenarios.json", "models.json", "runs.json", "returns.parquet"]
    if not all((base / f).exists() for f in needed):
        from arena.sample_data import make_sample_results

        return make_sample_results()

    scenarios = [
        Scenario(
            id=s["id"],
            name=s["name"],
            start=_parse_date(s["start"]),
            end=_parse_date(s["end"]),
            kind=s.get("kind", "historical"),
            notes=s.get("notes", ""),
        )
        for s in json.loads((base / "scenarios.json").read_text(encoding="utf-8"))
    ]
    models = {
        m["id"]: ModelInfo(
            id=m["id"], name=m["name"], family=m.get("family", ""), is_benchmark=bool(m.get("is_benchmark", False))
        )
        for m in json.loads((base / "models.json").read_text(encoding="utf-8"))
    }
    runs = pd.DataFrame(json.loads((base / "runs.json").read_text(encoding="utf-8")))
    returns = pd.read_parquet(base / "returns.parquet")
    returns["date"] = pd.to_datetime(returns["date"])
    draws_path = base / "random_draws.parquet"
    draws = pd.read_parquet(draws_path) if draws_path.exists() else None
    results = Results(
        scenarios=scenarios, models=models, runs=runs, returns=returns, is_sample=False, random_draws=draws
    )
    validate_results(results)
    return results
