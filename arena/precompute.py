"""Precompute Model Arena results: point-in-time model replays of market scenarios.

For every scenario a SEPARATE set of models is trained using only data that ended before the scenario
started (minus an embargo and the 20-day label horizon). That is what makes the replay honest.

Each model is then used the same way: every `rebalance_every` trading days, hold the `top_k` stocks with the
highest predicted probability (equal weight, long only), traded at the next open with realistic costs.
Two benchmarks are always included: equal-weight buy & hold, and a RANDOM top-k picker (a luck control).
"""

from __future__ import annotations

import copy
import json
import zlib
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

from arena.core import ModelInfo, Scenario

MODEL_IDS = ("lgbm", "catboost", "xgboost")
MODEL_INFO: dict[str, ModelInfo] = {
    "lgbm": ModelInfo("lgbm", "LightGBM", "tree"),
    "catboost": ModelInfo("catboost", "CatBoost", "tree"),
    "xgboost": ModelInfo("xgboost", "XGBoost", "tree"),
    "ensemble": ModelInfo("ensemble", "Ensemble (average of 3)", "ensemble"),
    "buy_hold": ModelInfo("buy_hold", "Buy & hold (equal weight)", "benchmark", is_benchmark=True),
    "random_top_k": ModelInfo("random_top_k", "Random picks (luck control)", "benchmark", is_benchmark=True),
}

# Scenarios that fit inside US data starting in 2010 AND leave >= ~3 years of earlier training data.
# (2011-2013 events are deliberately left out: not enough earlier history to train honestly.)
DEFAULT_SCENARIOS: list[Scenario] = [
    Scenario("china_2015", "2015-16 China / oil selloff", date(2015, 8, 17), date(2016, 2, 11), "historical"),
    Scenario("calm_2017", "Calm 2017 (control)", date(2017, 1, 3), date(2017, 12, 29), "calm"),
    Scenario("volmageddon_2018", "Feb 2018 volatility spike", date(2018, 1, 26), date(2018, 4, 30), "historical"),
    Scenario("q4_2018", "Q4 2018 selloff", date(2018, 10, 1), date(2018, 12, 31), "historical"),
    Scenario("covid_2020", "COVID crash and rebound", date(2020, 2, 19), date(2020, 6, 30), "historical"),
    Scenario("bull_2021", "2021 bull market (control)", date(2021, 1, 4), date(2021, 12, 31), "calm"),
    Scenario("bear_2022", "2022 bear market", date(2022, 1, 3), date(2022, 10, 14), "historical"),
    Scenario("svb_2023", "March 2023 regional bank stress", date(2023, 3, 8), date(2023, 5, 31), "historical"),
    Scenario("ai_rally_2024", "AI rally (control)", date(2023, 11, 1), date(2024, 6, 28), "calm"),
    Scenario("yen_carry_2024", "Aug 2024 yen-carry unwind", date(2024, 7, 16), date(2024, 9, 30), "historical"),
    Scenario("tariffs_2025", "2025 tariff shock", date(2025, 2, 19), date(2025, 6, 30), "historical"),
]


@dataclass(frozen=True)
class ArenaConfig:
    embargo_days: int = 30  # calendar days between end of training and scenario start
    horizon: int = 20  # label horizon in trading days (max_holding_days)
    top_k: int = 10
    rebalance_every: int = 5  # trading days
    min_train_days: int = 750  # about 3 years of trading dates before the cutoff


# ----------------------------------------------------------------------------------------------
# Honest training cutoff
# ----------------------------------------------------------------------------------------------
def training_cutoff(dates: np.ndarray, scenario_start: date, cfg: ArenaConfig) -> np.datetime64 | None:
    """Last date whose 20-day label still ends before (scenario_start - embargo). None if too little history."""
    unique = np.unique(dates.astype("datetime64[D]"))
    target = np.datetime64(scenario_start - timedelta(days=cfg.embargo_days), "D")
    last_allowed = int(np.searchsorted(unique, target, side="right")) - 1
    cut_idx = last_allowed - cfg.horizon
    if cut_idx + 1 < cfg.min_train_days:
        return None
    return unique[cut_idx]  # type: ignore[no-any-return]


def inner_split(dates: np.ndarray, frac: float = 0.85, purge_dates: int = 20) -> tuple[np.ndarray, np.ndarray]:
    """Date-based train / early-stopping split with a purge gap (row positions into `dates`)."""
    unique = np.unique(dates)
    cut = unique[int(len(unique) * frac)]
    es0 = unique[min(int(len(unique) * frac) + purge_dates, len(unique) - 1)]
    return np.flatnonzero(dates < cut), np.flatnonzero(dates >= es0)


# ----------------------------------------------------------------------------------------------
# Signals and backtests
# ----------------------------------------------------------------------------------------------
def rebalance_signals(window: pl.DataFrame, probs: np.ndarray, top_k: int, every: int) -> pl.DataFrame:
    """+1 for the top_k highest scores and -1 (exit) for the rest, on every `every`-th trading day only.

    `window` has columns date, ticker (sorted by date, ticker) and `probs` is aligned to its rows.
    Between rebalance dates no signal is issued, so the engine simply holds positions.
    """
    w = window.select("date", "ticker").with_columns(pl.Series("p", np.asarray(probs, dtype=float)))
    w = w.with_columns(pl.col("p").rank("ordinal", descending=True).over("date").alias("rk"))
    rebal = w["date"].unique().sort().gather_every(every)
    return w.filter(pl.col("date").is_in(rebal.implode())).select(
        "date",
        "ticker",
        pl.when(pl.col("rk") <= top_k).then(1.0).otherwise(-1.0).alias("signal"),
    )


def portfolio_returns(
    window: pl.DataFrame, signals: pl.DataFrame, sim_cfg: dict[str, Any], cfg: ArenaConfig
) -> pd.Series:
    """Daily portfolio return (fraction of capital) from the strictly causal next-open engine."""
    from simulation.engine import run_backtest

    conf = copy.deepcopy(sim_cfg)
    risk = conf.setdefault("risk", {})
    risk["max_position_pct"] = 1.0 / cfg.top_k
    risk["max_gross_exposure"] = 1.0
    prices = window.select("date", "ticker", "open", "close", "volume")
    port = run_backtest(prices, signals, conf, asset_class="us_equity", use_hysteresis=False, use_vol_kelly=False)
    return port.returns().sum(axis=1)


def buy_hold_returns(window: pl.DataFrame) -> pd.Series:
    close = window.pivot(on="ticker", index="date", values="close").sort("date")
    idx = pd.to_datetime(close["date"].to_list())
    wide = pd.DataFrame(close.drop("date").to_numpy(), index=idx).ffill()
    ret = wide.pct_change().mean(axis=1)
    ret.iloc[0] = 0.0
    return ret.fillna(0.0)


def _seed(text: str) -> int:
    return zlib.crc32(text.encode("utf-8"))


# ----------------------------------------------------------------------------------------------
# Model training (point in time)
# ----------------------------------------------------------------------------------------------
def default_model_params(train_cfg: dict[str, Any], fast: bool = False) -> dict[str, dict[str, Any]]:
    n = 60 if fast else 1000
    lgbm = {
        "learning_rate": 0.05,
        "max_depth": 3,
        "num_leaves": 22,
        "subsample": 0.72,
        "colsample_bytree": 0.80,
        "reg_lambda": 4.35,
        "n_estimators": n,
        "verbose": -1,
        "n_jobs": -1,
    }
    cat = {**train_cfg["models"]["catboost"], "iterations": 60 if fast else 800, "task_type": "CPU", "verbose": 0}
    xgb = {**train_cfg["models"]["xgboost"], "n_estimators": 60 if fast else 800}
    return {"lgbm": lgbm, "catboost": cat, "xgboost": xgb}


def fit_predict(
    X_train: np.ndarray,
    y_train: np.ndarray,
    dates_train: np.ndarray,
    X_window: np.ndarray,
    params: dict[str, dict[str, Any]],
) -> dict[str, np.ndarray]:
    """Train the three model families on the training slice and score the window rows."""
    from sklearn.preprocessing import StandardScaler

    from models.zoo import CatBoostModel, LGBMModel, XGBoostModel

    scaler = StandardScaler()
    xs = scaler.fit_transform(X_train).astype(np.float32)
    xw = scaler.transform(X_window).astype(np.float32)
    tr, va = inner_split(dates_train)
    makers: dict[str, Callable[[dict[str, Any]], Any]] = {
        "lgbm": LGBMModel,
        "catboost": CatBoostModel,
        "xgboost": XGBoostModel,
    }
    out: dict[str, np.ndarray] = {}
    for mid, maker in makers.items():
        model = maker(dict(params[mid])).fit(xs[tr], y_train[tr], eval_set=[(xs[va], y_train[va])])
        out[mid] = np.asarray(model.predict_proba(xw)[:, 1], dtype=float)
    return out


@dataclass
class ScenarioOutput:
    returns: pd.DataFrame  # scenario_id, model_id, date, ret
    runs: list[dict[str, Any]]
    train_end: date
    n_train_rows: int


def run_scenario(
    frame: pl.DataFrame,
    X_all: np.ndarray,
    labels: np.ndarray,
    scenario: Scenario,
    sim_cfg: dict[str, Any],
    train_cfg: dict[str, Any],
    cfg: ArenaConfig = ArenaConfig(),
    data_version: str = "",
    fast: bool = False,
    log: Callable[[str], None] = print,
) -> ScenarioOutput | None:
    """Replay one scenario. `frame` is sorted by (date, ticker); X_all and labels are aligned to its rows."""
    dates = frame["date"].to_numpy().astype("datetime64[D]")
    cutoff = training_cutoff(dates, scenario.start, cfg)
    if cutoff is None:
        log(f"[{scenario.id}] skipped: not enough earlier history to train honestly")
        return None

    has_label = ~np.isnan(labels)
    train_mask = (dates <= cutoff) & has_label
    win_mask = (dates >= np.datetime64(scenario.start, "D")) & (dates <= np.datetime64(scenario.end, "D"))
    if not win_mask.any():
        log(f"[{scenario.id}] skipped: no data in the scenario window")
        return None

    window = frame.filter(pl.Series(win_mask)).select("date", "ticker", "open", "close", "volume")
    log(
        f"[{scenario.id}] train rows={int(train_mask.sum()):,} (up to {cutoff}), window days={window['date'].n_unique()}"
    )

    probs = fit_predict(
        X_all[train_mask],
        labels[train_mask].astype(int),
        dates[train_mask],
        X_all[win_mask],
        default_model_params(train_cfg, fast),
    )
    probs["ensemble"] = np.mean([probs[m] for m in MODEL_IDS], axis=0)
    rng = np.random.default_rng(_seed(scenario.id))
    probs["random_top_k"] = rng.random(window.height)

    series: dict[str, pd.Series] = {}
    for mid, p in probs.items():
        sig = rebalance_signals(window, p, cfg.top_k, cfg.rebalance_every)
        series[mid] = portfolio_returns(window, sig, sim_cfg, cfg)
    series["buy_hold"] = buy_hold_returns(window)

    frames = []
    runs: list[dict[str, Any]] = []
    train_end = pd.Timestamp(cutoff).date()
    for mid, ser in series.items():
        ser = ser.astype(float).fillna(0.0)
        frames.append(
            pd.DataFrame(
                {"scenario_id": scenario.id, "model_id": mid, "date": pd.to_datetime(ser.index), "ret": ser.to_numpy()}
            )
        )
        is_bench = MODEL_INFO[mid].is_benchmark
        runs.append(
            {
                "scenario_id": scenario.id,
                "model_id": mid,
                "train_end": None if is_bench else train_end.isoformat(),
                "data_tier": "A",
                "data_version": data_version,
                "n_train_rows": 0 if is_bench else int(train_mask.sum()),
            }
        )
    return ScenarioOutput(pd.concat(frames, ignore_index=True), runs, train_end, int(train_mask.sum()))


def random_control_draws(
    window: pl.DataFrame,
    scenario_id: str,
    sim_cfg: dict[str, Any],
    cfg: ArenaConfig = ArenaConfig(),
    n_draws: int = 100,
) -> pd.DataFrame:
    """Total return / Sharpe / drawdown of `n_draws` RANDOM top-k pickers (same rule, same costs) for one scenario."""
    from arena.core import compute_metrics

    win = window.sort(["date", "ticker"])
    rows = []
    for i in range(n_draws):
        rng = np.random.default_rng(_seed(f"{scenario_id}:draw:{i}"))
        sig = rebalance_signals(win, rng.random(win.height), cfg.top_k, cfg.rebalance_every)
        m = compute_metrics(portfolio_returns(win, sig, sim_cfg, cfg))
        rows.append(
            {
                "scenario_id": scenario_id,
                "draw": i,
                "total_return": m["total_return"],
                "sharpe": m["sharpe"],
                "max_drawdown": m["max_drawdown"],
            }
        )
    return pd.DataFrame(rows)


def write_random_draws(out_dir: str | Path, new: pd.DataFrame) -> None:
    """Add/replace the random-control draws of the scenarios in `new` (keeps the other scenarios)."""
    path = Path(out_dir) / "random_draws.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        old = pd.read_parquet(path)
        new = pd.concat([old[~old["scenario_id"].isin(set(new["scenario_id"]))], new], ignore_index=True)
    new.to_parquet(path, index=False)


# ----------------------------------------------------------------------------------------------
# Output (merges with what is already in the folder, so interrupted runs can be resumed)
# ----------------------------------------------------------------------------------------------
def write_results(
    out_dir: str | Path,
    scenarios: list[Scenario],
    outputs: dict[str, ScenarioOutput],
    models: dict[str, ModelInfo] | None = None,
    notes: str | None = None,
) -> None:
    base = Path(out_dir)
    base.mkdir(parents=True, exist_ok=True)

    sc_path, rn_path, rt_path = base / "scenarios.json", base / "runs.json", base / "returns.parquet"
    old_scenarios: list[dict[str, Any]] = json.loads(sc_path.read_text("utf-8")) if sc_path.exists() else []
    old_runs: list[dict[str, Any]] = json.loads(rn_path.read_text("utf-8")) if rn_path.exists() else []
    old_returns = pd.read_parquet(rt_path) if rt_path.exists() else None

    new_ids = set(outputs)
    by_id = {s.id: s for s in scenarios}
    sc_rows = [s for s in old_scenarios if s["id"] not in new_ids] + [
        {
            "id": sid,
            "name": by_id[sid].name,
            "start": by_id[sid].start.isoformat(),
            "end": by_id[sid].end.isoformat(),
            "kind": by_id[sid].kind,
            "notes": notes
            or f"Models trained only on data up to {out.train_end} (point in time). US large caps, equal-weight top-10.",
        }
        for sid, out in outputs.items()
    ]
    order = {s.id: i for i, s in enumerate(scenarios)}
    sc_rows.sort(key=lambda r: order.get(r["id"], 999))
    runs = [r for r in old_runs if r["scenario_id"] not in new_ids] + [r for o in outputs.values() for r in o.runs]
    frames = [old_returns[~old_returns["scenario_id"].isin(new_ids)]] if old_returns is not None else []
    frames += [o.returns for o in outputs.values()]
    returns = pd.concat(frames, ignore_index=True)

    sc_path.write_text(json.dumps(sc_rows, indent=2), encoding="utf-8")
    rn_path.write_text(json.dumps(runs, indent=2), encoding="utf-8")
    returns.to_parquet(rt_path, index=False)
    model_rows = [
        {"id": m.id, "name": m.name, "family": m.family, "is_benchmark": m.is_benchmark}
        for m in (models or MODEL_INFO).values()
    ]
    (base / "models.json").write_text(json.dumps(model_rows, indent=2), encoding="utf-8")
