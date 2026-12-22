"""Build results_v2/analytics.json: quintile spreads, cost sensitivity, style attribution and risk report.

    python -m arena.analytics_run --stage preds --data-dir data_long --work work_final [--only covid_2020]
    python -m arena.analytics_run --stage report --data-dir data_long --work work_final --out results_v2

`preds` retrains the frozen v1/v2 recipes per scenario (same code as final_test) and keeps the predictions;
`report` turns them, the saved daily returns and the style factors into the numbers shown in the app.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from arena.analytics import FACTOR_NAMES, attribution, quintile_table, risk_report, style_factors  # noqa: E402
from arena.core import compute_metrics, load_results  # noqa: E402
from arena.final_test import (  # noqa: E402
    BUFFER,
    EVERY_DATES,
    EXTRA_PREFIX,
    TOP_K,
    ensemble_rank_average,
    fit_predict_recipe,
)
from arena.lab import clean_bars, portfolio_signals  # noqa: E402
from arena.precompute import DEFAULT_SCENARIOS, ArenaConfig, portfolio_returns, training_cutoff  # noqa: E402
from arena.stats import mean_excess_interval  # noqa: E402

MODELS = ("v2_lgbm", "v2_catboost", "v2_xgboost", "v2_ensemble", "v1_ensemble")
TRADING_DAYS = 252


def predict_scenario(
    grid_frame: pl.DataFrame, feature_cols: list[str], all_dates: np.ndarray, scenario: Any, cfg: ArenaConfig
) -> pl.DataFrame | None:
    """The same training as final_test.run_final_scenario, but the predictions are kept."""
    cut = training_cutoff(all_dates, scenario.start, cfg)
    if cut is None:
        return None
    extras = [c for c in grid_frame.columns if c.startswith(EXTRA_PREFIX)]
    dts = grid_frame["date"].to_numpy().astype("datetime64[D]")
    win = grid_frame.filter(
        pl.Series((dts >= np.datetime64(scenario.start, "D")) & (dts <= np.datetime64(scenario.end, "D")))
    ).sort(["date", "ticker"])
    tr_all = grid_frame.filter(pl.Series(dts <= cut)).sort(["date", "ticker"])

    def mat(df: pl.DataFrame, cols: list[str]) -> np.ndarray:
        return df.select(cols).fill_null(0.0).fill_nan(0.0).to_numpy().astype(np.float32)

    out = win.select("date", "ticker", "fwd", "fwd_ex")
    for recipe, cols, kind, target in (
        ("v2", feature_cols + extras, "rank", "y_rank"),
        ("v1", feature_cols, "binary", "label"),
    ):
        tr = tr_all.drop_nulls(subset=[target])
        y = tr[target].to_numpy().astype(float if kind == "rank" else int)
        p = fit_predict_recipe(mat(tr, cols), y, tr["date"].to_numpy(), mat(win, cols), kind)
        p["ensemble"] = ensemble_rank_average(p, win["date"].to_numpy())
        for name, arr in p.items():
            if recipe == "v1" and name != "ensemble":
                continue
            out = out.with_columns(pl.Series(f"{recipe}_{name}", arr))
    return out


def _stitch(res: Any, model_id: str) -> pd.Series:
    parts = []
    for sc in sorted(res.scenarios, key=lambda s: s.start):
        d = res.returns[(res.returns["scenario_id"] == sc.id) & (res.returns["model_id"] == model_id)].sort_values(
            "date"
        )
        parts.append(d.set_index("date")["ret"])
    return pd.concat(parts)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["preds", "report"], required=True)
    ap.add_argument("--data-dir", default="data_long")
    ap.add_argument("--work", default="work_final")
    ap.add_argument("--out", default="results_v2")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--time-budget", type=float, default=0.0)
    args = ap.parse_args()
    work, out = Path(args.work), Path(args.out)
    (work / "preds").mkdir(parents=True, exist_ok=True)
    sim_cfg = yaml.safe_load((ROOT / "configs" / "simulation.yaml").read_text())
    final_scenarios = [s for s in DEFAULT_SCENARIOS if s.start.year >= 2015]
    cfg = ArenaConfig(top_k=TOP_K)

    raw = pl.read_parquet(Path(args.data_dir) / "us_equity_sp500_long.parquet")
    bars = clean_bars(raw.select("date", "ticker", "open", "high", "low", "close", "volume", "in_sp500"))

    if args.stage == "preds":
        feature_cols = json.loads((work / "features_done.json").read_text())
        grid_frame = pl.concat([pl.read_parquet(f) for f in sorted(work.glob("year_*.parquet"))])
        all_dates = bars["date"].unique().sort().to_numpy().astype("datetime64[D]")
        t0 = time.time()
        for sc in final_scenarios:
            target = work / "preds" / f"{sc.id}.parquet"
            if (args.only and sc.id not in args.only) or target.exists():
                continue
            scen_preds = predict_scenario(grid_frame, feature_cols, all_dates, sc, cfg)
            if scen_preds is not None:
                scen_preds.write_parquet(target)
                print(f"[{sc.id}] predictions saved ({time.time() - t0:.0f}s)", flush=True)
        return 0

    # ---------------------------------------------------------------- report
    res = load_results(out)
    price_bars = bars.select("date", "ticker", "open", "close", "volume")
    preds = {
        sc.id: pl.read_parquet(work / "preds" / f"{sc.id}.parquet")
        for sc in final_scenarios
        if (work / "preds" / f"{sc.id}.parquet").exists()
    }
    report: dict[str, Any] = {"scenarios": sorted(preds), "models": {m: res.models[m].name for m in MODELS}}

    # 1) quintile spreads on all scenario windows together
    stacked = pl.concat(list(preds.values()))
    report["quintiles"] = {m: quintile_table(stacked, m) for m in MODELS}

    # 2) cost sensitivity: same signals, three cost settings
    nocomm = copy.deepcopy(sim_cfg)
    nocomm["cost_models"]["us_equity"]["commission_pct"] = 0.0
    free = copy.deepcopy(sim_cfg)
    for k, v in free["cost_models"]["us_equity"].items():
        if isinstance(v, int | float):
            free["cost_models"]["us_equity"][k] = 0
    costs: dict[str, dict[str, list[pd.Series]]] = {m: {"net": [], "nocomm": [], "gross": []} for m in MODELS}
    cache_dir = work / "cost_cache"
    cache_dir.mkdir(exist_ok=True)
    t0 = time.time()
    for sc in final_scenarios:
        if sc.id not in preds:
            continue
        cache = cache_dir / f"{sc.id}.parquet"
        if not cache.exists():  # each scenario is saved when done, so an interrupted run can simply be started again
            if args.time_budget and time.time() - t0 > args.time_budget:
                print("time budget reached; run again to continue")
                return 0
            p = preds[sc.id]
            wp = price_bars.filter((pl.col("date") >= sc.start) & (pl.col("date") <= sc.end))
            universe = sorted(wp["ticker"].unique().to_list())
            rows = []
            for m in MODELS:
                sig = portfolio_signals(
                    p.select("date", "ticker", pl.col(m).alias("pred")), TOP_K, EVERY_DATES, BUFFER, universe
                )
                for label, conf in (("net", sim_cfg), ("nocomm", nocomm), ("gross", free)):
                    s = portfolio_returns(wp, sig, conf, cfg)
                    rows.append(pd.DataFrame({"model": m, "label": label, "date": s.index, "ret": s.to_numpy()}))
            pd.concat(rows).to_parquet(cache)
            print(f"[{sc.id}] cost runs done ({time.time() - t0:.0f}s)", flush=True)
        saved = pd.read_parquet(cache)
        for (m, label), g in saved.groupby(["model", "label"]):
            costs[str(m)][str(label)].append(g.set_index("date")["ret"])
    bench = _stitch(res, "buy_hold")
    report["costs"] = {}
    for m in MODELS:
        row: dict[str, float] = {}
        for label in ("net", "nocomm", "gross"):
            s = pd.concat(costs[m][label]).reindex(bench.index).fillna(0.0)
            row[f"{label}_ann_return"] = float(compute_metrics(s)["ann_return"])
            iv = mean_excess_interval((s - bench).to_numpy(), block=10, n_boot=2000)
            row[f"{label}_excess_per_year"] = iv["mean"] * TRADING_DAYS
            row[f"{label}_excess_low"] = iv["low"] * TRADING_DAYS
            row[f"{label}_excess_high"] = iv["high"] * TRADING_DAYS
        report["costs"][m] = row
    report["benchmark_ann_return"] = float(compute_metrics(bench)["ann_return"])

    # 3) style attribution and 4) risk report on the saved daily returns
    factors = style_factors(bars)
    report["factor_annual_mean"] = {k: float(v * TRADING_DAYS) for k, v in factors.mean().items()}
    report["attribution"], report["risk"] = {}, {}
    for m in (*MODELS, "random_top_k", "buy_hold"):
        s = _stitch(res, m)
        j = pd.concat([s.rename("y"), factors], axis=1, join="inner").dropna()
        report["attribution"][m] = attribution(j["y"].to_numpy(), j[list(FACTOR_NAMES)].to_numpy())
        report["risk"][m] = risk_report(s, bench)
    report["names"] = {m: res.models[m].name for m in (*MODELS, "random_top_k", "buy_hold")}
    (out / "analytics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("wrote", out / "analytics.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
