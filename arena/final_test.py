"""The one-shot final test: the frozen v2 recipe against the current recipe on the 2015-2025 scenarios.

Frozen in docs/EXPERIMENTS.md BEFORE this was run:
  * v2: target = cross-sectional rank of the 20-day return (regression), 44 features + 5 extra, LightGBM / CatBoost / XGBoost
  * v1: the current recipe (triple-barrier label, 44 features) on the SAME universe and portfolio rules, for a fair comparison
  * universe: S&P 500 members at the time; portfolio: top 25, rebalance every 10 trading days, rank buffer 50
  * every scenario retrains its own models using only data that ended 30 days + 20 label-days before it started

    python -m arena.final_test --data-dir data_long --out results_v2 [--only covid_2020] [--fast]

The features are built year by year and cached in --work, so the full 2000-2026 history fits in a few GB of memory.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import zlib
from collections.abc import Callable, Iterable
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from arena.core import ModelInfo, Scenario  # noqa: E402
from arena.lab import (  # noqa: E402
    LABEL_COLUMNS,
    NON_FEATURE,
    STEP,
    add_targets,
    clean_bars,
    equal_weight_benchmark,
    extra_features,
    portfolio_signals,
)
from arena.precompute import (  # noqa: E402
    DEFAULT_SCENARIOS,
    ArenaConfig,
    ScenarioOutput,
    inner_split,
    portfolio_returns,
    training_cutoff,
    write_random_draws,
    write_results,
)

TOP_K = 25
EVERY_DATES = 2  # 2 scoring dates x 5 trading days = rebalance every 10 trading days
BUFFER = 50
WARMUP_DAYS = 400
TAIL_DAYS = 45
EXTRA_PREFIX = "x_"

FINAL_MODELS: dict[str, ModelInfo] = {
    "v2_lgbm": ModelInfo("v2_lgbm", "v2 LightGBM", "tree"),
    "v2_catboost": ModelInfo("v2_catboost", "v2 CatBoost", "tree"),
    "v2_xgboost": ModelInfo("v2_xgboost", "v2 XGBoost", "tree"),
    "v2_ensemble": ModelInfo("v2_ensemble", "v2 Ensemble (new recipe)", "ensemble"),
    "v1_ensemble": ModelInfo("v1_ensemble", "v1 Ensemble (current recipe)", "ensemble"),
    "buy_hold": ModelInfo("buy_hold", "Equal-weight S&P 500 members", "benchmark", is_benchmark=True),
    "random_top_k": ModelInfo("random_top_k", "Random picks (luck control)", "benchmark", is_benchmark=True),
}


# ----------------------------------------------------------------------------------------------
# Features, built in pieces that fit in memory
# ----------------------------------------------------------------------------------------------
def select_feature_cols(df: pl.DataFrame) -> list[str]:
    skip = {"obv", "vwap", "bb_middle", "bb_upper", "bb_lower"}
    cols = [
        c
        for c in df.columns
        if c not in NON_FEATURE
        and c not in skip
        and not c.startswith(EXTRA_PREFIX)
        and df[c].dtype in (pl.Float64, pl.Float32, pl.Int64)
    ]
    assert not set(cols) & LABEL_COLUMNS
    return cols


def build_ticker_chunks(
    bars: pl.DataFrame, feat_cfg: dict[str, Any], work: Path, chunk: int = 100, log: Callable[[str], None] = print
) -> None:
    """Per-ticker features (technical, microstructure, extras) for index-member rows, saved in chunk files."""
    from features.microstructure import compute_microstructure_features
    from features.technical import compute_technical_features

    tickers = sorted(bars["ticker"].unique().to_list())
    for i in range(0, len(tickers), chunk):
        target = work / f"ptf_{i // chunk:03d}.parquet"
        if target.exists():  # resume after an interruption
            continue
        sub = bars.filter(pl.col("ticker").is_in(tickers[i : i + chunk]))
        raw = sub.select("date", "ticker", "open", "high", "low", "close", "volume")
        f = compute_technical_features(raw, feat_cfg["technical"])
        f = compute_microstructure_features(f, feat_cfg["microstructure"])
        f = extra_features(f)
        f = f.join(sub.select("date", "ticker", "in_sp500"), on=["date", "ticker"], how="left")
        f = f.filter(pl.col("in_sp500")).drop("in_sp500")
        keep_f64 = {"open", "high", "low", "close", "volume"}
        f = f.with_columns(
            [pl.col(c).cast(pl.Float32) for c in f.columns if f[c].dtype == pl.Float64 and c not in keep_f64]
        )
        f.write_parquet(target)
        log(f"  per-ticker features {min(i + chunk, len(tickers))}/{len(tickers)}")


def build_year_blocks(
    work: Path,
    years: range,
    feat_cfg: dict[str, Any],
    train_cfg: dict[str, Any],
    grid: pl.Series,
    log: Callable[[str], None] = print,
) -> list[str]:
    """Cross-sectional features, labels and targets, one calendar year at a time (with warm-up and look-ahead margins)."""
    from features.cross_sectional import compute_cross_sectional_features
    from simulation.labeling import compute_triple_barrier_labels

    scan = pl.scan_parquet(str(work / "ptf_*.parquet"))
    tb = train_cfg["labels"]["triple_barrier"]
    cols_file = work / "feature_cols.json"
    feature_cols: list[str] = json.loads(cols_file.read_text()) if cols_file.exists() else []
    for y in years:
        if (work / f"year_{y}.parquet").exists():  # resume after an interruption
            continue
        lo, hi = date(y, 1, 1) - timedelta(days=WARMUP_DAYS), date(y, 12, 31) + timedelta(days=TAIL_DAYS)
        block = scan.filter((pl.col("date") >= lo) & (pl.col("date") <= hi)).collect().sort(["ticker", "date"])
        if block.filter(pl.col("date").dt.year() == y).height == 0:
            continue
        block = compute_cross_sectional_features(block, feat_cfg.get("cross_sectional", {}))
        cols = select_feature_cols(block)
        if not feature_cols:
            feature_cols = cols
            cols_file.write_text(json.dumps(cols))
        assert cols == feature_cols, "the feature list changed between years"
        block = compute_triple_barrier_labels(
            block,
            pt_mult=tb["pt_sl"][0],
            sl_mult=tb["pt_sl"][1],
            max_holding_days=tb["max_holding_days"],
            excess_return=True,
        )
        block = add_targets(block.sort(["ticker", "date"]))
        extras = [c for c in block.columns if c.startswith(EXTRA_PREFIX)]
        keep = block.filter((pl.col("date").dt.year() == y) & pl.col("date").is_in(grid.implode()))
        keep = keep.select("date", "ticker", *feature_cols, *extras, "label", "y_rank", "fwd_ex", "fwd")
        keep.with_columns(
            [pl.col(c).cast(pl.Float32) for c in keep.columns if keep[c].dtype == pl.Float64]
        ).write_parquet(work / f"year_{y}.parquet")
        log(f"  year {y}: {keep.height:,} scoring rows")
    return feature_cols


# ----------------------------------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------------------------------
LGBM_PARAMS: dict[str, Any] = {
    "learning_rate": 0.05,
    "max_depth": 3,
    "num_leaves": 22,
    "subsample": 0.72,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_lambda": 4.35,
    "n_estimators": 300,
    "verbose": -1,
    "n_jobs": -1,
}


def fit_predict_recipe(
    x_train: np.ndarray, y_train: np.ndarray, dates_train: np.ndarray, x_win: np.ndarray, kind: str, fast: bool = False
) -> dict[str, np.ndarray]:
    """LightGBM, CatBoost and XGBoost on one recipe ("rank" regression or "binary" classification)."""
    import lightgbm as lgb
    import xgboost as xgb
    from catboost import CatBoostClassifier, CatBoostRegressor

    n = 40 if fast else None
    tr, va = inner_split(dates_train)
    reg = kind == "rank"
    out: dict[str, np.ndarray] = {}

    lg = {**LGBM_PARAMS, **({"n_estimators": n} if n else {})}
    m1 = (lgb.LGBMRegressor if reg else lgb.LGBMClassifier)(**lg).fit(x_train, y_train)
    out["lgbm"] = np.asarray(m1.predict(x_win) if reg else np.asarray(m1.predict_proba(x_win))[:, 1], dtype=float)

    cb = {
        "iterations": n or 500,
        "depth": 4,
        "learning_rate": 0.05,
        "l2_leaf_reg": 3,
        "verbose": 0,
        "early_stopping_rounds": 50,
        "random_seed": 7,
    }
    m2 = (CatBoostRegressor if reg else CatBoostClassifier)(**cb).fit(
        x_train[tr], y_train[tr], eval_set=(x_train[va], y_train[va])
    )
    out["catboost"] = np.asarray(m2.predict(x_win) if reg else np.asarray(m2.predict_proba(x_win))[:, 1], dtype=float)

    xp = {
        "n_estimators": n or 400,
        "max_depth": 3,
        "learning_rate": 0.05,
        "subsample": 0.7,
        "colsample_bytree": 0.8,
        "reg_lambda": 4.0,
        "tree_method": "hist",
        "early_stopping_rounds": 50,
        "random_state": 7,
        "n_jobs": -1,
    }
    m3 = (xgb.XGBRegressor if reg else xgb.XGBClassifier)(**xp).fit(
        x_train[tr], y_train[tr], eval_set=[(x_train[va], y_train[va])], verbose=False
    )
    out["xgboost"] = np.asarray(m3.predict(x_win) if reg else np.asarray(m3.predict_proba(x_win))[:, 1], dtype=float)
    return out


def ensemble_rank_average(preds: dict[str, np.ndarray], dates: np.ndarray) -> np.ndarray:
    """Average of each model's per-date percentile rank (models speak in different units)."""
    df = pl.DataFrame({"date": dates, **{k: v for k, v in preds.items()}})
    ranked = df.with_columns([(pl.col(k).rank("average").over("date") / pl.len().over("date")).alias(k) for k in preds])
    return np.asarray(ranked.select(pl.mean_horizontal(list(preds))).to_series().to_numpy(), dtype=float)


# ----------------------------------------------------------------------------------------------
# One scenario
# ----------------------------------------------------------------------------------------------
def _seed(text: str) -> int:
    return zlib.crc32(text.encode("utf-8"))


def random_draws_for(
    scenario: Scenario,
    base: pl.DataFrame,
    window_prices: pl.DataFrame,
    universe: list[str],
    sim_cfg: dict[str, Any],
    draw_ids: Iterable[int],
) -> pd.DataFrame:
    """Random top-25 pickers (same rules and costs as the models) for the given draw numbers."""
    from arena.core import compute_metrics as metrics

    cfg25 = ArenaConfig(top_k=TOP_K)
    rows = []
    for i in draw_ids:
        r = np.random.default_rng(_seed(f"{scenario.id}:draw:{i}"))
        sig = portfolio_signals(
            base.with_columns(pl.Series("pred", r.random(base.height))), TOP_K, EVERY_DATES, BUFFER, universe
        )
        m = metrics(portfolio_returns(window_prices, sig, sim_cfg, cfg25))
        rows.append(
            {
                "scenario_id": scenario.id,
                "draw": i,
                "total_return": m["total_return"],
                "sharpe": m["sharpe"],
                "max_drawdown": m["max_drawdown"],
            }
        )
    return pd.DataFrame(rows)


def append_draws(out_dir: Path, new: pd.DataFrame) -> int:
    """Add draws (keyed by scenario and draw number) to random_draws.parquet; returns the total rows now stored."""
    path = out_dir / "random_draws.parquet"
    if path.exists():
        new = pd.concat([pd.read_parquet(path), new], ignore_index=True)
    new = new.drop_duplicates(["scenario_id", "draw"], keep="last").sort_values(["scenario_id", "draw"])
    new.to_parquet(path, index=False)
    return len(new)


def run_final_scenario(
    grid_frame: pl.DataFrame,
    feature_cols: list[str],
    all_dates: np.ndarray,
    bars: pl.DataFrame,
    member_prices: pl.DataFrame,
    scenario: Scenario,
    sim_cfg: dict[str, Any],
    cfg: ArenaConfig,
    data_version: str,
    n_draws: int = 200,
    fast: bool = False,
    log: Callable[[str], None] = print,
) -> tuple[ScenarioOutput, pd.DataFrame] | None:
    cut = training_cutoff(all_dates, scenario.start, cfg)
    if cut is None:
        log(f"[{scenario.id}] skipped: not enough earlier history")
        return None
    extras = [c for c in grid_frame.columns if c.startswith(EXTRA_PREFIX)]
    dts = grid_frame["date"].to_numpy().astype("datetime64[D]")
    train_m = dts <= cut
    win_m = (dts >= np.datetime64(scenario.start, "D")) & (dts <= np.datetime64(scenario.end, "D"))
    win = grid_frame.filter(pl.Series(win_m)).sort(["date", "ticker"])
    if win.height == 0:
        return None
    tr_all = grid_frame.filter(pl.Series(train_m)).sort(["date", "ticker"])

    def mat(df: pl.DataFrame, cols: list[str]) -> np.ndarray:
        return df.select(cols).fill_null(0.0).fill_nan(0.0).to_numpy().astype(np.float32)

    series: dict[str, pd.Series] = {}
    preds_by_model: dict[str, np.ndarray] = {}
    for recipe, cols, kind, target in (
        ("v2", feature_cols + extras, "rank", "y_rank"),
        ("v1", feature_cols, "binary", "label"),
    ):
        tr = tr_all.drop_nulls(subset=[target])
        y = tr[target].to_numpy().astype(float if kind == "rank" else int)
        t0 = time.time()
        p = fit_predict_recipe(mat(tr, cols), y, tr["date"].to_numpy(), mat(win, cols), kind, fast)
        p["ensemble"] = ensemble_rank_average(p, win["date"].to_numpy())
        log(f"[{scenario.id}] {recipe}: {tr.height:,} training rows up to {cut}, {time.time() - t0:.0f}s")
        for name, arr in p.items():
            if recipe == "v1" and name != "ensemble":
                continue
            preds_by_model[f"{recipe}_{name}"] = arr

    window_prices = bars.filter((pl.col("date") >= scenario.start) & (pl.col("date") <= scenario.end))
    universe = sorted(window_prices["ticker"].unique().to_list())
    cfg25 = ArenaConfig(top_k=TOP_K)
    base = win.select("date", "ticker")
    for mid, arr in preds_by_model.items():
        sig = portfolio_signals(base.with_columns(pl.Series("pred", arr)), TOP_K, EVERY_DATES, BUFFER, universe)
        series[mid] = portfolio_returns(window_prices, sig, sim_cfg, cfg25)

    rng = np.random.default_rng(_seed(scenario.id))
    sig = portfolio_signals(
        base.with_columns(pl.Series("pred", rng.random(base.height))), TOP_K, EVERY_DATES, BUFFER, universe
    )
    series["random_top_k"] = portfolio_returns(window_prices, sig, sim_cfg, cfg25)
    mp = member_prices.filter((pl.col("date") >= scenario.start - timedelta(days=7)) & (pl.col("date") <= scenario.end))
    ew = equal_weight_benchmark(mp)
    series["buy_hold"] = ew[(ew.index >= pd.Timestamp(scenario.start)) & (ew.index <= pd.Timestamp(scenario.end))]

    draws = random_draws_for(scenario, base, window_prices, universe, sim_cfg, range(n_draws))

    train_end = pd.Timestamp(cut).date()
    frames, runs = [], []
    for mid, ser in series.items():
        ser = ser.astype(float).fillna(0.0)
        frames.append(
            pd.DataFrame(
                {"scenario_id": scenario.id, "model_id": mid, "date": pd.to_datetime(ser.index), "ret": ser.to_numpy()}
            )
        )
        bench = FINAL_MODELS[mid].is_benchmark
        runs.append(
            {
                "scenario_id": scenario.id,
                "model_id": mid,
                "train_end": None if bench else train_end.isoformat(),
                "data_tier": "A",
                "data_version": data_version,
                "n_train_rows": 0 if bench else int(tr_all.height),
            }
        )
    return ScenarioOutput(pd.concat(frames, ignore_index=True), runs, train_end, int(tr_all.height)), pd.DataFrame(
        draws
    )


# ----------------------------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data_long")
    ap.add_argument("--out", default="results_v2")
    ap.add_argument("--work", default="work_final")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--fast", action="store_true", help="tiny models, plumbing test only")
    ap.add_argument("--draws", type=int, default=200)
    ap.add_argument("--stage", choices=["features", "scenarios", "draws", "all"], default="all")
    ap.add_argument("--time-budget", type=float, default=0.0, help="stop cleanly after this many seconds (resumable)")
    args = ap.parse_args()

    work, out = Path(args.work), Path(args.out)
    work.mkdir(parents=True, exist_ok=True)
    feat_cfg = yaml.safe_load((ROOT / "configs" / "features.yaml").read_text())
    train_cfg = yaml.safe_load((ROOT / "configs" / "training.yaml").read_text())
    sim_cfg = yaml.safe_load((ROOT / "configs" / "simulation.yaml").read_text())

    raw = pl.read_parquet(Path(args.data_dir) / "us_equity_sp500_long.parquet")
    bars = clean_bars(raw.select("date", "ticker", "open", "high", "low", "close", "volume", "in_sp500"))
    data_version = f"sp500_long@{raw['date'].max()!s}#{bars.height}"
    all_dates = bars["date"].unique().sort()
    grid = all_dates.gather_every(STEP)
    first_year, last_year = all_dates.min().year, all_dates.max().year  # type: ignore[union-attr]

    if args.stage in ("features", "all") and not (work / "features_done.json").exists():
        print("building features ...")
        build_ticker_chunks(bars, feat_cfg, work)
        build_year_blocks(work, range(first_year, last_year + 1), feat_cfg, train_cfg, grid)
        (work / "features_done.json").write_text((work / "feature_cols.json").read_text())
    if args.stage == "features":
        return 0

    feature_cols = json.loads((work / "features_done.json").read_text())
    grid_frame = pl.concat([pl.read_parquet(f) for f in sorted(work.glob("year_*.parquet"))])
    member_prices = bars.filter(pl.col("in_sp500")).select("date", "ticker", "close")
    price_bars = bars.select("date", "ticker", "open", "close", "volume")
    cfg = ArenaConfig(top_k=TOP_K, rebalance_every=10)
    done: set[str] = set()
    if (out / "scenarios.json").exists() and not args.redo:
        done = {s["id"] for s in json.loads((out / "scenarios.json").read_text())}
    final_scenarios = [s for s in DEFAULT_SCENARIOS if s.start >= date(2015, 1, 1)]
    todo = [s for s in final_scenarios if (not args.only or s.id in args.only) and s.id not in done]
    if args.stage == "draws":
        t_start = time.time()
        have = {s["id"] for s in json.loads((out / "scenarios.json").read_text())}
        for sc in [s for s in final_scenarios if s.id in have and (not args.only or s.id in args.only)]:
            stored = (
                pd.read_parquet(out / "random_draws.parquet")
                if (out / "random_draws.parquet").exists()
                else pd.DataFrame(columns=["scenario_id", "draw"])
            )
            done_ids = set(stored.loc[stored["scenario_id"] == sc.id, "draw"].tolist())
            missing = [i for i in range(args.draws) if i not in done_ids]
            if not missing:
                continue
            dts = grid_frame["date"].to_numpy().astype("datetime64[D]")
            m = (dts >= np.datetime64(sc.start, "D")) & (dts <= np.datetime64(sc.end, "D"))
            base = grid_frame.filter(pl.Series(m)).sort(["date", "ticker"]).select("date", "ticker")
            wp = price_bars.filter((pl.col("date") >= sc.start) & (pl.col("date") <= sc.end))
            universe = sorted(wp["ticker"].unique().to_list())
            for k in range(0, len(missing), 20):
                if args.time_budget and time.time() - t_start > args.time_budget:
                    print("time budget reached; run again to continue")
                    return 0
                batch = missing[k : k + 20]
                total = append_draws(
                    out,
                    random_draws_for(
                        sc,
                        base,
                        wp,
                        universe,
                        sim_cfg,
                        range(batch[0], batch[-1] + 1) if batch == list(range(batch[0], batch[-1] + 1)) else batch,
                    ),
                )  # type: ignore[arg-type]
                print(f"[{sc.id}] draws {batch[0]}-{batch[-1]} saved (total rows {total})", flush=True)
        print("draws complete")
        return 0

    for sc in todo:
        res = run_final_scenario(
            grid_frame,
            feature_cols,
            all_dates.to_numpy().astype("datetime64[D]"),
            price_bars,
            member_prices,
            sc,
            sim_cfg,
            cfg,
            data_version,
            args.draws,
            args.fast,
        )
        if res is None:
            continue
        output, draws = res
        note = f"New recipe (v2) and current recipe (v1) retrained on data up to {output.train_end}; S&P 500 members at the time; top 25, rebalance every 10 days, rank buffer 50."
        write_results(out, final_scenarios, {sc.id: output}, FINAL_MODELS, note)
        if len(draws):
            write_random_draws(out, draws)
        print(f"[{sc.id}] saved")
    print("done ->", out.resolve())
    return 0


if __name__ == "__main__":
    sys.exit(main())
