"""Build the Model Arena results folder from your daily-data release.

    python -m arena.build_results --out results            # all scenarios
    python -m arena.build_results --out results --only covid_2020 bear_2022
    python -m arena.build_results --out results --fast     # tiny models, for a quick test

Scenarios that are already in the output folder are skipped (use --redo to rebuild them), so an interrupted
run can simply be started again.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
import polars as pl
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from arena.precompute import (  # noqa: E402
    DEFAULT_SCENARIOS,
    ArenaConfig,
    random_control_draws,
    run_scenario,
    write_random_draws,
    write_results,
)

NON_STATIONARY = {
    "date",
    "ticker",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "obv",
    "vwap",
    "bb_middle",
    "bb_upper",
    "bb_lower",
}
RELEASE = "https://github.com/{user}/Gravity-Research/releases/download/daily-data/{name}"


def _download(user: str, name: str, dest: Path) -> Path:
    path = dest / name
    if not path.exists():
        print(f"downloading {name} ...")
        urllib.request.urlretrieve(RELEASE.format(user=user, name=name), path)
    return path


def build_frame(
    raw: pl.DataFrame, macro: pl.DataFrame | None, feat_cfg: dict, train_cfg: dict
) -> tuple[pl.DataFrame, list[str]]:
    """Same feature + label steps as research/colab_driver/run_all_pipeline.ipynb."""
    from features.cross_sectional import compute_cross_sectional_features
    from features.macro import compute_macro_features
    from features.microstructure import compute_microstructure_features
    from features.technical import compute_technical_features
    from simulation.labeling import compute_triple_barrier_labels

    df = compute_technical_features(raw, feat_cfg["technical"])
    df = compute_microstructure_features(df, feat_cfg["microstructure"])
    df = compute_cross_sectional_features(df, feat_cfg.get("cross_sectional", {}))
    df = compute_macro_features(df, macro, feat_cfg["macro"])  # type: ignore[arg-type]  # macro is optional
    feature_cols = [
        c for c in df.columns if c not in NON_STATIONARY and df[c].dtype in (pl.Float64, pl.Float32, pl.Int64)
    ]
    tb = train_cfg["labels"]["triple_barrier"]
    lab = compute_triple_barrier_labels(
        df, pt_mult=tb["pt_sl"][0], sl_mult=tb["pt_sl"][1], max_holding_days=tb["max_holding_days"], excess_return=True
    )
    return lab.sort(["date", "ticker"]), feature_cols


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="results")
    ap.add_argument("--data-dir", default="data_cache")
    ap.add_argument("--user", default="Ajitesh1234", help="GitHub user that owns the Gravity-Research release")
    ap.add_argument("--only", nargs="*", help="scenario ids to run")
    ap.add_argument("--redo", action="store_true", help="rebuild scenarios that already exist in --out")
    ap.add_argument("--fast", action="store_true", help="tiny models, only for testing the plumbing")
    ap.add_argument("--random-draws", type=int, default=200, help="random pickers per scenario (luck control)")
    ap.add_argument(
        "--stats-only",
        action="store_true",
        help="only (re)compute the random-picker draws for the scenarios already in --out; no training",
    )
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    raw_path = _download(args.user, "us_equity_latest.parquet", data_dir)
    try:
        macro_path: Path | None = _download(args.user, "macro_latest.parquet", data_dir)
    except Exception:  # macro data is optional
        macro_path = None

    feat_cfg = yaml.safe_load((ROOT / "configs" / "features.yaml").read_text())
    train_cfg = yaml.safe_load((ROOT / "configs" / "training.yaml").read_text())
    sim_cfg = yaml.safe_load((ROOT / "configs" / "simulation.yaml").read_text())

    raw = pl.read_parquet(raw_path)
    macro = pl.read_parquet(macro_path) if macro_path else None
    sha = hashlib.sha256(raw_path.read_bytes()).hexdigest()[:8]
    data_version = f"us_equity_latest@{raw['date'].max()!s}#{sha}"
    print("data version:", data_version)

    out = Path(args.out)
    cfg = ArenaConfig()

    def add_draws(scenario) -> None:  # random pickers need prices only (no features, no training)
        if args.random_draws <= 0:
            return
        mask = (pl.col("date") >= scenario.start) & (pl.col("date") <= scenario.end)
        window = raw.filter(mask).select("date", "ticker", "open", "close", "volume")
        write_random_draws(out, random_control_draws(window, scenario.id, sim_cfg, cfg, args.random_draws))
        print(f"[{scenario.id}] {args.random_draws} random draws saved")

    if args.stats_only:
        have = {s["id"] for s in json.loads((out / "scenarios.json").read_text())}
        for sc in DEFAULT_SCENARIOS:
            if sc.id in have and (not args.only or sc.id in args.only):
                add_draws(sc)
        return 0

    frame, feature_cols = build_frame(raw, macro, feat_cfg, train_cfg)
    X_all = frame.select(feature_cols).fill_null(0.0).fill_nan(0.0).to_numpy().astype(np.float32)
    labels = frame["label"].cast(pl.Float64).to_numpy().astype(float)  # null -> NaN
    print(f"features: {len(feature_cols)} | rows: {frame.height:,}")

    done: set[str] = set()
    if (out / "scenarios.json").exists() and not args.redo:
        done = {s["id"] for s in json.loads((out / "scenarios.json").read_text())}
    todo = [s for s in DEFAULT_SCENARIOS if (not args.only or s.id in args.only) and s.id not in done]
    if not todo:
        print("nothing to do (use --redo to rebuild)")
        return 0

    for sc in todo:
        res = run_scenario(frame, X_all, labels, sc, sim_cfg, train_cfg, cfg, data_version, fast=args.fast)
        if res is not None:
            write_results(out, DEFAULT_SCENARIOS, {sc.id: res})  # saved after every scenario
            print(f"[{sc.id}] saved")
            add_draws(sc)
    print("done ->", out.resolve())
    return 0


if __name__ == "__main__":
    sys.exit(main())
