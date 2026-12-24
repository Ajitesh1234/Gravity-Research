"""Step 10 development experiment (rules: docs/PREREG_FUNDAMENTALS.md). Only data up to 2019-12-31 is ever loaded.

python -m arena.fund_dev --data-dir data_long --fund-dir data_fund --work work_dev10 --out fund_dev_results.json
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from arena.final_test import build_ticker_chunks, build_year_blocks  # noqa: E402
from arena.fund_lab import FUND_COLS, fundamental_features  # noqa: E402
from arena.lab import STEP, Variant, clean_bars, daily_rank_ic, top_quintile_excess, walk_forward  # noqa: E402
from arena.stats import mean_excess_interval  # noqa: E402

DEV_END = date(2019, 12, 31)
TEST_YEARS = tuple(range(2013, 2020))
MIN_GAIN = 0.005
MIN_YEARS_BETTER = 5


def decide(yearly: dict[str, dict[int, float]]) -> dict[str, Any]:
    """The pre-registered rule: F2 is adopted only if it beats F0 by MIN_GAIN in mean IC and wins in MIN_YEARS_BETTER years."""
    years = sorted(set(yearly["F0"]) & set(yearly["F2"]))
    gain = float(np.mean([yearly["F2"][y] for y in years]) - np.mean([yearly["F0"][y] for y in years]))
    better = sum(yearly["F2"][y] > yearly["F0"][y] for y in years)
    return {
        "years": len(years),
        "mean_gain": gain,
        "years_better": int(better),
        "adopt": bool(gain >= MIN_GAIN and better >= MIN_YEARS_BETTER),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data_long")
    ap.add_argument("--fund-dir", default="data_fund")
    ap.add_argument("--work", default="work_dev10")
    ap.add_argument("--out", default="fund_dev_results.json")
    ap.add_argument("--stage", choices=["features", "run", "all"], default="all")
    args = ap.parse_args()
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    feat_cfg = yaml.safe_load((ROOT / "configs" / "features.yaml").read_text())
    train_cfg = yaml.safe_load((ROOT / "configs" / "training.yaml").read_text())

    raw = pl.read_parquet(Path(args.data_dir) / "us_equity_sp500_long.parquet").filter(pl.col("date") <= DEV_END)
    bars = clean_bars(raw.select("date", "ticker", "open", "high", "low", "close", "volume", "in_sp500"))
    calendar = bars["date"].unique().sort()
    if args.stage in ("features", "all") and not (work / "features_done.json").exists():
        build_ticker_chunks(bars, feat_cfg, work)
        first_year = int(calendar.dt.year().min())  # type: ignore[arg-type]
        build_year_blocks(work, range(first_year, DEV_END.year + 1), feat_cfg, train_cfg, calendar.gather_every(STEP))
        (work / "features_done.json").write_text((work / "feature_cols.json").read_text())
    if args.stage == "features":
        return 0

    price_cols = json.loads((work / "features_done.json").read_text())
    grid = pl.concat([pl.read_parquet(f) for f in sorted(work.glob("year_*.parquet"))])
    assert grid.select(pl.col("date").max()).item() <= DEV_END, "development data must end in 2019"
    fund = pl.read_parquet(Path(args.fund_dir) / "fundamentals_pit.parquet")
    px = pl.from_pandas(pd.read_parquet(Path(args.fund_dir) / "prices_split_adjusted.parquet")).with_columns(
        pl.col("date").cast(pl.Date)
    )
    feats = fundamental_features(grid.select("date", "ticker"), fund, px)
    df = grid.join(feats, on=["date", "ticker"], how="left")
    cov = (
        df.filter(pl.col("date").dt.year().is_in(list(TEST_YEARS)))
        .group_by(pl.col("date").dt.year().alias("year"))
        .agg(pl.col("f_ey").is_not_null().mean().alias("share"))
        .sort("year")
    )
    print("share of member-days with a usable earnings yield:", {int(y): round(s, 2) for y, s in cov.iter_rows()})

    cal = calendar.to_numpy().astype("datetime64[D]")
    variants = {
        "F0": (Variant("F0", "rank", extra=True), price_cols),
        "F1": (Variant("F1", "rank"), FUND_COLS),
        "F2": (Variant("F2", "rank", extra=True), price_cols + FUND_COLS),
    }
    preds, ic, yearly = {}, {}, {}
    for name, (v, cols) in variants.items():
        preds[name] = walk_forward(df, cols, v, years=TEST_YEARS, log=lambda _m: None, step=1, calendar=cal)
        ic[name] = daily_rank_ic(preds[name])
        yearly[name] = {int(y): float(m) for y, m in ic[name].groupby([d.year for d in ic[name].index]).mean().items()}
        print(
            f"{name}: mean IC {ic[name].mean():+.4f} | top-fifth {top_quintile_excess(preds[name]).mean() * 100:+.2f}% | by year "
            + " ".join(f"{y}:{m:+.3f}" for y, m in yearly[name].items()),
            flush=True,
        )

    result: dict[str, Any] = {
        "yearly": yearly,
        "mean_ic": {k: float(v.mean()) for k, v in ic.items()},
        "decision": decide(yearly),
    }
    for a, b in (("F2", "F0"), ("F1", "F0"), ("F2", "F1")):
        d = (ic[a] - ic[b]).dropna().to_numpy()
        result[f"{a}_minus_{b}"] = mean_excess_interval(d, block=4, n_boot=4000)
    result["coverage"] = {int(y): float(s) for y, s in cov.iter_rows()}
    Path(args.out).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(
        json.dumps(result["decision"]),
        {k: {kk: round(vv, 4) for kk, vv in result[k].items()} for k in result if "_minus_" in k},
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
