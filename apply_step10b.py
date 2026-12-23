"""Step 10b: the fundamentals experiment (code, tests) and its recorded verdict (not adopted).

Usage (from the repo root, e.g. D:\\Finance Models\\gravity-research):
    python apply_step10b.py

* adds arena/fund_lab.py, arena/fund_dev.py, tests/unit/test_arena_fund_lab.py, docs/fund_dev_results.json (new files)
* replaces arena/lab.py and docs/EXPERIMENTS.md (backups: <file>.bak_step10b)
* refuses to run if you edited either replaced file since the last step (nothing is touched in that case)
Delete apply_step10b.py and the *.bak_step10b files before you commit.
"""

from __future__ import annotations

import hashlib
import shutil
import sys
from pathlib import Path

NEW = ['arena/fund_lab.py', 'arena/fund_dev.py', 'tests/unit/test_arena_fund_lab.py', 'docs/fund_dev_results.json']
EXPECTED = {'arena/lab.py': 'f81e70c4d399e1d2001e1748a2f2f325f8b2dc7dd6ffea68cdfb0087e003e19d', 'docs/EXPERIMENTS.md': '78d65bab4960f7743f96d1fdad8adcfc974cf2710889f7cc7cb2c45f03bd89dc'}

FILES = {
    'arena/fund_lab.py': r'''"""Fundamental features for the development experiment (Step 10): ratios built from point-in-time SEC data.

Every ratio is ranked across the S&P 500 members of the same day (-0.5 to +0.5); missing stays missing.
"""

from __future__ import annotations

import polars as pl

FUND_COLS = ["f_btm", "f_ey", "f_cfy", "f_sy", "f_gp", "f_roe", "f_acc", "f_ag", "f_lev"]
MAX_AGE_DAYS = 400  # a filing older than this means the company stopped reporting under this ticker: treat as missing


def fundamental_features(grid: pl.DataFrame, fund: pl.DataFrame, prices: pl.DataFrame) -> pl.DataFrame:
    """`grid` has date and ticker (members only); `fund` is the point-in-time table; `prices` has date, ticker, close
    (split-adjusted, NOT dividend-adjusted, so shares x close is the market value). Returns date, ticker and the f_* columns."""
    g = grid.select("date", "ticker").sort("date")
    f = fund.sort("available_date")
    j = g.join_asof(f, left_on="date", right_on="available_date", by="ticker", strategy="backward")
    j = j.join(prices.select("date", "ticker", "close"), on=["date", "ticker"], how="left")
    fresh = (pl.col("date") - pl.col("available_date")).dt.total_days() <= MAX_AGE_DAYS
    mcap = pl.when((pl.col("shares") > 0) & (pl.col("close") > 0) & fresh).then(pl.col("shares") * pl.col("close"))
    assets = pl.when((pl.col("assets") > 0) & fresh).then(pl.col("assets"))
    equity = pl.when(fresh).then(pl.col("equity"))
    raw = {
        "f_btm": equity / mcap,
        "f_ey": pl.when(fresh).then(pl.col("net_income_ttm")) / mcap,
        "f_cfy": pl.when(fresh).then(pl.col("cfo_ttm")) / mcap,
        "f_sy": pl.when(fresh).then(pl.col("revenue_ttm")) / mcap,
        "f_gp": pl.when(fresh).then(pl.col("gross_profit_ttm")) / assets,
        "f_roe": pl.when(fresh & (pl.col("equity") > 0)).then(pl.col("net_income_ttm") / pl.col("equity")),
        "f_acc": pl.when(fresh).then(pl.col("net_income_ttm") - pl.col("cfo_ttm")) / assets,
        "f_ag": pl.when((pl.col("assets_prev") > 0) & fresh).then(pl.col("assets") / pl.col("assets_prev") - 1),
        "f_lev": (assets - equity) / assets,
    }
    j = j.with_columns([e.alias(n) for n, e in raw.items()]).with_columns(
        [pl.when(pl.col(n).is_finite()).then(pl.col(n)).alias(n) for n in FUND_COLS]
    )
    ranked = []
    for n in FUND_COLS:
        count = pl.col(n).is_not_null().sum().over("date")
        ranked.append(((pl.col(n).rank("average").over("date") - 1) / (count - 1).clip(lower_bound=1) - 0.5).alias(n))
    return j.select("date", "ticker", *ranked)
''',
    'arena/fund_dev.py': r'''"""Step 10 development experiment (rules: docs/PREREG_FUNDAMENTALS.md). Only data up to 2019-12-31 is ever loaded.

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
''',
    'tests/unit/test_arena_fund_lab.py': r'''"""Tests for the fundamental features: filing-date timing, formulas, staleness and per-day ranking."""

from __future__ import annotations

from datetime import date

import polars as pl
import pytest

from arena.fund_lab import FUND_COLS, fundamental_features


def _fund(ticker: str, available: date, **kw: float | None) -> dict:
    base = {"ticker": ticker, "available_date": available, "shares": 100.0, "revenue_ttm": 1000.0, "gross_profit_ttm": 400.0,
            "net_income_ttm": 100.0, "cfo_ttm": 150.0, "assets": 2000.0, "equity": 800.0, "assets_prev": 1600.0}  # fmt: skip
    return {**base, **kw}


def _frames(
    rows: list[dict], days: list[date], tickers: list[str], close: float = 10.0
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    schema = {"ticker": pl.Utf8, "available_date": pl.Date}
    fund = pl.DataFrame(rows, schema_overrides=schema)
    grid = pl.DataFrame({"date": [d for d in days for _ in tickers], "ticker": [t for _ in days for t in tickers]})
    prices = grid.with_columns(pl.lit(close).alias("close"))
    return grid, fund, prices


def test_numbers_appear_only_after_their_available_date() -> None:
    days = [date(2020, 1, 10), date(2020, 2, 3), date(2020, 2, 4)]
    grid, fund, prices = _frames([_fund("A", date(2020, 2, 4)), _fund("B", date(2020, 2, 4))], days, ["A", "B"])
    out = fundamental_features(grid, fund, prices).filter(pl.col("ticker") == "A").sort("date")
    assert out["f_ey"].to_list()[:2] == [None, None]  # nothing is known before the filing becomes usable
    assert out["f_ey"].to_list()[2] is not None  # and it is known from the available date on


def test_formulas_via_two_company_ranks() -> None:
    """A is cheaper (higher book-to-market and earnings yield) and more profitable than B; ranks must say so."""
    days = [date(2020, 3, 2)]
    a = _fund("A", date(2020, 2, 1), equity=800.0, net_income_ttm=200.0, gross_profit_ttm=900.0)
    b = _fund("B", date(2020, 2, 1), equity=400.0, net_income_ttm=50.0, gross_profit_ttm=100.0)
    grid, fund, prices = _frames([a, b], days, ["A", "B"])
    out = fundamental_features(grid, fund, prices).sort("ticker")
    rk = {c: out[c].to_list() for c in FUND_COLS}
    assert (
        rk["f_btm"] == [0.5, -0.5]
        and rk["f_ey"] == [0.5, -0.5]
        and rk["f_gp"] == [0.5, -0.5]
        and rk["f_roe"] == [0.5, -0.5]
    )


def test_market_value_uses_the_same_day_price_and_shares() -> None:
    days = [date(2020, 3, 2)]
    grid, fund, _ = _frames(
        [_fund("A", date(2020, 2, 1), shares=100.0), _fund("B", date(2020, 2, 1), shares=100.0)], days, ["A", "B"]
    )
    prices = pl.DataFrame({"date": [days[0]] * 2, "ticker": ["A", "B"], "close": [5.0, 50.0]})  # B is 10x pricier
    out = fundamental_features(grid, fund, prices).sort("ticker")
    assert out["f_ey"].to_list() == [0.5, -0.5]  # same earnings on a smaller market value = higher yield
    assert out["f_roe"].to_list() == [0.0, 0.0] or out["f_roe"].null_count() == 0  # return on equity ignores price


def test_stale_and_missing_values_become_missing_not_guesses() -> None:
    days = [date(2021, 6, 1)]
    stale = _fund("A", date(2020, 1, 1))  # 17 months old
    nocfo = _fund("B", date(2021, 5, 1), cfo_ttm=None)
    neg_eq = _fund("C", date(2021, 5, 1), equity=-50.0)
    grid, fund, prices = _frames([stale, nocfo, neg_eq], days, ["A", "B", "C"])
    out = fundamental_features(grid, fund, prices).sort("ticker")
    assert all(out.filter(pl.col("ticker") == "A")[c][0] is None for c in FUND_COLS)
    assert (
        out.filter(pl.col("ticker") == "B")["f_cfy"][0] is None
        and out.filter(pl.col("ticker") == "B")["f_ey"][0] is not None
    )
    assert out.filter(pl.col("ticker") == "C")["f_roe"][0] is None  # return on negative equity is meaningless


def test_ranking_is_per_day_and_bounded() -> None:
    days = [date(2020, 3, 2), date(2020, 3, 3)]
    rows = [_fund(t, date(2020, 2, 1), net_income_ttm=float(i * 10)) for i, t in enumerate("ABCDE")]
    grid, fund, prices = _frames(rows, days, list("ABCDE"))
    out = fundamental_features(grid, fund, prices)
    for d in days:
        r = sorted(out.filter(pl.col("date") == d)["f_ey"].to_list())
        assert r == pytest.approx([-0.5, -0.25, 0.0, 0.25, 0.5])
''',
    'docs/fund_dev_results.json': r'''{
  "yearly": {
    "F0": {
      "2013": 0.06261454326743818,
      "2014": 0.016909100979622223,
      "2015": 0.026958009359346537,
      "2016": 0.015151578171688327,
      "2017": 0.0163455478586442,
      "2018": 0.023474022822893955,
      "2019": 0.008662378280652477
    },
    "F1": {
      "2013": -0.01798781156234548,
      "2014": -0.024653240030292695,
      "2015": 0.024489332640244374,
      "2016": 0.0008288193451702337,
      "2017": 0.011208396741491052,
      "2018": 0.017555138166646264,
      "2019": 0.03372436008827519
    },
    "F2": {
      "2013": 0.022289024908290732,
      "2014": 0.01763036534446162,
      "2015": 0.02986601369324677,
      "2016": 0.01038528531569053,
      "2017": 0.015316297339526448,
      "2018": 0.039657361686275976,
      "2019": 0.03131086617175151
    }
  },
  "mean_ic": {
    "F0": 0.02452016625676637,
    "F1": 0.006131569332313599,
    "F2": 0.02367192674690804
  },
  "decision": {
    "years": 7,
    "mean_gain": -0.0005228523258631844,
    "years_better": 4,
    "adopt": false
  },
  "F2_minus_F0": {
    "mean": -0.0008482395098583322,
    "low": -0.011696699954259239,
    "high": 0.009506239526431794,
    "p_value": 0.56425,
    "n": 349.0
  },
  "F1_minus_F0": {
    "mean": -0.018388596924452775,
    "low": -0.037926474072457625,
    "high": 0.0009007667101375947,
    "p_value": 0.969,
    "n": 349.0
  },
  "F2_minus_F1": {
    "mean": 0.01754035741459444,
    "low": 0.003366687811361714,
    "high": 0.03117544599201244,
    "p_value": 0.006,
    "n": 349.0
  },
  "coverage": {
    "2013": 0.9021781734699591,
    "2014": 0.9115814292932128,
    "2015": 0.9166212236885156,
    "2016": 0.9258751206625007,
    "2017": 0.9203389830508475,
    "2018": 0.9331870275542551,
    "2019": 0.9425292675026606
  }
}''',
    'arena/lab.py': r'''"""Model Lab: develop better models on DEVELOPMENT data only (up to 2014), with a strict protocol.

Rules (written before any result was seen, see docs/EXPERIMENTS.md):
  * Only rows dated up to 2014-12-31 are ever loaded here. The 2015-2025 scenarios are the final exam.
  * Every variant is trained walk-forward: for each test year the model is trained only on data that ended
    30 days + 20 label-days before that year began (same honesty rule as the Arena).
  * Stocks are only scored on dates they were really S&P 500 members (`in_sp500`).
  * Every variant that is run is logged, so the final statistics can be corrected for how many were tried.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

from arena.precompute import ArenaConfig, training_cutoff

DEV_END = date(2014, 12, 31)
TEST_YEARS = tuple(range(2005, 2015))
HORIZON = 20
STEP = 5  # model scoring every 5th trading date: labels overlap for 20 days, so daily rows add little information

NON_FEATURE = {"date", "ticker", "open", "high", "low", "close", "volume", "in_sp500"}
# columns that contain (or are built from) the future; they must never be model inputs
LABEL_COLUMNS = {
    "label",
    "tb_raw_label",
    "barrier_return",
    "touch_days",
    "sample_weight",
    "excess_barrier_return",
    "fwd",
    "fwd_ex",
    "y_rank",
}
MAX_PLAUSIBLE_IC = 0.25  # real daily stock models score about 0.02-0.08; anything near this is a leak


# ----------------------------------------------------------------------------------------------
# Data cleaning and features
# ----------------------------------------------------------------------------------------------
def clean_bars(df: pl.DataFrame, jump: float = 1.0, revert: float = 0.5) -> pl.DataFrame:
    """Drop obviously bad bars: non-positive prices, and one-day spikes (>100% move) that are undone the next day."""
    d = df.filter(pl.col("close").is_not_null() & pl.col("close").is_finite() & (pl.col("close") > 0)).sort(
        ["ticker", "date"]
    )
    prev = pl.col("close").shift(1).over("ticker")
    nxt = pl.col("close").shift(-1).over("ticker")
    spike = ((pl.col("close") / prev - 1).abs() > jump) & ((nxt / prev - 1).abs() < revert)
    return d.filter(~spike.fill_null(False))


def extra_features(df: pl.DataFrame) -> pl.DataFrame:
    """A few classic, strictly causal return-based features (momentum, reversal, distance from the high)."""
    c = pl.col("close")
    g = c.shift(1).over("ticker")
    lr = (c / g).log()
    return df.with_columns(
        (c.shift(21).over("ticker") / c.shift(252).over("ticker") - 1).alias("x_mom_12_1"),
        (c.shift(21).over("ticker") / c.shift(126).over("ticker") - 1).alias("x_mom_6_1"),
        (c / c.shift(21).over("ticker") - 1).alias("x_rev_1m"),
        (c / c.rolling_max(252, min_samples=60).over("ticker") - 1).alias("x_dist_high_252"),
        (lr.rolling_std(20, min_samples=10).over("ticker") / lr.rolling_std(60, min_samples=30).over("ticker")).alias(
            "x_vol_ratio"
        ),
    )


def rank_normalise(df: pl.DataFrame, cols: list[str]) -> pl.DataFrame:
    """Per-date percentile rank in [-0.5, 0.5] of each column (removes drift in feature scale across years)."""
    n = (pl.len().over("date") - 1).clip(lower_bound=1)
    return df.with_columns([((pl.col(c).rank("average").over("date") - 1) / n - 0.5).alias(f"rn_{c}") for c in cols])


def add_targets(df: pl.DataFrame, horizon: int = HORIZON) -> pl.DataFrame:
    """Forward `horizon`-day return, its cross-sectional excess, and its percentile rank (all among index members)."""
    fwd = (pl.col("close").shift(-horizon).over("ticker") / pl.col("close") - 1).alias("fwd")
    d = df.with_columns(fwd)
    d = d.with_columns((pl.col("fwd") - pl.col("fwd").mean().over("date")).alias("fwd_ex"))
    n = (pl.col("fwd").is_not_null().sum().over("date") - 1).clip(lower_bound=1)
    return d.with_columns(((pl.col("fwd").rank("average").over("date") - 1) / n).alias("y_rank"))


def build_dev_frame(
    prices_long: pl.DataFrame,
    feat_cfg: dict[str, Any],
    train_cfg: dict[str, Any],
    end: date = DEV_END,
    chunk: int = 120,
    log: Callable[[str], None] = print,
) -> tuple[pl.DataFrame, list[str]]:
    """Daily member-only frame up to `end`, with features, targets and the triple-barrier label. Hard-capped at `end`."""
    from features.cross_sectional import compute_cross_sectional_features
    from features.microstructure import compute_microstructure_features
    from features.technical import compute_technical_features
    from simulation.labeling import compute_triple_barrier_labels

    d = prices_long.filter(pl.col("date") <= end).select(*sorted(NON_FEATURE & set(prices_long.columns), key=str))
    d = clean_bars(d)
    tickers = sorted(d["ticker"].unique().to_list())
    parts = []
    for i in range(0, len(tickers), chunk):
        sub = d.filter(pl.col("ticker").is_in(tickers[i : i + chunk]))
        raw = sub.select("date", "ticker", "open", "high", "low", "close", "volume")
        f = compute_technical_features(raw, feat_cfg["technical"])
        f = compute_microstructure_features(f, feat_cfg["microstructure"])
        f = extra_features(f)
        f = f.join(sub.select("date", "ticker", "in_sp500"), on=["date", "ticker"], how="left")
        f = f.filter(pl.col("in_sp500")).drop("in_sp500")
        float_cols = [
            c for c in f.columns if f[c].dtype == pl.Float64 and c not in ("open", "high", "low", "close", "volume")
        ]
        parts.append(f.with_columns([pl.col(c).cast(pl.Float32) for c in float_cols]))
        log(f"  features {min(i + chunk, len(tickers))}/{len(tickers)} tickers")
    df = pl.concat(parts, how="diagonal_relaxed").sort(["ticker", "date"])
    df = compute_cross_sectional_features(df, feat_cfg.get("cross_sectional", {}))
    pre_label_columns = set(df.columns)  # features are chosen BEFORE any label column exists
    tb = train_cfg["labels"]["triple_barrier"]
    df = compute_triple_barrier_labels(
        df, pt_mult=tb["pt_sl"][0], sl_mult=tb["pt_sl"][1], max_holding_days=tb["max_holding_days"], excess_return=True
    )
    df = add_targets(df.sort(["ticker", "date"]))
    skip = {"obv", "vwap", "bb_middle", "bb_upper", "bb_lower"}  # depend on where the history starts
    feature_cols = [
        c
        for c in df.columns
        if c in pre_label_columns
        and c not in NON_FEATURE
        and c not in skip
        and not c.startswith("x_")
        and df[c].dtype in (pl.Float64, pl.Float32, pl.Int64)
    ]
    assert not set(feature_cols) & LABEL_COLUMNS, "a label-derived column leaked into the features"
    return df.sort(["date", "ticker"]), feature_cols


# ----------------------------------------------------------------------------------------------
# Variants and walk-forward evaluation
# ----------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Variant:
    name: str
    target: str  # "binary" (triple-barrier label) or "rank" (cross-sectional percentile of the 20-day return)
    extra: bool = False  # add the x_* momentum / reversal features
    rank_norm: bool = False  # per-date rank-normalise every feature
    params: dict[str, Any] = field(default_factory=dict)


LGBM_BASE = {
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


def feature_matrix(df: pl.DataFrame, feature_cols: list[str], v: Variant) -> tuple[np.ndarray, list[str]]:
    cols = list(feature_cols)
    if v.extra:
        cols += [c for c in df.columns if c.startswith("x_")]
    if v.rank_norm:
        df = rank_normalise(df, cols)
        cols = [f"rn_{c}" for c in cols]
    keep_nan = [c for c in cols if c.startswith("f_") or c.startswith("rn_f_")]  # fundamentals: missing stays missing
    dense = [c for c in cols if c not in keep_nan]
    parts = []
    if dense:
        parts.append(df.select(dense).fill_null(0.0).fill_nan(0.0).to_numpy().astype(np.float32))
    if keep_nan:
        parts.append(df.select([pl.col(c).cast(pl.Float32) for c in keep_nan]).to_numpy().astype(np.float32))
    x = np.hstack(parts) if len(parts) > 1 else parts[0]
    return x, dense + keep_nan


def walk_forward(
    df: pl.DataFrame,
    feature_cols: list[str],
    v: Variant,
    years: tuple[int, ...] = TEST_YEARS,
    cfg: ArenaConfig | None = None,
    log: Callable[[str], None] = print,
    step: int = STEP,
    calendar: np.ndarray | None = None,
) -> pl.DataFrame:
    """Out-of-sample predictions for each test year, using only data that ended before that year (minus embargo)."""
    import lightgbm as lgb

    cfg = cfg or ArenaConfig()
    dates_all = df["date"].unique().sort()
    keep_dates = dates_all.gather_every(step)
    d = df.filter(pl.col("date").is_in(keep_dates.implode()))
    # features that depend on the whole day's cross-section must be built BEFORE subsampling; df already has them
    d = d.sort(["date", "ticker"])
    x, _ = feature_matrix(d, feature_cols, v)
    dates = d["date"].to_numpy().astype("datetime64[D]")
    all_dates = calendar if calendar is not None else dates_all.to_numpy().astype("datetime64[D]")
    target = d["label"].cast(pl.Float64).to_numpy() if v.target == "binary" else d["y_rank"].cast(pl.Float64).to_numpy()
    out = []
    for year in years:
        cut = training_cutoff(all_dates, date(year, 1, 1), cfg)
        if cut is None:
            continue
        tr = (dates <= cut) & ~np.isnan(target)
        te = (dates >= np.datetime64(date(year, 1, 1), "D")) & (dates <= np.datetime64(date(year, 12, 31), "D"))
        if tr.sum() < 5000 or not te.any():
            continue
        params = {**LGBM_BASE, **v.params}
        if v.target == "binary":
            m = lgb.LGBMClassifier(**params).fit(x[tr], target[tr].astype(int))
            pred = np.asarray(m.predict_proba(x[te]))[:, 1]
        else:
            m = lgb.LGBMRegressor(**params).fit(x[tr], target[tr])
            pred = np.asarray(m.predict(x[te]))
        out.append(d.filter(pl.Series(te)).select("date", "ticker", "fwd_ex").with_columns(pl.Series("pred", pred)))
        log(f"    {v.name} {year}: trained on {int(tr.sum()):,} rows up to {cut}")
    result = pl.concat(out) if out else pl.DataFrame()
    if result.height:
        check_not_leaky(result)
    return result


def check_not_leaky(preds: pl.DataFrame) -> None:
    """Tripwire: an IC this high on stock returns means the future got into the features."""
    ic = daily_rank_ic(preds)
    if len(ic) and abs(float(ic.mean())) > MAX_PLAUSIBLE_IC:
        raise RuntimeError(f"mean IC {ic.mean():.3f} is not plausible for stocks: check the features for leakage")


def daily_rank_ic(preds: pl.DataFrame) -> pd.Series:
    """Spearman correlation between prediction and the next-20-day excess return, one value per date."""
    rows = {}
    p = preds.drop_nulls(subset=["fwd_ex", "pred"])
    for (dt,), g in p.group_by("date"):
        if g.height >= 30:
            rows[dt] = pd.Series(g["pred"].to_numpy()).corr(pd.Series(g["fwd_ex"].to_numpy()), method="spearman")
    return pd.Series(rows).sort_index()


def top_quintile_excess(preds: pl.DataFrame) -> pd.Series:
    """Average 20-day excess return of the top 20% by prediction, per date (gross, before costs)."""
    p = preds.drop_nulls(subset=["fwd_ex", "pred"]).with_columns(
        (pl.col("pred").rank("ordinal", descending=True).over("date") / pl.len().over("date")).alias("_q")
    )
    t = p.filter(pl.col("_q") <= 0.2).group_by("date").agg(pl.col("fwd_ex").mean()).sort("date")
    return pd.Series(t["fwd_ex"].to_numpy(), index=t["date"].to_list())


# ----------------------------------------------------------------------------------------------
# Portfolio construction (run on the winning signal only)
# ----------------------------------------------------------------------------------------------
def portfolio_signals(
    preds: pl.DataFrame,
    k: int,
    every: int,
    buffer: int | None = None,
    universe: list[str] | None = None,
) -> pl.DataFrame:
    """+1 for the top-k, -1 (exit) for the rest, on every `every`-th scoring date.

    A ticker with no prediction on a rebalance date (it left the index) gets an exit signal, so no position is ever
    left behind in a stock that is no longer investable. With `buffer`, a held stock is kept until its rank falls
    below `buffer` (signal 0 = hold), which cuts turnover caused by tiny rank changes.
    """
    p = preds.select("date", "ticker", "pred").sort(["date", "ticker"])
    p = p.with_columns(pl.col("pred").rank("ordinal", descending=True).over("date").alias("_rk"))
    dates = p["date"].unique().sort().gather_every(every)
    tickers = pl.Series("ticker", sorted(set(universe) if universe else set(p["ticker"].to_list())))
    grid = pl.DataFrame({"date": dates}).join(pl.DataFrame({"ticker": tickers}), how="cross")
    g = grid.join(p.select("date", "ticker", "_rk"), on=["date", "ticker"], how="left")
    exit_rank = k if buffer is None else buffer
    sig = (
        pl.when(pl.col("_rk").is_null())
        .then(-1.0)
        .when(pl.col("_rk") <= k)
        .then(1.0)
        .when(pl.col("_rk") > exit_rank)
        .then(-1.0)
        .otherwise(0.0)
        .alias("signal")
    )
    return g.select("date", "ticker", sig)


def equal_weight_benchmark(prices: pl.DataFrame) -> pd.Series:
    """Daily return of holding every index member equally (no costs): the fair yardstick for a stock picker."""
    wide = prices.pivot(on="ticker", index="date", values="close").sort("date")
    idx = pd.to_datetime(wide["date"].to_list())
    px = pd.DataFrame(wide.drop("date").to_numpy(), index=idx)
    ret = px.pct_change(fill_method=None).mean(axis=1)
    ret.iloc[0] = 0.0
    return ret.fillna(0.0)
''',
    'docs/EXPERIMENTS.md': r'''# Experiments log (Model Lab)

## Pre-registration (written BEFORE any development result was seen)
**Goal:** a stronger stock-ranking model than the current one (average rank IC about 0.046 on the 2015-2025 scenarios).

**Data and honesty rules**
- Development data: S&P 500 ever-members from 2000, Yahoo prices, only rows dated up to **2014-12-31**.
  The 2015-2025 scenarios are the final exam and are not touched until the design is frozen.
- Walk-forward: test years 2005-2014. For each test year the model is trained only on data that ended 30 days plus
  20 label-days before that year began. Stocks are scored only on dates they were index members.
- Scoring uses every 5th trading date (labels look 20 days ahead, so daily rows add little new information).
- Model family for development: LightGBM only (fast). The final test also reruns CatBoost and XGBoost.

**Signal variants (all of them will be run and reported, none dropped):**
| id | target | features |
|---|---|---|
| V0 | triple-barrier label (current) | current 46 features |
| V1 | cross-sectional rank of the 20-day return | current features |
| V2 | rank of the 20-day return | + 5 momentum / reversal features |
| V3 | rank of the 20-day return | + 5 extra features, every feature rank-normalised per date |

**Primary criterion (fixed now):** highest mean daily rank IC across 2005-2014, and the winner must have a positive IC in at
least 7 of the 10 test years. If no variant beats V0 by at least 0.005 IC, V0 stays and we say so.
**Secondary:** average 20-day excess return of the top quintile (gross).

**Portfolio variants (run later, on the winning signal only):** top 10 / 25 stocks, rebalance every 5 / 10 / 20 days,
with and without a rank buffer. Chosen by net return vs the equal-weight index members in 2005-2014.

**Freeze rule:** after the dev choice, the configuration is committed, and only then run once on the 2015-2025 scenarios.
Every variant that was run is counted below, and the final significance statistics must account for that number.

## Results (development data, test years 2005-2014)

### Signal variants (rule fixed in advance)
| id | target | features | mean rank IC | years with IC > 0 | top-fifth extra return per 20 days | IC gain vs V0 (95% range, luck chance) |
|---|---|---|---|---|---|---|
| V0 | triple-barrier label (current) | 44 current | 0.0308 | 8 of 10 | 0.65% | - |
| V1 | 20-day return rank | 44 current | 0.0401 | 9 of 10 | 0.69% | +0.0093 (-0.0016 to +0.0203, 0.045) |
| **V2** | 20-day return rank | + 5 extra | **0.0416** | 9 of 10 | 0.71% | **+0.0108 (+0.0003 to +0.0212, 0.021)** |
| V3 | 20-day return rank | + 5 extra, rank-normalised | 0.0366 | 8 of 10 | 0.60% | +0.0058 |

**Winner by the pre-registered rule: V2** (highest IC, 9 of 10 positive years, beats V0 by more than 0.005).
Honest reading: most of the gain comes from switching the target to the cross-sectional rank (V1). The 5 extra features add
only +0.0015 (luck chance 0.13, not significant) and per-date rank-normalising hurt. Counting the 4 variants tried, the
improvement over V0 is real but borderline; the signal itself remains small (IC about 0.04).

### Portfolio variants on the V2 signal
| top-k | rebalance every | rank buffer | net return / yr | extra vs equal-weight / yr | 95% range | Sharpe | worst drawdown |
|---|---|---|---|---|---|---|---|
| 10 | 5 days | no | 36.3% | 27.2% | 7.0% to 46.0% | 0.89 | -80% |
| 10 | 5 days | yes | 33.6% | 24.0% | 6.7% to 40.0% | 0.87 | -78% |
| 10 | 10 days | no | 39.7% | 29.5% | 10.3% to 48.9% | 0.94 | -76% |
| 10 | 10 days | yes | 40.7% | 29.0% | 12.0% to 45.4% | 0.99 | -69% |
| 10 | 20 days | no | 29.7% | 20.9% | 5.1% to 36.8% | 0.81 | -73% |
| 10 | 20 days | yes | 28.9% | 19.3% | 4.7% to 33.4% | 0.81 | -72% |
| 25 | 5 days | no | 26.8% | 15.7% | 5.0% to 26.2% | 0.82 | -68% |
| 25 | 5 days | yes | 28.8% | 16.6% | 7.1% to 26.3% | 0.89 | -62% |
| 25 | 10 days | no | 28.9% | 17.3% | 6.2% to 27.4% | 0.87 | -67% |
| 25 | 10 days | yes | 26.2% | 14.6% | 4.7% to 23.7% | 0.83 | -69% |
| 25 | 20 days | no | 25.1% | 14.3% | 4.6% to 24.8% | 0.79 | -63% |
| 25 | 20 days | yes | 24.7% | 13.7% | 4.0% to 23.7% | 0.79 | -64% |

Benchmark: equal-weight of all index members with data, 13.1% a year. Costs: the repo cost model (about 15 bps per side).

**These portfolio numbers must NOT be read as performance.** The development data only contains stocks that survived to 2026
(coverage of true index members was 46% in 2000 and 65% in 2010). Companies that went bankrupt in 2008-09 are missing, so a
strategy that likes volatile stocks looks far better than it could have been (an 80% drawdown alongside +30% a year is the
tell-tale). They also cannot be used to choose between portfolio rules, because the bias favours concentrated, high-risk
picks.

### Deviation from the pre-registration (stated openly)
The plan said to choose the portfolio rule by net return in 2005-2014. Seeing the result above, that rule is unreliable, so
the portfolio rule is instead fixed on principle: **top 25 stocks (diversified), rebalance every 10 trading days, keep a stock
until its rank falls below 50** (fewer trades, lower costs). It sits in the middle of the grid, so it is not the best-looking
cell.

### Bugs found while doing this (all fixed, with regression tests)
1. **Label leak in the lab (mine):** two columns made by the label function were fed to the model as features and gave an
   impossible IC of 0.84. Caught by the plausibility check; now an assertion, a test, and an automatic tripwire (IC > 0.25).
   The main notebook and the Arena choose features before labeling and were never affected.
2. **Engine bug on stale prices:** a stock whose prices stop earned a phantom positive return every day, because the open and
   close were filled separately. Fixed in `simulation/engine.py` with a regression test. Arena results are unaffected (no
   missing prices in any of the 11 windows).
3. **Positions left behind in stocks that left the index:** now sold on the next rebalance.

### Frozen configuration for the final test (2015-2025 scenarios, run once)
- Target: cross-sectional rank of the 20-day return (regression). Features: the 44 current ones plus the 5 `x_*` features.
- Models: LightGBM, CatBoost, XGBoost and their average; retrained for every scenario using only earlier data.
- Universe: S&P 500 members at the time (`in_sp500`); benchmark: equal-weight of the same members; random-picker control.
- Portfolio: top 25, rebalance every 10 days, rank buffer 50, repo cost model, with a commission-free sensitivity.
- The current recipe (V0 target and features) is run on the SAME universe and rules as the fair comparison.
- Configurations tried before freezing: 4 signal variants + 12 portfolio variants = **16** (plus one invalid, leaky run that
  was discarded and is disclosed here). The final significance statistics must be corrected for this count.


## Final test: the one-shot run on the 2015-2025 scenarios (result: improvement NOT confirmed)
Run exactly as frozen above, once. 11 scenarios, every model retrained with only earlier data (all out-of-sample), S&P 500
members at the time, top 25, rebalance every 10 days, rank buffer 50, repo cost model, 200 random pickers per scenario under
the same rules. Files: `results_v2/` (view it in the app: sidebar, "Results set").

| scenario | equal-weight members | random picker (median) | current recipe (v1) | new recipe (v2) | v2 beats % of random pickers |
|---|---|---|---|---|---|
| 2015-16 China / oil | -14.3% | -16.8% | -16.2% | -15.8% | 66 |
| Calm 2017 | +20.9% | +11.8% | +16.1% | +19.9% | 98 |
| Feb 2018 vol spike | -5.8% | -7.9% | -1.7% | -3.2% | 98 |
| Q4 2018 | -13.4% | -13.5% | -15.5% | -14.3% | 36 |
| COVID 2020 | -12.3% | -15.2% | -17.5% | -16.9% | 36 |
| 2021 bull | +30.5% | +21.9% | +53.0% | +36.2% | 98 |
| 2022 bear | -19.7% | -23.3% | -28.1% | -23.6% | 46 |
| Mar 2023 banks | -3.1% | +0.4% | -1.4% | +2.0% | 82 |
| AI rally 2023-24 | +22.7% | +13.5% | +21.3% | +16.4% | 73 |
| Aug 2024 yen carry | +7.0% | +5.0% | +6.2% | +6.1% | 65 |
| 2025 tariff shock | +1.1% | -1.4% | +6.3% | +8.9% | 100 |

**Statistics (all 11 scenarios stitched together, block bootstrap):**
- **New recipe vs current recipe:** -0.6% a year (95% range -6.1% to +4.9%, luck chance 0.58). The new recipe won 7 of 11
  scenarios (coin-flip test 0.27). The improvement seen on development data did NOT carry over.
- **New recipe (v2 Ensemble) vs equal-weight members:** +1.8% a year (95% range -7.9% to +10.8%), luck chance 0.36; after
  correcting for the 16 configurations tried it is 1.0. Reality check across the 5 real models: p = 0.42. Not proven.
- **Versus random pickers (same rules and costs):** v2 LightGBM and v2 XGBoost beat the median random picker in 9 of 11
  scenarios (coin-flip p = 0.033 each), the v2 Ensemble in 8 of 11 (0.113). After correcting for 16 tries these are not
  significant either (about 0.5 or higher).
- **Risk:** the models hold 25 stocks and run hotter than the index: volatility 30% vs 22.6%, worst drawdown -59% vs -51%
  on the stitched series. Random pickers trail the equal-weight members by 2.9% a year.

**Conclusion.** With a rank IC of about 0.04, the models carry a small signal, but it is not strong enough to beat holding the
S&P 500 members equally after costs, and the new recipe is not provably better than the current one. This is a normal
outcome for daily price-based stock models, and the framework (point-in-time retraining, luck controls, corrected statistics)
is what makes the answer trustworthy.

**What was NOT done:** the planned commission-free cost sensitivity was not run.

**Rules from here:** the 2015-2025 scenarios have now been used and must not be used to tune anything again. Further ideas
(company fundamentals, longer holding periods, a bigger signal) need new information, and their honest test is forward:
log the weekly signals and judge them on data that did not exist when the model was frozen.


## Step 9: institutional analysis of the final test (describes the results, changes nothing)
The same frozen predictions were re-created (they reproduce the saved daily returns exactly, difference 0.00) and analysed four ways.
Files: `results_v2/analytics.json`, view "Institutional report" in the app, code `arena/analytics.py` and `arena/analytics_run.py`.

**1. Do the stocks the model likes beat the ones it dislikes?** (average extra 20-day return by prediction fifth, all 11 windows)
| model | least liked | most liked | most minus least (95% range) | luck chance |
|---|---|---|---|---|
| v2 LightGBM | -0.18% | +0.28% | **+0.46% (+0.02% to +0.88%)** | 0.021 |
| v2 CatBoost | +0.06% | +0.05% | -0.01% (-0.56% to +0.51%) | 0.52 |
| v2 XGBoost | -0.08% | +0.13% | +0.22% (-0.28% to +0.74%) | 0.20 |
| v2 Ensemble | -0.05% | +0.14% | +0.19% (-0.30% to +0.67%) | 0.23 |
| v1 Ensemble (current) | -0.09% | +0.21% | +0.30% (-0.34% to +0.99%) | 0.18 |
Only LightGBM rises steadily across the fifths. With five models looked at, a luck chance of 0.021 corresponds to about 0.10
after correction, so it is suggestive, not proven.

**2. Costs** (yearly return versus the equal-weight members; v2 Ensemble): before costs +4.5%, commission-free broker +3.7%,
repo cost model +1.8% (95% range -8.6% to +10.5%). The commission-free sensitivity planned earlier is now done. Costs matter but
do not change the verdict.

**3. Where the returns come from** (daily returns regressed on market, momentum, short-term reversal, low volatility):
the models carry market beta of about 1.0 plus tilts toward volatile stocks (low-vol loading -0.13 to -0.25) and recent losers
(reversal +0.06 to +0.18). Left over after the styles ("alpha"): v2 Ensemble +2.3% a year (95% range -4.9% to +9.1%, luck chance
0.24); best case v2 XGBoost +4.5% (-2.3% to +11.4%, 0.09); the random pickers show -2.7%. Nothing left over is distinguishable from zero.
Caveat: the style factors are gross, rebalanced daily, and built on a survivor-biased universe, so their sizes are indicative only.

**4. Risk** (against holding all members equally): v2 Ensemble beta 1.23, volatility 30.0% (index 22.6%), worst drawdown -59% (index
-51%), tracking error 12.4%, information ratio +0.15; it gained 1.18x the index on up days and lost 1.17x on down days, so the extra
return came with proportional extra risk and no downside protection.

**Reading.** The portfolios earn slightly more than the index mainly by taking more market and style risk. A small pure
stock-picking signal may exist (LightGBM), but this data cannot prove it. This is the honest institutional summary of the project.
Note: the windows are crisis-heavy by design, so the annualised return of the benchmark over them (about 0%) is not a long-run market figure.


## Step 10: do company fundamentals add accuracy? (result: NO, stopped by the pre-registered rule)
Rules: `docs/PREREG_FUNDAMENTALS.md` (written before any SEC data was seen). Data: SEC XBRL, usable the day after filing, first filed
value only, trailing twelve months, split-adjusted. 606 of 608 companies have data; 90-94% of member-days had usable fundamentals in 2013-2019.
Known gaps: 6 companies that re-organised under new SEC identities have truncated history (APA, CI, XOM, DIS, BLK, NAVI); XOM has none
before 2026. Spot checks (AAPL, MSFT) match the filings.

Development only (data up to 2019-12-31, walk-forward, test years 2013-2019, LightGBM, 20-day rank target):
| variant | features | mean rank IC | years with IC above zero |
|---|---|---|---|
| F0 | price features (current v2) | +0.0245 | 7 of 7 |
| F1 | fundamentals only | +0.0061 | 5 of 7 |
| F2 | price + fundamentals | +0.0237 | 7 of 7 |

By year, F0: 2013 +0.063, 2014 +0.017, 2015 +0.027, 2016 +0.015, 2017 +0.016, 2018 +0.023, 2019 +0.009. F2: +0.022, +0.018, +0.030,
+0.010, +0.015, +0.040, +0.031.
- F2 minus F0: -0.0008 (95% range -0.0117 to +0.0095, luck chance 0.56); F2 was better in 4 of 7 years.
- **Rule: adopt F2 only if it beats F0 by at least 0.005 IC and wins at least 5 of 7 years. It did neither, so it is NOT adopted and the
  2020-onward confirmation was NOT run.**
- Fundamentals alone carry a weak signal (+0.006) and add nothing once price features are present (F2 minus F1 = +0.0175 only because F1 is so weak).
- Sensitivity: with 7 years, differences smaller than about 0.012 IC cannot be told apart from luck, so "no help" means
  "no help large enough to matter", not "exactly zero".

Why this is plausible: S&P 500 companies are the most analysed stocks in the world; value and quality information is already in their
prices, and daily-to-monthly ranking by fundamentals has historically worked better in smaller, less-covered stocks and at longer horizons.
Note: price-feature IC in 2013-2019 (0.0245) is lower than in 2005-2014 (0.042), consistent with a signal that is weak and fading.

**What this closes:** inside the frozen design (S&P 500 members, 20-day horizon, daily-bar features) the obvious extra information
source did not improve accuracy. Further ideas (smaller stocks, 60-120 day horizons, earnings revisions or news data) would each need
new data and a new pre-registered test. The live forward test is unchanged.
''',
}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def main() -> int:
    root = Path.cwd()
    if not (root / "arena" / "fundamentals.py").exists():
        print("ERROR: arena/fundamentals.py not found. Run from the repo root after Step 10a is merged (git pull).")
        return 1
    problems = [f"{n} already exists" for n in NEW if (root / n).exists()]
    for name, expected in EXPECTED.items():
        path = root / name
        if not path.exists():
            problems.append(f"{name} is missing")
        elif _sha(path) != expected:
            problems.append(f"{name} differs from the expected version (was it edited?)")
    if problems:
        print("NOTHING WAS CHANGED. Problems:")
        for p in problems:
            print("  -", p)
        print("\nSend this output to Claude.")
        return 1
    for name, content in FILES.items():
        path = root / name
        if path.exists():
            shutil.copy2(path, path.with_name(path.name + ".bak_step10b"))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8", newline="\n")
        print("wrote", name)
    print("\nNext: python -m pytest -q ; python -m ruff check .")
    return 0


if __name__ == "__main__":
    sys.exit(main())
