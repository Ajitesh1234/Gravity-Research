"""Model Lab: develop better models on DEVELOPMENT data only (up to 2014), with a strict protocol.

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
