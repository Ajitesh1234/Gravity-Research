"""Tests for the Model Lab (development-only data, label-leak protection, walk-forward honesty)."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pytest
import yaml

from arena.lab import (
    LABEL_COLUMNS,
    Variant,
    add_targets,
    build_dev_frame,
    clean_bars,
    daily_rank_ic,
    equal_weight_benchmark,
    extra_features,
    rank_normalise,
    top_quintile_excess,
    walk_forward,
)

ROOT = Path(__file__).resolve().parents[2]


def _bars(
    tickers: list[str], n: int, start: date = date(2000, 1, 3), member: bool = True, seed: int = 0
) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=n)
    rows = []
    for t in tickers:
        px = 50.0
        for d in dates:
            ret = rng.normal(0.0003, 0.015)
            o = px
            px = px * (1 + ret)
            rows.append(
                {
                    "date": d.date(),
                    "ticker": t,
                    "open": o,
                    "high": max(o, px) * 1.005,
                    "low": min(o, px) * 0.995,
                    "close": px,
                    "volume": float(rng.integers(5e5, 2e6)),
                    "in_sp500": member,
                }
            )
    return pl.DataFrame(rows)


def test_clean_bars_drops_reverting_spikes_but_keeps_real_moves() -> None:
    df = _bars(["A"], 30)
    close = df["close"].to_list()
    close[10] = close[9] * 3.5  # one-day spike, back to normal the next day: a data error
    close[20:] = [c * 2.5 for c in close[20:]]  # a persistent jump: kept (it could be real)
    out = clean_bars(df.with_columns(pl.Series("close", close)))
    assert out.height == df.height - 1
    assert df["date"][10] not in out["date"].to_list()
    assert df["date"][20] in out["date"].to_list()


def test_clean_bars_drops_non_positive_prices() -> None:
    df = _bars(["A"], 10).with_columns(
        pl.when(pl.col("date") == pl.col("date").min()).then(0.0).otherwise(pl.col("close")).alias("close")
    )
    assert clean_bars(df).height == 9


def test_extra_features_formulas() -> None:
    dates = pd.bdate_range("2020-01-01", periods=300)
    df = pl.DataFrame(
        {"date": [d.date() for d in dates], "ticker": "A", "close": [100.0 * 1.01**i for i in range(300)]}
    )
    out = extra_features(df)
    assert out["x_rev_1m"][299] == pytest.approx(1.01**21 - 1)
    assert out["x_mom_12_1"][299] == pytest.approx(1.01**231 - 1)  # close[278] / close[47] - 1
    assert out["x_dist_high_252"][299] == pytest.approx(0.0)  # always at its high
    assert out["x_mom_12_1"][100] is None  # not enough history yet: no value instead of a guess


def test_rank_normalise_is_per_date_and_bounded() -> None:
    df = pl.DataFrame(
        {
            "date": [date(2020, 1, 1)] * 4 + [date(2020, 1, 2)] * 4,
            "ticker": list("ABCD") * 2,
            "f": [1.0, 2, 3, 4, 40, 30, 20, 10],
        }
    )
    r = rank_normalise(df, ["f"])["rn_f"].to_list()
    assert r[:4] == pytest.approx([-0.5, -1 / 6, 1 / 6, 0.5])
    assert r[4:] == pytest.approx([0.5, 1 / 6, -1 / 6, -0.5])


def test_targets_are_forward_looking_and_cross_sectional() -> None:
    df = _bars(["A", "B", "C"], 60).sort(["ticker", "date"])
    t = add_targets(df, horizon=20)
    a = t.filter(pl.col("ticker") == "A").sort("date")
    assert a["fwd"][0] == pytest.approx(a["close"][20] / a["close"][0] - 1)
    assert a["fwd"][-1] is None  # the last rows have no future yet
    mid = t.filter(pl.col("date") == t["date"].unique().sort()[5])
    assert mid["fwd_ex"].mean() == pytest.approx(0.0, abs=1e-12)
    assert mid["y_rank"].min() == 0.0 and mid["y_rank"].max() == 1.0


def test_dev_frame_is_capped_member_only_and_label_safe() -> None:
    feat = yaml.safe_load((ROOT / "configs" / "features.yaml").read_text())
    train = yaml.safe_load((ROOT / "configs" / "training.yaml").read_text())
    prices = pl.concat([_bars([f"M{i}" for i in range(8)], 420, seed=1), _bars(["OUT"], 420, member=False, seed=2)])
    end = date(2001, 6, 29)
    frame, cols = build_dev_frame(prices, feat, train, end=end, log=lambda _m: None)
    assert frame["date"].max() <= end  # nothing after the development end date is ever loaded
    assert "OUT" not in frame["ticker"].to_list()  # only index members are used
    assert not set(cols) & LABEL_COLUMNS  # no label-derived column is a model input
    assert not any(c.startswith("x_") for c in cols)  # extras are added explicitly by a variant
    assert {"fwd_ex", "y_rank", "label"} <= set(frame.columns)


def test_rank_ic_and_top_quintile() -> None:
    rng = np.random.default_rng(0)
    rows = []
    for d in pd.bdate_range("2020-01-01", periods=5):
        r = rng.normal(0, 0.05, 50)
        for i in range(50):
            rows.append({"date": d.date(), "ticker": f"T{i}", "fwd_ex": r[i], "pred": r[i]})
    perfect = pl.DataFrame(rows)
    assert daily_rank_ic(perfect).mean() == pytest.approx(1.0)
    assert top_quintile_excess(perfect).mean() > 0.04
    noise = perfect.with_columns(pl.Series("pred", rng.normal(size=perfect.height)))
    assert abs(daily_rank_ic(noise).mean()) < 0.2


def test_equal_weight_benchmark() -> None:
    dates = [date(2020, 1, 1) + timedelta(days=i) for i in range(3)]
    df = pl.DataFrame(
        {"date": dates * 2, "ticker": ["A"] * 3 + ["B"] * 3, "close": [100.0, 110.0, 121.0, 100.0, 100.0, 100.0]}
    )
    b = equal_weight_benchmark(df)
    assert b.iloc[0] == 0.0 and b.iloc[1] == pytest.approx(0.05) and b.iloc[2] == pytest.approx(0.05)


def _synthetic_walk_forward_frame(leak: bool) -> pl.DataFrame:
    pytest.importorskip("lightgbm")
    rng = np.random.default_rng(3)
    dates = pd.bdate_range("2000-01-03", periods=1700)
    tickers = [f"T{i}" for i in range(40)]
    n = len(dates) * len(tickers)
    fwd_ex = rng.normal(0, 0.05, n)
    df = pl.DataFrame(
        {
            "date": pl.Series([d.date() for d in dates for _ in tickers], dtype=pl.Date),
            "ticker": np.tile(tickers, len(dates)),
            "f1": rng.normal(size=n),
            "f2": fwd_ex + rng.normal(0, 0.001, n) if leak else rng.normal(size=n),  # f2 contains the answer if leaking
            "fwd_ex": fwd_ex,
        }
    )
    df = df.with_columns(
        ((pl.col("fwd_ex").rank("average").over("date") - 1) / (len(tickers) - 1)).alias("y_rank"),
        (pl.col("fwd_ex") > 0).cast(pl.Float64).alias("label"),
    )
    return df


def test_walk_forward_honest_features_give_a_plausible_ic() -> None:
    df = _synthetic_walk_forward_frame(leak=False)
    preds = walk_forward(
        df, ["f1", "f2"], Variant("t", "rank", params={"n_estimators": 20}), years=(2005,), log=lambda _m: None
    )
    assert preds.height > 0
    assert preds["date"].min() >= date(2005, 1, 1) and preds["date"].max() <= date(2005, 12, 31)
    assert abs(daily_rank_ic(preds).mean()) < 0.1


def test_walk_forward_tripwire_catches_a_leaking_feature() -> None:
    df = _synthetic_walk_forward_frame(leak=True)
    with pytest.raises(RuntimeError, match="not plausible"):
        walk_forward(
            df, ["f1", "f2"], Variant("t", "rank", params={"n_estimators": 20}), years=(2005,), log=lambda _m: None
        )
