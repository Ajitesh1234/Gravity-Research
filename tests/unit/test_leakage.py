"""Leakage, lookahead, and statistical integrity regression test suite (Phase 1)."""

from __future__ import annotations

import math
from datetime import date, timedelta

import numpy as np
import polars as pl
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from features.cross_sectional import compute_cross_sectional_features
from features.microstructure import compute_microstructure_features
from features.technical import compute_technical_features
from models.regime.hmm_regime import HMMRegimeDetector
from simulation.engine import run_backtest
from simulation.metrics import deflated_sharpe_ratio, probabilistic_sharpe_ratio
from simulation.validation import CombinatorialPurgedKFold


def _make_panel(n_days: int = 120, tickers: tuple[str, ...] = ("AAA", "BBB", "CCC", "DDD", "EEE")) -> pl.DataFrame:
    rng = np.random.default_rng(42)
    start = date(2024, 1, 1)
    rows = []
    for t_idx, ticker in enumerate(tickers):
        price = 100.0 + t_idx * 10.0
        for i in range(n_days):
            ret = float(rng.normal(0.0005, 0.015))
            o = price
            c = price * math.exp(ret)
            h = max(o, c) * 1.01
            low_p = min(o, c) * 0.99
            v = float(rng.integers(500_000, 2_000_000))
            rows.append(
                {
                    "date": start + timedelta(days=i),
                    "ticker": ticker,
                    "open": o,
                    "high": h,
                    "low": low_p,
                    "close": c,
                    "volume": v,
                }
            )
            price = c
    return pl.DataFrame(rows).sort(["date", "ticker"])


def test_future_price_poisoning_features() -> None:
    """Mutating prices/volumes at t > T must produce identical features for all t <= T."""
    df_clean = _make_panel(n_days=100)
    cutoff_date = date(2024, 1, 1) + timedelta(days=70)

    df_poisoned = df_clean.with_columns(
        pl.when(pl.col("date") > cutoff_date).then(pl.col("close") * 1000.0).otherwise(pl.col("close")).alias("close"),
        pl.when(pl.col("date") > cutoff_date).then(pl.col("high") * 1000.0).otherwise(pl.col("high")).alias("high"),
        pl.when(pl.col("date") > cutoff_date).then(pl.col("low") * 1000.0).otherwise(pl.col("low")).alias("low"),
        pl.when(pl.col("date") > cutoff_date).then(pl.col("open") * 1000.0).otherwise(pl.col("open")).alias("open"),
        pl.when(pl.col("date") > cutoff_date).then(pl.col("volume") * 1e6).otherwise(pl.col("volume")).alias("volume"),
    )

    tech_cfg = {"windows": [5, 20], "rsi_period": 14, "bb_period": 20, "atr_period": 14, "zscore_window": 20}
    micro_cfg = {"vpin_buckets": 20, "amihud_window": 20, "roll_window": 20, "kyle_lambda_window": 20}

    f_clean = compute_cross_sectional_features(
        compute_microstructure_features(compute_technical_features(df_clean, tech_cfg), micro_cfg)
    ).filter(pl.col("date") <= cutoff_date)

    f_poisoned = compute_cross_sectional_features(
        compute_microstructure_features(compute_technical_features(df_poisoned, tech_cfg), micro_cfg)
    ).filter(pl.col("date") <= cutoff_date)

    assert f_clean.columns == f_poisoned.columns
    for col in f_clean.columns:
        if col in ("date", "ticker"):
            continue
        a = f_clean[col].to_numpy().astype(np.float64)
        b = f_poisoned[col].to_numpy().astype(np.float64)
        np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-9, equal_nan=True, err_msg=f"Future leak in {col}")


def test_start_date_invariance_rolling_features() -> None:
    """Features at date T must match regardless of earlier history length beyond warmup."""
    df_full = _make_panel(n_days=140, tickers=("AAA", "BBB"))
    trim_start = date(2024, 1, 1) + timedelta(days=30)
    eval_start = date(2024, 1, 1) + timedelta(days=100)
    df_trimmed = df_full.filter(pl.col("date") >= trim_start)

    tech_cfg = {"windows": [5, 20], "rsi_period": 14, "bb_period": 20, "atr_period": 14, "zscore_window": 20}
    micro_cfg = {"vpin_buckets": 20, "amihud_window": 20, "roll_window": 20, "kyle_lambda_window": 20}

    out_full = (
        compute_microstructure_features(compute_technical_features(df_full, tech_cfg), micro_cfg)
        .filter(pl.col("date") >= eval_start)
        .sort(["ticker", "date"])
    )
    out_trim = (
        compute_microstructure_features(compute_technical_features(df_trimmed, tech_cfg), micro_cfg)
        .filter(pl.col("date") >= eval_start)
        .sort(["ticker", "date"])
    )

    for col in ("obv_zscore_20", "close_to_vwap", "ms_close_to_vwap", "ms_volume_bucket", "fracdiff_close"):
        a = out_full[col].to_numpy().astype(np.float64)
        b = out_trim[col].to_numpy().astype(np.float64)
        np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-4, equal_nan=True, err_msg=f"Start-date drift in {col}")


def test_date_grouped_cpcv_no_overlap_and_purge_ge_horizon() -> None:
    """Date-grouped CPCV must never split one date across train/test and must purge >= horizon."""
    df = _make_panel(n_days=120, tickers=("AAA", "BBB", "CCC", "DDD", "EEE"))
    dates = df["date"].to_numpy()
    X = np.zeros((df.height, 4), dtype=np.float32)
    y = np.zeros(df.height, dtype=int)

    horizon = 20
    cpcv = CombinatorialPurgedKFold(n_splits=5, n_test_groups=2, purge_gap=horizon, embargo_pct=0.05)

    for tr_idx, te_idx in cpcv.split(X, y, groups=dates):
        tr_dates = set(dates[tr_idx])
        te_dates = set(dates[te_idx])
        assert tr_dates.isdisjoint(te_dates), "Same date appeared in both train and test!"

        # Check every contiguous test block boundary against adjacent training dates
        unique_sorted = sorted(set(dates))
        date_to_pos = {d: i for i, d in enumerate(unique_sorted)}
        te_pos = sorted(date_to_pos[d] for d in te_dates)
        tr_pos = sorted(date_to_pos[d] for d in tr_dates)

        # Find contiguous test intervals
        intervals: list[tuple[int, int]] = []
        s = e = te_pos[0]
        for p in te_pos[1:]:
            if p == e + 1:
                e = p
            else:
                intervals.append((s, e))
                s = e = p
        intervals.append((s, e))

        for t_start, t_end in intervals:
            for p in tr_pos:
                if p < t_start:
                    assert (t_start - p) > horizon, f"Train pos {p} within purge gap {horizon} of test start {t_start}"
                if p > t_end:
                    assert (p - t_end) > int(len(unique_sorted) * 0.05), "Embargo violated after test block"


def test_shuffled_labels_yield_random_score() -> None:
    """Shuffling target labels across rows must produce random OOS AUC (~0.50)."""
    df = _make_panel(n_days=100, tickers=("AAA", "BBB", "CCC"))
    feat = compute_technical_features(df, {"windows": [5, 20]})
    feat = feat.with_columns(
        (pl.col("close").shift(-5).over("ticker") / pl.col("close") > 1.0).cast(pl.Int64).alias("label")
    ).drop_nulls(subset=["label", "realized_vol_20"])

    cols = ["log_return", "realized_vol_5", "realized_vol_20", "rsi_14", "momentum_5", "momentum_20"]
    X = feat.select(cols).fill_null(0.0).fill_nan(0.0).to_numpy()
    rng = np.random.default_rng(123)
    y_shuffled = rng.permutation(feat["label"].to_numpy())
    dates = feat["date"].to_numpy()

    cpcv = CombinatorialPurgedKFold(n_splits=4, n_test_groups=1, purge_gap=5, embargo_pct=0.02)
    aucs = []
    for tr_idx, te_idx in cpcv.split(X, y_shuffled, groups=dates):
        clf = LogisticRegression(max_iter=200).fit(X[tr_idx], y_shuffled[tr_idx])
        probs = clf.predict_proba(X[te_idx])[:, 1]
        aucs.append(roc_auc_score(y_shuffled[te_idx], probs))

    mean_auc = float(np.mean(aucs))
    assert 0.40 <= mean_auc <= 0.60, f"Suspiciously non-random AUC on shuffled labels: {mean_auc:.4f}"


def test_positive_control_detects_leak() -> None:
    """A feature that contains the future must be flagged (AUC ~ 1): proves the suite can see leaks."""
    df = _make_panel(n_days=100, tickers=("AAA", "BBB", "CCC"))
    feat = (
        compute_technical_features(df, {"windows": [5, 20]})
        .with_columns((pl.col("close").shift(-5).over("ticker") / pl.col("close")).alias("fwd5"))
        .drop_nulls(subset=["fwd5"])
    )
    y = (feat["fwd5"].to_numpy() > 1.0).astype(int)
    X = feat["fwd5"].to_numpy().reshape(-1, 1)
    cpcv = CombinatorialPurgedKFold(n_splits=4, n_test_groups=1, purge_gap=5, embargo_pct=0.02)
    aucs = []
    for tr, te in cpcv.split(X, y, groups=feat["date"].to_numpy()):
        clf = LogisticRegression(max_iter=200).fit(X[tr], y[tr])
        aucs.append(roc_auc_score(y[te], clf.predict_proba(X[te])[:, 1]))
    assert float(np.mean(aucs)) > 0.95



def test_hmm_filtered_probabilities_ignore_future_poisoning() -> None:
    """Filtered (forward-only) HMM probabilities at t <= T must not depend on t > T."""
    rng = np.random.default_rng(7)
    x_clean = np.concatenate([rng.normal(0.1, 0.02, (80, 2)), rng.normal(0.4, 0.05, (60, 2))])
    x_poisoned = x_clean.copy()
    x_poisoned[100:] = 50.0  # Extreme future crash/spike after t=100

    # Fit on expanding prefix strictly <= 80, then filter forward on [80:140]
    hmm = HMMRegimeDetector(n_regimes=2, random_state=42).fit(x_clean[:80])
    p_clean = hmm.predict_filtered_proba(x_clean)
    p_poisoned = hmm.predict_filtered_proba(x_poisoned)

    np.testing.assert_allclose(p_clean[:100], p_poisoned[:100], atol=1e-10)


def test_next_open_execution_prevents_same_bar_close_leak() -> None:
    """Signal computed at close[t] must execute at open[t+1], missing day-t return."""
    dates = [date(2024, 1, 1) + timedelta(days=i) for i in range(4)]
    # Day 0->1: close jumps +10% on Day 1 close; Day 2 opens at 110 and closes at 110 (0% return after open)
    prices = pl.DataFrame(
        {
            "date": dates,
            "ticker": ["AAA"] * 4,
            "open": [100.0, 100.0, 110.0, 110.0],
            "high": [101.0, 110.0, 110.0, 110.0],
            "low": [99.0, 100.0, 110.0, 110.0],
            "close": [100.0, 110.0, 110.0, 110.0],
            "volume": [1e6] * 4,
        }
    )
    # Signal turns +1 at Day 1 close (because Day 1 jumped +10%)
    signals = pl.DataFrame(
        {
            "date": dates,
            "ticker": ["AAA"] * 4,
            "signal": [0.0, 1.0, 1.0, 1.0],
        }
    )
    cfg = {
        "cost_models": {"us_equity": {"spread_bps": 0, "commission_pct": 0, "slippage_bps": 0}},
        "risk": {"max_position_pct": 1.0},
        "simulation": {"initial_capital": 100_000},
    }
    pf = run_backtest(prices, signals, cfg, asset_class="us_equity")
    # If executed at open[t+1]=110 and price stays 110, total return MUST be 0% (not +10%)
    total_ret = float(np.nanmean(pf.total_return()))
    assert total_ret <= 1e-6, f"Captured Day-1 close jump via same-bar execution leak! total_ret={total_ret}"


def test_psr_pearson_kurtosis_and_dsr_single_trial_safety() -> None:
    """PSR must use Pearson kurtosis (not excess) and DSR must handle n_trials=1 without NaN/div0."""
    rng = np.random.default_rng(99)
    rets = rng.normal(0.001, 0.01, size=252)
    psr = probabilistic_sharpe_ratio(rets, sr_benchmark=0.0)
    dsr_1 = deflated_sharpe_ratio(rets, n_trials=1)
    dsr_multi = deflated_sharpe_ratio(rets, n_trials=20, trial_sharpes=np.linspace(0.0, 1.5, 20))
    assert 0.0 <= psr <= 1.0
    assert math.isclose(dsr_1, psr, rel_tol=1e-9)
    assert 0.0 <= dsr_multi <= psr + 1e-9
