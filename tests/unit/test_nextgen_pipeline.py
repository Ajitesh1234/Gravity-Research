"""Unit tests for Tier 1/2/3 next-gen modules (all offline/mocked)."""

from __future__ import annotations

import math
from datetime import date, timedelta
from unittest.mock import MagicMock, patch

import numpy as np
import polars as pl

from data.providers.edgar_provider import fetch_sec_edgar_fundamentals
from feature_pipeline.compute_features import generate_universe_inference_features
from features.alternative import compute_alternative_features
from features.cross_sectional import compute_cross_sectional_features
from features.sentiment_onnx import FinBERTOnnxScorer
from features.technical import compute_technical_features, fracdiff_weights
from simulation.auditing import audit_live_signals
from simulation.engine import apply_hysteresis_signals, compute_volatility_kelly_weights
from simulation.labeling import compute_meta_labels, compute_triple_barrier_labels


def _make_universe_ohlcv(n_days: int = 80, tickers: tuple[str, ...] = ("AAA", "BBB", "CCC")) -> pl.DataFrame:
    start = date(2024, 1, 1)
    rows = []
    for t_idx, ticker in enumerate(tickers):
        for i in range(n_days):
            c = 100.0 + (t_idx + 1) * 0.25 * i + math.sin(i / 4.0 + t_idx) * 2.0
            rows.append(
                {
                    "date": start + timedelta(days=i),
                    "ticker": ticker,
                    "open": c - 0.4,
                    "high": c + 1.6,
                    "low": c - 1.4,
                    "close": c,
                    "volume": 1_000_000.0 + i * 2500.0,
                }
            )
    return pl.DataFrame(rows)


def test_fracdiff_weights_sum_and_decay() -> None:
    w = fracdiff_weights(d=0.4, thres=1e-3)
    assert len(w) > 3
    assert math.isclose(float(w[-1]), 1.0, rel_tol=1e-9)
    assert all(w[:-1] < 0)


def test_cross_sectional_and_universe_inference_parity() -> None:
    df = _make_universe_ohlcv(80)
    tech = compute_technical_features(df, {"windows": [5, 20, 60]})
    cs = compute_cross_sectional_features(tech)

    assert {"cs_beta_60", "cs_idio_vol_20", "cs_rank_mom_20", "cs_zscore_ret_1d"}.issubset(set(cs.columns))
    # Cross-sectional ranks per date centered in [-0.5, 0.5]
    ranks = cs["cs_rank_mom_20"].drop_nulls().to_list()
    assert all(-0.5 <= r <= 0.5 for r in ranks)

    meta, X = generate_universe_inference_features(df, config={"windows": [5, 20, 60]}, min_history=30)
    assert meta.height == 3
    assert X.shape[0] == 3
    assert X.dtype == np.float32


def test_triple_barrier_uniqueness_and_meta_labels() -> None:
    df = _make_universe_ohlcv(80)
    labeled = compute_triple_barrier_labels(df, pt_mult=1.5, sl_mult=1.0, max_holding_days=10, excess_return=True)
    assert {"tb_raw_label", "barrier_return", "excess_barrier_return", "sample_weight", "label"}.issubset(
        set(labeled.columns)
    )
    valid_w = labeled["sample_weight"].drop_nulls().to_numpy()
    assert np.all(valid_w > 0)

    with_side = labeled.with_columns(pl.lit(1.0).alias("primary_side"))
    meta = compute_meta_labels(with_side)
    assert "meta_label" in meta.columns


def test_hysteresis_and_vol_kelly() -> None:
    probs = np.array([[0.40], [0.60], [0.52], [0.47], [0.55]])
    ent, ex = apply_hysteresis_signals(probs, entry_threshold=0.58, exit_threshold=0.48)
    assert ent.ravel().tolist() == [False, True, False, False, False]
    assert ex.ravel().tolist() == [False, False, False, True, False]

    closes = np.linspace(100.0, 120.0, 30).reshape(-1, 1)
    weights = compute_volatility_kelly_weights(closes, max_position_pct=0.05)
    assert weights.shape == (30, 1)
    assert np.all((weights > 0) & (weights <= 0.05))


def test_finbert_lexicon_fallback_and_alt_features() -> None:
    scorer = FinBERTOnnxScorer(model_path=None)
    scores = scorer.score(["Company beats earnings with record growth", "Shares plunge after lawsuit warning"])
    assert scores[0] > 0
    assert scores[1] < 0

    prices = _make_universe_ohlcv(5, tickers=("AAPL",))
    news = pl.DataFrame(
        {
            "date": [date(2024, 1, 2)],
            "title": ["AAPL beats earnings with strong rally"],
            "extracted_tickers": ["AAPL"],
        }
    )
    out = compute_alternative_features(prices, news=news)
    assert "alt_sentiment_ma" in out.columns
    assert out["alt_sentiment_ma"].drop_nulls()[0] > 0


def test_audit_live_signals() -> None:
    prices = _make_universe_ohlcv(25, tickers=("AAA", "BBB", "CCC", "DDD", "EEE"))
    eval_dates = [date(2024, 1, 2), date(2024, 1, 3), date(2024, 1, 4)]
    sigs = (
        prices.filter(pl.col("date").is_in(eval_dates))
        .select(["date", "ticker"])
        .sort(["date", "ticker"])
        .with_columns(
            pl.Series("probability", [0.3, 0.4, 0.5, 0.6, 0.7] * 3),
            pl.Series("signal", [-1, -1, 0, 1, 1] * 3),
        )
    )
    res = audit_live_signals(sigs, prices, horizon_days=5)
    assert res["n_scored"] == 15
    assert res["mean_rank_ic"] is not None
    assert res["status"] in ("OK", "RETRAIN_RECOMMENDED")


def test_pbo_spa_and_reality_check() -> None:
    import yaml

    from simulation.metrics import (
        hansens_spa_test,
        probability_of_backtest_overfitting,
        whites_reality_check,
    )
    from simulation.validation import CombinatorialPurgedKFold

    rng = np.random.default_rng(7)
    trial_rets = rng.normal(0.0, 0.01, size=(120, 6))
    pbo_res = probability_of_backtest_overfitting(trial_rets, n_splits=6)
    assert 0.0 <= pbo_res["pbo"] <= 1.0
    assert pbo_res["n_combinations"] == 20

    rc = whites_reality_check(trial_rets, n_bootstrap=100)
    spa = hansens_spa_test(trial_rets, n_bootstrap=100)
    assert 0.0 <= rc["p_value"] <= 1.0
    assert 0.0 <= spa["p_value"] <= 1.0

    with open("configs/training.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cpcv = CombinatorialPurgedKFold.from_training_config(cfg)
    assert cpcv.purge_gap >= cfg["labels"]["triple_barrier"]["max_holding_days"]


@patch("data.providers.edgar_provider.requests.Session")
def test_sec_edgar_pit_provider_mocked(mock_session_cls) -> None:
    tickers_resp = MagicMock()
    tickers_resp.json.return_value = {"0": {"cik_str": 320193, "ticker": "AAPL"}}
    tickers_resp.raise_for_status = MagicMock()

    facts_resp = MagicMock()
    facts_resp.status_code = 200
    facts_resp.raise_for_status = MagicMock()
    facts_resp.json.return_value = {
        "facts": {
            "us-gaap": {
                "Revenues": {"units": {"USD": [{"form": "10-Q", "filed": "2024-02-02", "val": 119e9}]}},
                "NetIncomeLoss": {"units": {"USD": [{"form": "10-Q", "filed": "2024-02-02", "val": 33e9}]}},
                "GrossProfit": {"units": {"USD": [{"form": "10-Q", "filed": "2024-02-02", "val": 54e9}]}},
                "Assets": {"units": {"USD": [{"form": "10-Q", "filed": "2024-02-02", "val": 353e9}]}},
                "StockholdersEquity": {"units": {"USD": [{"form": "10-Q", "filed": "2024-02-02", "val": 74e9}]}},
                "CommonStockSharesOutstanding": {
                    "units": {"shares": [{"form": "10-Q", "filed": "2024-02-02", "val": 15.4e9}]}
                },
            },
            "dei": {},
        }
    }

    mock_session = MagicMock()
    mock_session.get.side_effect = [tickers_resp, facts_resp]
    mock_session_cls.return_value = mock_session

    df = fetch_sec_edgar_fundamentals(["AAPL"], rate_limit_sleep=0.0)
    assert df.height == 1
    assert df["ticker"].to_list() == ["AAPL"]
    assert str(df["pit_date"][0]) == "2024-02-02"
    assert math.isclose(df["revenue"][0], 119e9)
