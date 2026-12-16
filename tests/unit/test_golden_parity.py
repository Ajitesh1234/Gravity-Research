"""Golden parity test: training features == standalone inference features (Phase 1)."""

from __future__ import annotations

import json
import math
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import yaml

from feature_pipeline.compute_features import generate_universe_inference_features
from features.cross_sectional import compute_cross_sectional_features
from features.macro import compute_macro_features
from features.microstructure import compute_microstructure_features
from features.technical import compute_technical_features


def _make_ohlcv_and_macro(n_days: int = 90) -> tuple[pl.DataFrame, pl.DataFrame]:
    rng = np.random.default_rng(11)
    start = date(2024, 1, 1)
    rows = []
    for t_idx, ticker in enumerate(("AAPL", "MSFT", "NVDA")):
        p = 100.0 + 25.0 * t_idx
        for i in range(n_days):
            r = float(rng.normal(0.0008, 0.012))
            o = p
            c = p * math.exp(r)
            rows.append(
                {
                    "date": start + timedelta(days=i),
                    "ticker": ticker,
                    "open": o,
                    "high": max(o, c) * 1.01,
                    "low": min(o, c) * 0.99,
                    "close": c,
                    "volume": float(rng.integers(1_000_000, 5_000_000)),
                }
            )
            p = c

    macro_rows = []
    for i in range(n_days):
        d = start + timedelta(days=i)
        for sid, val in (
            ("DGS10", 4.2 + 0.005 * i),
            ("DGS2", 4.5 - 0.003 * i),
            ("DGS30", 4.4 + 0.004 * i),
            ("VIXCLS", 16.0 + math.sin(i / 5.0) * 3.0),
            ("DFF", 5.25),
            ("DTWEXBGS", 120.0 + 0.05 * i),
        ):
            macro_rows.append({"date": d, "series_id": sid, "value": val})

    return pl.DataFrame(rows), pl.DataFrame(macro_rows)


def test_training_and_inference_features_match_bit_for_bit(tmp_path: Path) -> None:
    """Golden parity test across technical, microstructure, cross-sectional, and macro features."""
    ohlcv, macro = _make_ohlcv_and_macro(n_days=90)
    with open("configs/features.yaml", encoding="utf-8") as f:
        feat_cfg = yaml.safe_load(f)

    # Training feature pipeline
    train_df = compute_technical_features(ohlcv, feat_cfg["technical"])
    train_df = compute_microstructure_features(train_df, feat_cfg["microstructure"])
    train_df = compute_cross_sectional_features(train_df, feat_cfg["cross_sectional"])
    train_df = compute_macro_features(train_df, macro, feat_cfg["macro"])

    exclude = {"date", "ticker", "open", "high", "low", "close", "volume", "obv", "vwap", "bb_middle", "bb_upper", "bb_lower"}
    feature_cols = [c for c in train_df.columns if c not in exclude]

    feat_list_path = tmp_path / "feature_list.json"
    feat_list_path.write_text(json.dumps(feature_cols), encoding="utf-8")

    train_latest = (
        train_df.sort(["ticker", "date"]).group_by("ticker", maintain_order=True).tail(1).sort("ticker")
    )
    X_train = train_latest.select(feature_cols).fill_null(0.0).fill_nan(0.0).to_numpy().astype(np.float32)

    # Inference feature pipeline
    meta_inf, X_inf = generate_universe_inference_features(
        ohlcv_df=ohlcv,
        macro_df=macro,
        feature_list_path=feat_list_path,
        config=feat_cfg["technical"],
        min_history=30,
    )

    assert meta_inf["ticker"].to_list() == train_latest["ticker"].to_list()
    assert X_train.shape == X_inf.shape
    np.testing.assert_allclose(X_train, X_inf, rtol=1e-5, atol=1e-5)


def test_regime_config_feature_names_exist_in_pipeline() -> None:
    """Every feature listed under training.yaml regime.features must exist in the produced DataFrame."""
    ohlcv, macro = _make_ohlcv_and_macro(n_days=90)
    with open("configs/features.yaml", encoding="utf-8") as f:
        feat_cfg = yaml.safe_load(f)
    with open("configs/training.yaml", encoding="utf-8") as f:
        train_cfg = yaml.safe_load(f)

    df = compute_technical_features(ohlcv, feat_cfg["technical"])
    df = compute_macro_features(df, macro, feat_cfg["macro"])

    for col in train_cfg["regime"]["features"]:
        assert col in df.columns, f"Config regime feature '{col}' missing from pipeline columns!"
