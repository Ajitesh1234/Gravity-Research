"""Alternative data features — FinBERT ONNX/lexicon sentiment and news volume."""

from __future__ import annotations

from pathlib import Path

import polars as pl

from ._compat import min_kw
from .sentiment_onnx import FinBERTOnnxScorer


def compute_alternative_features(
    prices: pl.DataFrame,
    news: pl.DataFrame | None = None,
    config: dict | None = None,
    finbert_onnx_path: str | Path | None = None,
) -> pl.DataFrame:
    """Compute alternative data features from news headlines.

    If ``news`` contains ``title`` and ``extracted_tickers`` (without precomputed
    ``sentiment_score``), scores headlines automatically using ``FinBERTOnnxScorer``
    (INT8 ONNX if staged, otherwise deterministic financial-lexicon fallback).
    """
    cfg = config or {}
    lookback = int(cfg.get("sentiment_lookback_days", 7))

    if news is not None and news.height > 0 and "extracted_tickers" in news.columns:
        scored_news = news
        if "sentiment_score" not in scored_news.columns and "title" in scored_news.columns:
            scorer = FinBERTOnnxScorer(model_path=finbert_onnx_path)
            scores = scorer.score([str(t) for t in scored_news["title"].to_list()])
            scored_news = scored_news.with_columns(pl.Series("sentiment_score", scores.tolist()))

        if "sentiment_score" in scored_news.columns:
            daily_sentiment = (
                scored_news.filter(pl.col("extracted_tickers") != "")
                .with_columns(pl.col("extracted_tickers").str.split(",").alias("_tickers_list"))
                .explode("_tickers_list")
                .rename({"_tickers_list": "ticker"})
                .with_columns(pl.col("date").cast(pl.Date))
                .group_by(["date", "ticker"])
                .agg(
                    pl.col("sentiment_score").mean().alias("_daily_sentiment"),
                    pl.col("sentiment_score").count().cast(pl.Float64).alias("_news_count"),
                )
            )

            prices = prices.with_columns(pl.col("date").cast(pl.Date)).sort(["ticker", "date"])
            prices = prices.join(daily_sentiment, on=["date", "ticker"], how="left")
            prices = prices.with_columns(
                pl.col("_daily_sentiment")
                .rolling_mean(window_size=lookback, **min_kw(1))
                .over("ticker")
                .alias("alt_sentiment_ma"),
                pl.col("_news_count")
                .rolling_sum(window_size=lookback, **min_kw(1))
                .over("ticker")
                .alias("alt_news_volume"),
            ).drop(["_daily_sentiment", "_news_count"])
        else:
            prices = prices.with_columns(
                pl.lit(None, dtype=pl.Float64).alias("alt_sentiment_ma"),
                pl.lit(None, dtype=pl.Float64).alias("alt_news_volume"),
            )
    else:
        prices = prices.with_columns(
            pl.lit(None, dtype=pl.Float64).alias("alt_sentiment_ma"),
            pl.lit(None, dtype=pl.Float64).alias("alt_news_volume"),
        )

    if "alt_gtrends" not in prices.columns:
        prices = prices.with_columns(pl.lit(None, dtype=pl.Float64).alias("alt_gtrends"))

    return prices
