"""Alternative data features — FinBERT sentiment and Google Trends.

FinBERT inference is a placeholder (runs via ONNX on Colab).
Google Trends proxy is a placeholder (pytrends is rate-limited).
"""

from __future__ import annotations

import polars as pl

from ._compat import min_kw


def compute_alternative_features(
    prices: pl.DataFrame,
    news: pl.DataFrame | None = None,
    config: dict | None = None,
) -> pl.DataFrame:
    """Compute alternative data features.

    Parameters
    ----------
    prices : pl.DataFrame
        Daily prices with columns: date, ticker, close, ...
    news : pl.DataFrame | None
        News data with columns: date, title, extracted_tickers, sentiment_score (optional).
    config : dict | None
        Feature config from features.yaml ``alternative`` section.

    Returns
    -------
    pl.DataFrame
        Prices with alternative feature columns appended.
    """
    if config is None:
        config = {}

    lookback: int = config.get("sentiment_lookback_days", 7)

    if news is not None and "sentiment_score" in news.columns and news.height > 0:
        # Aggregate sentiment per ticker per day
        daily_sentiment = (
            news.filter(pl.col("extracted_tickers") != "")
            .with_columns(pl.col("extracted_tickers").str.split(",").alias("_tickers_list"))
            .explode("_tickers_list")
            .rename({"_tickers_list": "ticker"})
            .group_by(["date", "ticker"])
            .agg(
                pl.col("sentiment_score").mean().alias("_daily_sentiment"),
                pl.col("sentiment_score").count().alias("_news_count"),
            )
        )

        # Join to prices and compute rolling mean
        prices = prices.sort(["ticker", "date"])
        daily_sentiment = daily_sentiment.sort(["ticker", "date"])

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
        )

        prices = prices.drop(["_daily_sentiment", "_news_count"])
    else:
        # Placeholder columns
        prices = prices.with_columns(
            pl.lit(None, dtype=pl.Float64).alias("alt_sentiment_ma"),
            pl.lit(None, dtype=pl.Float64).alias("alt_news_volume"),
        )

    # Google Trends placeholder
    prices = prices.with_columns(pl.lit(None, dtype=pl.Float64).alias("alt_gtrends"))

    return prices
