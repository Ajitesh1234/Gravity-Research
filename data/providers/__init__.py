"""Data providers: pure functions returning Polars DataFrames."""

from .yfinance_provider import fetch_yfinance_data
from .nse_bhavcopy_provider import fetch_nse_bhavcopy
from .fred_provider import fetch_fred_series
from .simfin_provider import load_simfin_data
from .news_provider import fetch_news_rss
from .universe_provider import fetch_sp500_tickers, fetch_nifty50_tickers

__all__ = [
    "fetch_yfinance_data",
    "fetch_nse_bhavcopy",
    "fetch_fred_series",
    "load_simfin_data",
    "fetch_news_rss",
    "fetch_sp500_tickers",
    "fetch_nifty50_tickers",
]
