"""Data providers: pure functions returning Polars DataFrames."""

from .edgar_provider import fetch_cik_mapping, fetch_sec_edgar_fundamentals
from .fred_provider import fetch_fred_series
from .news_provider import fetch_news_rss
from .nse_bhavcopy_provider import fetch_nse_bhavcopy
from .simfin_provider import load_simfin_data
from .universe_provider import fetch_nifty50_tickers, fetch_sp500_tickers
from .yfinance_provider import fetch_yfinance_data

__all__ = [
    "fetch_yfinance_data",
    "fetch_nse_bhavcopy",
    "fetch_fred_series",
    "load_simfin_data",
    "fetch_news_rss",
    "fetch_sp500_tickers",
    "fetch_nifty50_tickers",
    "fetch_cik_mapping",
    "fetch_sec_edgar_fundamentals",
]
