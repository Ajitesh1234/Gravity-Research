"""Unit tests for data.providers.yfinance_provider (all HTTP/yfinance mocked)."""

from __future__ import annotations

from unittest.mock import patch

import pandas as pd
import polars as pl

from data.providers.yfinance_provider import fetch_yfinance_data


def _make_single_ticker_pdf() -> pd.DataFrame:
    dates = pd.date_range("2024-01-02", periods=3, freq="D")
    return pd.DataFrame(
        {
            "Open": [100.0, 101.0, 102.0],
            "High": [105.0, 106.0, 107.0],
            "Low": [99.0, 100.0, 101.0],
            "Close": [104.0, 105.0, 106.0],
            "Volume": [1000, 1200, 1100],
        },
        index=pd.Index(dates, name="Date"),
    )


def _make_multi_ticker_pdf(tickers: list[str]) -> pd.DataFrame:
    dates = pd.date_range("2024-01-02", periods=3, freq="D")
    cols = pd.MultiIndex.from_product(
        [["Open", "High", "Low", "Close", "Volume"], tickers],
        names=["Price", "Ticker"],
    )
    data = [[100.0 + i + j for i in range(5) for j in range(len(tickers))] for _ in range(3)]
    return pd.DataFrame(data, index=pd.Index(dates, name="Date"), columns=cols)


@patch("data.providers.yfinance_provider.yf.download")
def test_fetch_single_ticker(mock_download) -> None:
    mock_download.return_value = _make_single_ticker_pdf()

    df = fetch_yfinance_data(["AAPL"], start="2024-01-01", end="2024-01-05")

    assert isinstance(df, pl.DataFrame)
    assert df.height == 3
    assert set(df.columns) == {"date", "ticker", "open", "high", "low", "close", "volume"}
    assert df["ticker"].unique().to_list() == ["AAPL"]
    assert df.schema["date"] == pl.Date
    assert df.schema["volume"] == pl.Float64


@patch("data.providers.yfinance_provider.yf.download")
def test_fetch_multiple_tickers(mock_download) -> None:
    tickers = ["AAPL", "MSFT"]
    mock_download.return_value = _make_multi_ticker_pdf(tickers)

    df = fetch_yfinance_data(tickers, start="2024-01-01", end="2024-01-05")

    assert isinstance(df, pl.DataFrame)
    assert df.height == 6
    assert sorted(df["ticker"].unique().to_list()) == ["AAPL", "MSFT"]


@patch("data.providers.yfinance_provider.yf.download")
def test_fetch_empty_response(mock_download) -> None:
    mock_download.return_value = pd.DataFrame()

    df = fetch_yfinance_data(["INVALID"], start="2024-01-01", end="2024-01-05")

    assert isinstance(df, pl.DataFrame)
    assert df.height == 0
    assert set(df.columns) == {"date", "ticker", "open", "high", "low", "close", "volume"}


@patch("data.providers.yfinance_provider.yf.download")
def test_batch_splitting(mock_download) -> None:
    tickers = ["A", "B", "C", "D", "E"]
    mock_download.side_effect = [
        _make_multi_ticker_pdf(["A", "B"]),
        _make_multi_ticker_pdf(["C", "D"]),
        _make_single_ticker_pdf(),
    ]

    df = fetch_yfinance_data(tickers, start="2024-01-01", end="2024-01-05", batch_size=2)

    assert mock_download.call_count == 3
    assert df.height == 15
    assert sorted(df["ticker"].unique().to_list()) == tickers
