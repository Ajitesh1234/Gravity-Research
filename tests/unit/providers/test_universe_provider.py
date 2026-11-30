"""Unit tests for data.providers.universe_provider."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

from data.providers.universe_provider import fetch_nifty50_tickers, fetch_sp500_tickers


@patch("data.providers.universe_provider.requests.get")
def test_fetch_sp500_fallback_to_yaml(mock_get) -> None:
    mock_get.side_effect = ConnectionError("offline")
    cfg = Path("configs/universe.yaml")
    tickers = fetch_sp500_tickers(config_path=cfg)
    assert len(tickers) == 50
    assert "AAPL" in tickers


@patch("data.providers.universe_provider.requests.get")
def test_fetch_nifty50_from_csv(mock_get) -> None:
    resp = MagicMock()
    resp.content = b"Company Name,Industry,Symbol,Series,ISIN Code\nReliance,Energy,RELIANCE,EQ,INE002A01018\nTCS,IT,TCS,EQ,INE467B01029\n"
    resp.raise_for_status = MagicMock()
    mock_get.return_value = resp

    tickers = fetch_nifty50_tickers()
    assert tickers == ["RELIANCE.NS", "TCS.NS"]
