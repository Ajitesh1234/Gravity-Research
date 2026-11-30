"""Unit tests for data.providers.nse_bhavcopy_provider (mocked HTTP 200/404/Zip)."""

from __future__ import annotations

import io
import zipfile
from datetime import date
from unittest.mock import MagicMock, patch

import polars as pl

from data.providers.nse_bhavcopy_provider import _build_url, fetch_nse_bhavcopy


def _make_bhavcopy_zip(csv_text: str, filename: str = "cm02JAN2024bhav.csv") -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(filename, csv_text)
    return buf.getvalue()


def test_build_url_format() -> None:
    url = _build_url(date(2024, 1, 2))
    assert url == "https://archives.nseindia.com/content/historical/EQUITIES/2024/JAN/cm02JAN2024bhav.csv.zip"


@patch("data.providers.nse_bhavcopy_provider.requests.Session")
def test_fetch_single_day_zip_200(mock_session_cls) -> None:
    csv_text = (
        "SYMBOL,SERIES,OPEN,HIGH,LOW,CLOSE,LAST,PREVCLOSE,TOTTRDQTY,TOTTRDVAL,TIMESTAMP,TOTALTRADES,ISIN\n"
        "RELIANCE,EQ,2500.0,2550.0,2490.0,2540.0,2541.0,2495.0,1000000,2540000000,02-JAN-2024,50000,INE002A01018\n"
        "TCS,BE,3800.0,3820.0,3790.0,3810.0,3810.0,3795.0,50000,190500000,02-JAN-2024,2000,INE467B01029\n"
    )
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.content = _make_bhavcopy_zip(csv_text)
    mock_resp.raise_for_status = MagicMock()

    mock_session = MagicMock()
    mock_session.get.return_value = mock_resp
    mock_session_cls.return_value = mock_session

    df = fetch_nse_bhavcopy(start="2024-01-02", end="2024-01-02")

    assert isinstance(df, pl.DataFrame)
    # Only EQ series is kept (TCS BE row filtered out)
    assert df.height == 1
    assert df["ticker"].to_list() == ["RELIANCE"]
    assert df["close"].to_list() == [2540.0]
    assert df["volume"].to_list() == [1000000.0]


@patch("data.providers.nse_bhavcopy_provider.requests.Session")
def test_handle_404_holiday(mock_session_cls) -> None:
    mock_resp = MagicMock()
    mock_resp.status_code = 404

    mock_session = MagicMock()
    mock_session.get.return_value = mock_resp
    mock_session_cls.return_value = mock_session

    df = fetch_nse_bhavcopy(start="2024-01-26", end="2024-01-26")

    assert isinstance(df, pl.DataFrame)
    assert df.height == 0
    assert set(df.columns) == {"date", "ticker", "open", "high", "low", "close", "volume"}


@patch("data.providers.nse_bhavcopy_provider.requests.Session")
def test_date_range_skips_weekends_and_filters_tickers(mock_session_cls) -> None:
    csv_text = (
        "SYMBOL,SERIES,OPEN,HIGH,LOW,CLOSE,TOTTRDQTY\n"
        "RELIANCE,EQ,2500.0,2550.0,2490.0,2540.0,1000000\n"
        "INFY,EQ,1500.0,1520.0,1490.0,1510.0,800000\n"
    )
    ok_resp = MagicMock()
    ok_resp.status_code = 200
    ok_resp.content = _make_bhavcopy_zip(csv_text)
    ok_resp.raise_for_status = MagicMock()

    not_found_resp = MagicMock()
    not_found_resp.status_code = 404

    mock_session = MagicMock()
    # 2024-01-05 (Fri -> 200), 2024-01-06 (Sat -> skipped), 2024-01-07 (Sun -> skipped), 2024-01-08 (Mon -> 404)
    mock_session.get.side_effect = [ok_resp, not_found_resp]
    mock_session_cls.return_value = mock_session

    df = fetch_nse_bhavcopy(start="2024-01-05", end="2024-01-08", tickers=["INFY.NS"])

    assert mock_session.get.call_count == 2
    assert df.height == 1
    assert df["ticker"].to_list() == ["INFY"]
