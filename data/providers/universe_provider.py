"""Programmatic universe ticker fetchers (S&P 500 via Wikipedia, Nifty 50 via NSE CSV).

Falls back cleanly to static lists in ``configs/universe.yaml`` on network errors.
"""

from __future__ import annotations

import io
import logging
import re
from pathlib import Path

import polars as pl
import requests
import yaml

logger = logging.getLogger(__name__)

_SP500_WIKI_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
_NIFTY50_CSV_URL = "https://archives.nseindia.com/content/indices/ind_nifty50list.csv"
_HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; gravity-research/0.1)"}


def _load_static_universe(key: str, config_path: str | Path = "configs/universe.yaml") -> list[str]:
    path = Path(config_path)
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return list(data.get(key, []))


def fetch_sp500_tickers(config_path: str | Path = "configs/universe.yaml") -> list[str]:
    """Fetch S&P 500 constituent tickers from Wikipedia with YAML fallback."""
    try:
        resp = requests.get(_SP500_WIKI_URL, headers=_HEADERS, timeout=15)
        resp.raise_for_status()
        # Extract first table id="constituents" symbols via regex on table cells
        table_match = re.search(r'<table[^>]*id="constituents"[^>]*>(.*?)</table>', resp.text, re.DOTALL)
        if table_match:
            rows = re.findall(r"<tr>(.*?)</tr>", table_match.group(1), re.DOTALL)
            tickers: list[str] = []
            for row in rows[1:]:
                first_td = re.search(r"<td[^>]*>(.*?)</td>", row, re.DOTALL)
                if first_td:
                    symbol = re.sub(r"<[^>]+>", "", first_td.group(1)).strip().replace(".", "-")
                    if symbol:
                        tickers.append(symbol)
            if len(tickers) >= 400:
                return tickers
    except Exception as exc:
        logger.warning("Falling back to static S&P 500 list: %s", exc)

    return _load_static_universe("us_equity", config_path)


def fetch_nifty50_tickers(config_path: str | Path = "configs/universe.yaml") -> list[str]:
    """Fetch Nifty 50 constituent tickers from NSE CSV with YAML fallback."""
    try:
        resp = requests.get(_NIFTY50_CSV_URL, headers=_HEADERS, timeout=15)
        resp.raise_for_status()
        df = pl.read_csv(io.BytesIO(resp.content))
        symbol_col = next((c for c in df.columns if c.strip().lower() == "symbol"), None)
        if symbol_col:
            tickers = [f"{s.strip()}.NS" for s in df[symbol_col].to_list() if s]
            if tickers:
                return tickers
    except Exception as exc:
        logger.warning("Falling back to static Nifty 50 list: %s", exc)

    return _load_static_universe("india_equity", config_path)
