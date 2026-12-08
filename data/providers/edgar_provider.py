"""SEC EDGAR XBRL fundamentals provider — 100% free, zero API key, true PIT dates.

Uses official SEC ``company_tickers.json`` and ``api/xbrl/companyfacts`` endpoints
with the exact SEC ``filed`` date as ``pit_date`` (zero lookahead bias).
"""

from __future__ import annotations

import logging
import time
from typing import Any, Optional

import polars as pl
import requests

logger = logging.getLogger(__name__)

_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
_FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
_DEFAULT_USER_AGENT = "GravityResearch/0.2 (research@gravity-research.local)"

# Canonical US-GAAP tag priority lists per financial line item
_TAG_MAP: dict[str, list[str]] = {
    "revenue": [
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "Revenues",
        "SalesRevenueNet",
    ],
    "net_income": ["NetIncomeLoss", "ProfitLoss"],
    "gross_profit": ["GrossProfit"],
    "operating_income": ["OperatingIncomeLoss"],
    "total_assets": ["Assets"],
    "total_equity": [
        "StockholdersEquity",
        "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
    ],
    "current_assets": ["AssetsCurrent"],
    "current_liabilities": ["LiabilitiesCurrent"],
    "total_debt": ["LongTermDebtAndCapitalLeaseObligations", "LongTermDebt", "DebtCurrent"],
    "operating_cash_flow": ["NetCashProvidedByUsedInOperatingActivities"],
    "capex": ["PaymentsToAcquirePropertyPlantAndEquipment"],
    "shares_outstanding": ["CommonStockSharesOutstanding", "WeightedAverageNumberOfDilutedSharesOutstanding"],
}

EDGAR_SCHEMA = {
    "ticker": pl.Utf8,
    "pit_date": pl.Date,
    "revenue": pl.Float64,
    "net_income": pl.Float64,
    "gross_profit": pl.Float64,
    "operating_income": pl.Float64,
    "total_assets": pl.Float64,
    "total_equity": pl.Float64,
    "current_assets": pl.Float64,
    "current_liabilities": pl.Float64,
    "total_debt": pl.Float64,
    "operating_cash_flow": pl.Float64,
    "free_cash_flow": pl.Float64,
    "shares_outstanding": pl.Float64,
}


def fetch_cik_mapping(
    user_agent: str = _DEFAULT_USER_AGENT,
    session: Optional[requests.Session] = None,
) -> dict[str, str]:
    """Fetch official SEC ticker -> 10-digit zero-padded CIK mapping."""
    own_session = session is None
    sess = session or requests.Session()
    try:
        resp = sess.get(_TICKERS_URL, headers={"User-Agent": user_agent}, timeout=20)
        resp.raise_for_status()
        payload = resp.json()
        mapping: dict[str, str] = {}
        for entry in payload.values():
            sym = str(entry.get("ticker", "")).upper().strip()
            cik = str(entry.get("cik_str", "")).zfill(10)
            if sym and cik.isdigit():
                mapping[sym] = cik
        return mapping
    finally:
        if own_session:
            sess.close()


def _extract_fact_series(us_gaap: dict[str, Any], tags: list[str], unit: str = "USD") -> dict[str, float]:
    """Extract {filed_date: value} from the first available US-GAAP tag."""
    by_filed: dict[str, float] = {}
    for tag in tags:
        node = us_gaap.get(tag)
        if not node:
            continue
        units = node.get("units", {})
        entries = units.get(unit) or (next(iter(units.values())) if units else [])
        for row in entries:
            form = str(row.get("form", ""))
            if form not in ("10-Q", "10-K"):
                continue
            filed = row.get("filed")
            val = row.get("val")
            if filed and val is not None:
                by_filed[str(filed)] = float(val)
        if by_filed:
            break
    return by_filed


def fetch_sec_edgar_fundamentals(
    tickers: list[str],
    user_agent: str = _DEFAULT_USER_AGENT,
    rate_limit_sleep: float = 0.12,
) -> pl.DataFrame:
    """Fetch Point-in-Time fundamentals from SEC EDGAR XBRL Company Facts.

    Respects SEC fair-access rate limit (~8 req/sec) and aligns every row
    strictly on its ``filed`` date (``pit_date``).
    """
    session = requests.Session()
    try:
        cik_map = fetch_cik_mapping(user_agent=user_agent, session=session)
        rows: list[dict[str, Any]] = []

        for ticker in tickers:
            clean_sym = ticker.upper().replace("-", ".")
            cik = cik_map.get(clean_sym) or cik_map.get(ticker.upper())
            if not cik:
                logger.debug("No SEC CIK found for %s", ticker)
                continue

            url = _FACTS_URL.format(cik=cik)
            try:
                resp = session.get(url, headers={"User-Agent": user_agent}, timeout=20)
                if resp.status_code == 404:
                    continue
                resp.raise_for_status()
                facts = resp.json().get("facts", {})
                us_gaap = facts.get("us-gaap", {})
                dei = facts.get("dei", {})

                extracted: dict[str, dict[str, float]] = {}
                for field, tags in _TAG_MAP.items():
                    unit = "shares" if field == "shares_outstanding" else "USD"
                    series = _extract_fact_series(us_gaap, tags, unit=unit)
                    if not series and field == "shares_outstanding":
                        series = _extract_fact_series(dei, ["EntityCommonStockSharesOutstanding"], unit="shares")
                    extracted[field] = series

                all_dates = sorted({d for series in extracted.values() for d in series})
                # Forward-fill across filing dates per ticker for missing line items in a given 10-Q/10-K
                last_vals: dict[str, Optional[float]] = {k: None for k in _TAG_MAP}
                for filed_date in all_dates:
                    for field in _TAG_MAP:
                        if filed_date in extracted[field]:
                            last_vals[field] = extracted[field][filed_date]

                    ocf = last_vals["operating_cash_flow"]
                    capex = last_vals["capex"]
                    fcf = (ocf - abs(capex)) if (ocf is not None and capex is not None) else ocf

                    rows.append(
                        {
                            "ticker": ticker,
                            "pit_date": filed_date,
                            "revenue": last_vals["revenue"],
                            "net_income": last_vals["net_income"],
                            "gross_profit": last_vals["gross_profit"],
                            "operating_income": last_vals["operating_income"],
                            "total_assets": last_vals["total_assets"],
                            "total_equity": last_vals["total_equity"],
                            "current_assets": last_vals["current_assets"],
                            "current_liabilities": last_vals["current_liabilities"],
                            "total_debt": last_vals["total_debt"],
                            "operating_cash_flow": ocf,
                            "free_cash_flow": fcf,
                            "shares_outstanding": last_vals["shares_outstanding"],
                        }
                    )
            except Exception as exc:
                logger.warning("Failed SEC EDGAR fetch for %s (CIK %s): %s", ticker, cik, exc)

            if rate_limit_sleep > 0:
                time.sleep(rate_limit_sleep)

        if not rows:
            return pl.DataFrame(schema=EDGAR_SCHEMA)

        df = pl.DataFrame(rows).with_columns(pl.col("pit_date").str.to_date("%Y-%m-%d"))
        return df.sort(["ticker", "pit_date"])
    finally:
        session.close()
