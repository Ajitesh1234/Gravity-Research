"""Point-in-time company fundamentals from SEC XBRL "company facts" (pure functions, no network).

Rules that keep this honest:
  * a number becomes usable only the day AFTER it was filed with the SEC,
  * the FIRST filed value of a period is kept (later restatements would be hindsight),
  * income and cash-flow items are trailing twelve months (annual + year-to-date - prior year-to-date),
  * share counts are moved to today's split basis, so they can be multiplied by split-adjusted prices.
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import date, timedelta
from typing import Any

FLOW_TAGS: dict[str, list[str]] = {
    "revenue": [
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "Revenues",
        "SalesRevenueNet",
        "SalesRevenueGoodsNet",
    ],
    "cost": ["CostOfRevenue", "CostOfGoodsAndServicesSold", "CostOfGoodsSold"],
    "gross_profit": ["GrossProfit"],
    "net_income": ["NetIncomeLoss", "ProfitLoss"],
    "cfo": [
        "NetCashProvidedByUsedInOperatingActivities",
        "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations",
    ],
}
INSTANT_TAGS: dict[str, list[str]] = {
    "assets": ["Assets"],
    "equity": ["StockholdersEquity", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"],
}
SHARE_TAGS = [("dei", "EntityCommonStockSharesOutstanding"), ("us-gaap", "CommonStockSharesOutstanding"),
              ("us-gaap", "WeightedAverageNumberOfDilutedSharesOutstanding")]  # fmt: skip
FORMS = ("10-K", "10-Q", "10-K/A", "10-Q/A", "20-F", "40-F")
STALE_DAYS = 200  # a figure whose period ended longer ago than this is treated as missing
PIT_COLUMNS = ("ticker", "available_date", "shares", "revenue_ttm", "gross_profit_ttm", "net_income_ttm", "cfo_ttm",
               "assets", "equity", "assets_prev")  # fmt: skip


def _d(text: str) -> date:
    return date.fromisoformat(text)


def extract_facts(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Flatten company facts to rows: concept, start (None for balance-sheet items), end, filed, val, priority."""
    facts = payload.get("facts", {})
    wanted: list[tuple[str, str, str, str, int]] = []
    for concept, tags in {**FLOW_TAGS, **INSTANT_TAGS}.items():
        wanted += [(concept, "us-gaap", tag, "USD", i) for i, tag in enumerate(tags)]
    wanted += [("shares", ns, tag, "shares", i) for i, (ns, tag) in enumerate(SHARE_TAGS)]
    rows = []
    for concept, ns, tag, unit, priority in wanted:
        for r in facts.get(ns, {}).get(tag, {}).get("units", {}).get(unit, []):
            if r.get("form") not in FORMS or r.get("val") is None or not r.get("filed") or not r.get("end"):
                continue
            rows.append({"concept": concept, "start": _d(r["start"]) if r.get("start") else None, "end": _d(r["end"]),
                         "filed": _d(r["filed"]), "val": float(r["val"]), "priority": priority})  # fmt: skip
    return rows


def split_factor(splits: Iterable[tuple[date, float]], after: date) -> float:
    """Product of the split ratios that happened after `after` (a 4-for-1 split has ratio 4)."""
    factor = 1.0
    for day, ratio in splits:
        if day > after and ratio > 0:
            factor *= ratio
    return factor


def _near(a: date, b: date, days: int) -> bool:
    return abs((a - b).days) <= days


def trailing_twelve_months(periods: dict[tuple[date, date], float], asof: date) -> float | None:
    """`periods` maps (start, end) to value for one income/cash-flow item, as known on `asof`."""
    if not periods:
        return None
    end = max(e for _, e in periods)
    if (asof - end).days > STALE_DAYS:
        return None
    at_end = [(s, e) for s, e in periods if e == end]
    start, _ = min(at_end, key=lambda p: p[0])  # the longest period ending on that date (year to date)
    length = (end - start).days
    if 340 <= length <= 390:
        return periods[(start, end)]
    full_years = [
        v for (s, e), v in periods.items() if 340 <= (e - s).days <= 390 and _near(e, start - timedelta(days=1), 12)
    ]
    prior = [
        v
        for (s, e), v in periods.items()
        if _near(e, end - timedelta(days=365), 12) and abs((e - s).days - length) <= 20
    ]
    if not full_years or not prior:
        return None
    return full_years[0] + periods[(start, end)] - prior[0]


def _latest(values: dict[date, float], asof: date) -> tuple[date, float] | None:
    if not values:
        return None
    end = max(values)
    return None if (asof - end).days > STALE_DAYS else (end, values[end])


def point_in_time(
    ticker: str, rows: list[dict[str, Any]], splits: Iterable[tuple[date, float]] = ()
) -> list[dict[str, Any]]:
    """One output row per filing day, holding what an investor could know from the next day on."""
    splits = list(splits)
    flows: dict[str, dict[tuple[date, date], float]] = {c: {} for c in FLOW_TAGS}
    instants: dict[str, dict[date, float]] = {c: {} for c in (*INSTANT_TAGS, "shares")}
    seen: set[tuple[str, date | None, date]] = set()
    out: list[dict[str, Any]] = []
    ordered = sorted(rows, key=lambda r: (r["filed"], r["priority"]))
    i = 0
    while i < len(ordered):
        filed = ordered[i]["filed"]
        while i < len(ordered) and ordered[i]["filed"] == filed:
            r = ordered[i]
            i += 1
            concept = r["concept"]
            if concept == "shares":
                key: tuple[str, date | None, date] = (concept, None, r["end"])
            else:
                key = (concept, r["start"] if concept in FLOW_TAGS else None, r["end"])
            if key in seen or r["end"] > filed or (concept in FLOW_TAGS and r["start"] is None):
                continue  # keep only the first filed value of each period
            seen.add(key)
            if concept in FLOW_TAGS:
                flows[concept][(r["start"], r["end"])] = r["val"]
            elif concept == "shares":
                instants["shares"][r["end"]] = r["val"] * split_factor(splits, filed)
            else:
                instants[concept][r["end"]] = r["val"]
        asof = filed + timedelta(days=1)
        ttm = {c: trailing_twelve_months(flows[c], asof) for c in FLOW_TAGS}
        gross = ttm["gross_profit"]
        if gross is None and ttm["revenue"] is not None and ttm["cost"] is not None:
            gross = ttm["revenue"] - ttm["cost"]
        assets = _latest(instants["assets"], asof)
        prev = None
        if assets:
            year_ago = [v for e, v in instants["assets"].items() if _near(e, assets[0] - timedelta(days=365), 20)]
            prev = year_ago[0] if year_ago else None
        equity, shares = _latest(instants["equity"], asof), _latest(instants["shares"], asof)
        out.append({"ticker": ticker, "available_date": asof, "shares": shares[1] if shares else None,
                    "revenue_ttm": ttm["revenue"], "gross_profit_ttm": gross, "net_income_ttm": ttm["net_income"],
                    "cfo_ttm": ttm["cfo"], "assets": assets[1] if assets else None,
                    "equity": equity[1] if equity else None, "assets_prev": prev})  # fmt: skip
    return out
