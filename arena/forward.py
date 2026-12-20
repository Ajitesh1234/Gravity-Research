"""Forward test: score the weekly signals against what actually happened AFTER they were published.

The rules are fixed in docs/FORWARD_TEST.md (written before any result existed). In short:
  * signals come from the weekly GitHub Actions job and are committed to the `signals` branch (public history),
  * only files produced by the final code and models count (the first is signals_20261217.csv),
  * entry = open of the first trading day after the signal's data date, exit = close of the h-th trading day (h = 5, 20),
  * every stock's return is measured against the average of the scored stocks (equal weight), so market moves cancel out.
"""

from __future__ import annotations

import io
import urllib.error
import urllib.request
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any

import numpy as np
import pandas as pd

from arena.stats import mean_excess_interval

USER = "Ajitesh1234"
REPO = "Gravity-Research"
FREEZE_FILE_DATE = date(2026, 12, 17)  # first signal file made by the final code and models
MIN_GAP_DAYS = 3  # extra manual re-runs within 3 days of a counted snapshot are ignored
HORIZONS = (5, 20)
MIN_MATURED = {5: 12, 20: 24}  # matured weekly snapshots needed before a verdict is given
BLOCK = {5: 2, 20: 4}  # bootstrap block length (weeks): 20-day windows of weekly snapshots overlap
ASSET_CLASSES = ("us_equity", "india_equity", "crypto")
PRIMARY = "us_equity"  # the models were trained on US stocks only

RAW_URL = f"https://raw.githubusercontent.com/{USER}/{REPO}/signals/signals/signals_{{d}}.csv"
PRICE_URL = f"https://github.com/{USER}/{REPO}/releases/download/daily-data/{{a}}_latest.parquet"
HISTORY_URL = f"https://github.com/{USER}/{REPO}/commits/signals/signals/signals_{{d}}.csv"


# ----------------------------------------------------------------------------------------------
# Fetching (kept apart so tests and the app can replace it)
# ----------------------------------------------------------------------------------------------
def fetch_bytes(url: str, timeout: int = 30) -> bytes | None:
    """Download a URL; None when the file does not exist (404)."""
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return bytes(resp.read())
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return None
        raise


def discover_signal_texts(
    start: date, end: date, fetch: Callable[[str], bytes | None] = fetch_bytes, workers: int = 8
) -> dict[date, str]:
    """Try every day's file name from `start` to `end` (no GitHub API, so no rate limit) and keep the ones that exist."""
    days = [start + timedelta(days=i) for i in range((end - start).days + 1)]

    def one(d: date) -> tuple[date, str | None]:
        raw = fetch(RAW_URL.format(d=d.strftime("%Y%m%d")))
        return d, None if raw is None else raw.decode("utf-8")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        found = list(pool.map(one, days))
    return {d: text for d, text in found if text}


def fetch_prices(asset_class: str, fetch: Callable[[str], bytes | None] = fetch_bytes) -> pd.DataFrame:
    raw = fetch(PRICE_URL.format(a=asset_class))
    if raw is None:
        raise FileNotFoundError(f"no price file for {asset_class}")
    df = pd.read_parquet(io.BytesIO(raw), columns=["date", "ticker", "open", "close"])
    df["date"] = pd.to_datetime(df["date"])
    return df


# ----------------------------------------------------------------------------------------------
# Which signal files count
# ----------------------------------------------------------------------------------------------
def select_snapshots(run_dates: list[date], first: date = FREEZE_FILE_DATE, min_gap: int = MIN_GAP_DAYS) -> list[date]:
    """The counted snapshots: the first file on/after the freeze, then each file at least `min_gap` days after the last."""
    kept: list[date] = []
    for d in sorted(run_dates):
        if d < first:
            continue
        if not kept or (d - kept[-1]).days >= min_gap:
            kept.append(d)
    return kept


def parse_signals(run_date: date, text: str) -> pd.DataFrame:
    df = pd.read_csv(io.StringIO(text))
    df["date"] = pd.to_datetime(df["date"])
    df.insert(0, "run_date", pd.Timestamp(run_date))
    return df


# ----------------------------------------------------------------------------------------------
# Forward returns and scoring
# ----------------------------------------------------------------------------------------------
def forward_returns(signals: pd.DataFrame, prices: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Add entry/exit dates and the return of each signal row. Rows whose window is not complete yet are NaN."""
    by_ticker = {
        t: (g["date"].to_numpy("datetime64[ns]"), g["open"].to_numpy(float), g["close"].to_numpy(float))
        for t, g in prices.sort_values("date").groupby("ticker")
    }
    entries, exits, rets = [], [], []
    for t, d in zip(signals["ticker"], signals["date"], strict=True):
        dates, opens, closes = by_ticker.get(t, (np.array([], dtype="datetime64[ns]"), np.array([]), np.array([])))
        i = int(np.searchsorted(dates, np.datetime64(d), side="right"))  # first trading day AFTER the data date
        j = i + horizon - 1
        if j < len(dates) and opens[i] > 0 and np.isfinite(opens[i]) and np.isfinite(closes[j]):
            entries.append(pd.Timestamp(dates[i]))
            exits.append(pd.Timestamp(dates[j]))
            rets.append(closes[j] / opens[i] - 1.0)
        else:
            entries.append(pd.NaT)
            exits.append(pd.NaT)
            rets.append(np.nan)
    out = signals.copy()
    out["entry"], out["exit"], out["fwd_return"] = entries, exits, rets
    return out


def score_snapshot(rows: pd.DataFrame) -> dict[str, float]:
    """Rank IC, top-fifth excess and 'buy' signal excess for ONE snapshot (needs a complete window for most stocks)."""
    r = rows.dropna(subset=["fwd_return", "probability"])
    nan = float("nan")
    if len(r) < 10 or len(r) < 0.8 * len(rows):
        return {"n": float(len(r)), "ic": nan, "top_fifth_excess": nan, "buy_excess": nan, "n_buy": 0.0, "matured": 0.0}
    excess = r["fwd_return"] - r["fwd_return"].mean()
    ic = float(r["probability"].corr(r["fwd_return"], method="spearman"))
    k = max(1, round(0.2 * len(r)))
    top = r["probability"].rank(method="first", ascending=False) <= k
    buys = r["signal"] > 0
    return {
        "n": float(len(r)),
        "ic": ic,
        "top_fifth_excess": float(excess[top].mean()),
        "buy_excess": float(excess[buys].mean()) if buys.any() else nan,
        "n_buy": float(buys.sum()),
        "matured": 1.0,
    }


def evaluate(signals: pd.DataFrame, prices: dict[str, pd.DataFrame], horizon: int) -> pd.DataFrame:
    """One row per (snapshot, asset class) with its scores for the given horizon."""
    rows = []
    for ac, group in signals.groupby("asset_class"):
        if ac not in prices:
            continue
        scored = forward_returns(group, prices[str(ac)], horizon)
        for run_date, g in scored.groupby("run_date"):
            s = score_snapshot(g)
            rows.append({"asset_class": ac, "run_date": run_date, "horizon": horizon, "stocks": len(g), **s})
    return pd.DataFrame(rows)


@dataclass
class Summary:
    asset_class: str
    horizon: int
    snapshots: int
    matured: int
    needed: int
    ic: dict[str, float] = field(default_factory=dict)
    top: dict[str, float] = field(default_factory=dict)
    verdict: str = ""


def summarize(per_snapshot: pd.DataFrame, asset_class: str, horizon: int, n_boot: int = 3000) -> Summary:
    df = per_snapshot[(per_snapshot["asset_class"] == asset_class) & (per_snapshot["horizon"] == horizon)]
    done = df[df["matured"] == 1.0]
    needed = MIN_MATURED[horizon]
    s = Summary(asset_class, horizon, len(df), len(done), needed)
    if len(done) >= 3:
        s.ic = mean_excess_interval(done["ic"].to_numpy(), block=BLOCK[horizon], n_boot=n_boot)
        s.top = mean_excess_interval(done["top_fifth_excess"].to_numpy(), block=BLOCK[horizon], n_boot=n_boot)
    if len(done) < needed:
        s.verdict = f"TOO EARLY: {len(done)} of the {needed} matured weekly snapshots needed for a verdict."
    elif s.top and s.top["p_value"] < 0.05 and s.top["mean"] > 0:
        s.verdict = f"Evidence of skill so far (luck chance {s.top['p_value']:.3f}). Keep watching."
    else:
        luck = f"{s.top['p_value']:.3f}" if s.top else "n/a"
        s.verdict = f"No significant skill so far (luck chance {luck})."
    return s


@dataclass
class LiveData:
    signals: pd.DataFrame
    prices: dict[str, pd.DataFrame]
    run_dates: list[date]
    fetched_at: str = ""


def load_live(today: date | None = None, fetch: Callable[[str], bytes | None] = fetch_bytes) -> LiveData:
    """Download everything the forward page needs. Raises on network problems (the page shows a friendly message)."""
    today = today or date.today()
    texts = discover_signal_texts(FREEZE_FILE_DATE, max(today, FREEZE_FILE_DATE), fetch)
    kept = select_snapshots(list(texts))
    frames = [parse_signals(d, texts[d]) for d in kept]
    signals = (
        pd.concat(frames, ignore_index=True)
        if frames
        else pd.DataFrame(columns=["run_date", "date", "asset_class", "ticker", "probability", "signal"])
    )
    prices = {ac: fetch_prices(ac, fetch) for ac in ASSET_CLASSES}
    return LiveData(signals, prices, kept, pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d %H:%M UTC"))


def evaluate_all(live: LiveData) -> pd.DataFrame:
    if live.signals.empty:
        return pd.DataFrame()
    parts: list[Any] = [evaluate(live.signals, live.prices, h) for h in HORIZONS]
    return pd.concat(parts, ignore_index=True)
