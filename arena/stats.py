"""Statistics for the Model Arena: is a result skill, or just luck?

Three tools, all UI-free:
  * block bootstrap confidence intervals for "average excess return vs buy & hold"
  * percentile of a model among many RANDOM pickers (the luck control)
  * a Reality-Check style test across all models (corrects for trying several models and keeping the best)
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from arena.core import TRADING_DAYS, Results, Scenario, compute_metrics, wide_returns

BENCH = "buy_hold"
RANDOM = "random_top_k"
DEFAULT_BLOCK = 10  # trading days kept together when resampling (daily returns are not independent)


def block_bootstrap_means(x: np.ndarray, block: int, n_boot: int, seed: int = 0) -> np.ndarray:
    """Means of `n_boot` circular block-bootstrap resamples of the rows of x (T x K). Returns (n_boot x K)."""
    arr = np.asarray(x, dtype=float)
    if arr.ndim == 1:
        arr = arr[:, None]
    t, k = arr.shape
    block = max(1, min(block, t))
    n_blocks = -(-t // block)
    last_len = t - (n_blocks - 1) * block
    ext = np.vstack([arr, arr[: block - 1]]) if block > 1 else arr
    cs = np.vstack([np.zeros((1, k)), np.cumsum(ext, axis=0)])
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, t, size=(n_boot, n_blocks))
    sums = cs[starts + block] - cs[starts]
    last = starts[:, -1]
    sums[:, -1, :] = cs[last + last_len] - cs[last]
    return np.asarray(sums.sum(axis=1) / t)


def mean_excess_interval(
    excess: np.ndarray, block: int = DEFAULT_BLOCK, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05
) -> dict[str, float]:
    """Mean daily excess return with a bootstrap interval and a one-sided p-value (H0: mean <= 0)."""
    x = np.asarray(excess, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 5:
        nan = float("nan")
        return {"mean": nan, "low": nan, "high": nan, "p_value": nan, "n": float(len(x))}
    obs = float(x.mean())
    means = block_bootstrap_means(x, block, n_boot, seed)[:, 0]
    low, high = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    p = float(np.mean((means - obs) >= obs))  # recentred: how often luck alone gives a mean at least this good
    return {"mean": obs, "low": float(low), "high": float(high), "p_value": p, "n": float(len(x))}


def reality_check(excess: np.ndarray, block: int = DEFAULT_BLOCK, n_boot: int = 2000, seed: int = 0) -> dict[str, Any]:
    """Is the BEST of K models better than the benchmark, after accounting for having tried K models?

    `excess` is (T x K) daily excess returns (model minus benchmark). Studentised Hansen-style SPA test with a
    block bootstrap. Returns the p-value (small = unlikely to be luck), plus per-model t statistics.
    """
    x = np.asarray(excess, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    t, k = x.shape
    if t < 20:
        return {"p_value": float("nan"), "best": -1, "t_stats": [float("nan")] * k}
    mean = x.mean(axis=0)
    boot = block_bootstrap_means(x, block, n_boot, seed)  # (n_boot, K)
    sigma = np.maximum(boot.std(axis=0) * math.sqrt(t), 1e-12)
    t_stats = math.sqrt(t) * mean / sigma
    t_obs = max(float(t_stats.max()), 0.0)
    # recentre models that are not clearly bad; leave clearly bad ones at their (negative) mean
    keep = t_stats > -math.sqrt(2 * math.log(math.log(max(t, 3))))
    centre = np.where(keep, mean, 0.0)
    z = math.sqrt(t) * (boot - centre) / sigma
    t_star = np.maximum(z.max(axis=1), 0.0)
    return {
        "p_value": float(np.mean(t_star >= t_obs)),
        "best": int(np.argmax(t_stats)),
        "t_stats": [float(v) for v in t_stats],
    }


def sign_test_p(wins: int, n: int) -> float:
    """One-sided p-value: chance of at least `wins` wins out of `n` if each scenario were a fair coin flip."""
    if n <= 0:
        return float("nan")
    return float(sum(math.comb(n, i) for i in range(wins, n + 1)) / 2**n)


def percentile_below(value: float, draws: np.ndarray) -> float:
    """Percent of random draws that this value beats (0-100)."""
    d = np.asarray(draws, dtype=float)
    d = d[np.isfinite(d)]
    if len(d) == 0 or not math.isfinite(value):
        return float("nan")
    return float(100.0 * np.mean(d < value))


# ----------------------------------------------------------------------------------------------
# Per-scenario comparison
# ----------------------------------------------------------------------------------------------
def _total(r: pd.Series) -> float:
    return float(compute_metrics(r)["total_return"])


def scenario_comparison(
    results: Results, scenario: Scenario, model_ids: list[str], n_boot: int = 2000, block: int = DEFAULT_BLOCK
) -> pd.DataFrame:
    """For each selected model: return vs buy & hold (with interval and p-value) and rank among random pickers."""
    ids = [m for m in model_ids if m != BENCH]
    wide = wide_returns(results, scenario.id, [*ids, BENCH])
    if wide.empty or BENCH not in wide.columns:
        return pd.DataFrame()
    draws = None
    if results.random_draws is not None:
        d = results.random_draws
        draws = d.loc[d["scenario_id"] == scenario.id, "total_return"].to_numpy(dtype=float)
    bench_total = _total(wide[BENCH])
    rows = []
    for m in [c for c in wide.columns if c != BENCH]:
        excess = (wide[m] - wide[BENCH]).to_numpy()
        iv = mean_excess_interval(excess, block, n_boot)
        total = _total(wide[m])
        rows.append(
            {
                "model": results.models[m].name,
                "total_return": total,
                "vs_buy_hold": total - bench_total,
                "excess_per_year": iv["mean"] * TRADING_DAYS,
                "low": iv["low"] * TRADING_DAYS,
                "high": iv["high"] * TRADING_DAYS,
                "p_value": iv["p_value"],
                "beats_random_pct": float("nan") if draws is None else percentile_below(total, draws),
            }
        )
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------
# All scenarios together
# ----------------------------------------------------------------------------------------------
def pooled_returns(results: Results, model_ids: list[str]) -> pd.DataFrame:
    """Daily returns of all scenarios stitched in time order (the windows do not overlap). Index = 0..N-1."""
    frames = []
    for sc in sorted(results.scenarios, key=lambda s: s.start):
        w = wide_returns(results, sc.id, model_ids)
        if set(model_ids) <= set(w.columns) and not w.empty:
            frames.append(w)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def leaderboard(
    results: Results, model_ids: list[str], n_boot: int = 2000, block: int = DEFAULT_BLOCK
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """One row per model across ALL scenarios, plus the Reality-Check result for the real (non-benchmark) models."""
    ids = [m for m in model_ids if m != BENCH]
    pooled = pooled_returns(results, [*ids, BENCH])
    if pooled.empty:
        return pd.DataFrame(), {}

    per_scenario: dict[str, dict[str, float]] = {m: {} for m in ids}
    bench_tot: dict[str, float] = {}
    rand_median: dict[str, float] = {}
    for sc in results.scenarios:
        w = wide_returns(results, sc.id, [*ids, BENCH])
        if w.empty or BENCH not in w.columns:
            continue
        bench_tot[sc.id] = _total(w[BENCH])
        if results.random_draws is not None:
            d = results.random_draws
            vals = d.loc[d["scenario_id"] == sc.id, "total_return"].to_numpy(dtype=float)
            if len(vals):
                rand_median[sc.id] = float(np.median(vals))
        for m in w.columns:
            if m != BENCH:
                per_scenario[m][sc.id] = _total(w[m])

    rows = []
    for m in ids:
        tot = per_scenario[m]
        sids = [s for s in tot if s in bench_tot]
        beat_bh = sum(tot[s] > bench_tot[s] for s in sids)
        beat_rand = sum(tot[s] > rand_median[s] for s in sids if s in rand_median)
        excess = (pooled[m] - pooled[BENCH]).to_numpy()
        iv = mean_excess_interval(excess, block, n_boot)
        met = compute_metrics(pooled[m])
        rows.append(
            {
                "model": results.models[m].name,
                "scenarios": len(sids),
                "beat_buy_hold": beat_bh,
                "beat_random_median": beat_rand if rand_median else None,
                "p_vs_random": sign_test_p(beat_rand, len(rand_median)) if rand_median else float("nan"),
                "avg_vs_buy_hold": float(np.mean([tot[s] - bench_tot[s] for s in sids])) if sids else float("nan"),
                "excess_per_year": iv["mean"] * TRADING_DAYS,
                "low": iv["low"] * TRADING_DAYS,
                "high": iv["high"] * TRADING_DAYS,
                "p_value": iv["p_value"],
                "sharpe": met["sharpe"],
            }
        )
    table = pd.DataFrame(rows)

    real = [m for m in ids if not results.models[m].is_benchmark]
    rc: dict[str, Any] = {"models": [results.models[m].name for m in real], "n_days": len(pooled)}
    if real:
        ex = np.column_stack([(pooled[m] - pooled[BENCH]).to_numpy() for m in real])
        res = reality_check(ex, block, n_boot)
        rc["p_value"] = res["p_value"]
        rc["best_model"] = results.models[real[res["best"]]].name if res["best"] >= 0 else ""
    return table, rc
