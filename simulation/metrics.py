"""Statistical performance & overfitting tests: PSR, DSR, PBO, Reality Check, SPA."""

from __future__ import annotations

import logging
from itertools import combinations
from typing import Any

import numpy as np
from scipy import stats

logger = logging.getLogger(__name__)


def probabilistic_sharpe_ratio(
    returns: np.ndarray,
    sr_benchmark: float = 0.0,
    annualization: float = 252.0,
) -> float:
    """Probabilistic Sharpe Ratio (Bailey & Lopez de Prado, 2012).

    Uses Pearson (non-excess) kurtosis ``stats.kurtosis(returns, fisher=False)``
    per the paper's variance formula, and un-annualized per-period Sharpe ratios
    for standard error calculation.
    """
    rets = np.asarray(returns, dtype=np.float64)
    rets = rets[np.isfinite(rets)]
    n = len(rets)
    if n < 10:
        return 0.0

    std = float(rets.std(ddof=1))
    if std < 1e-12:
        return 1.0 if rets.mean() > 0 else 0.0

    # Compute per-period SR and benchmark SR consistently
    sr_period = float(rets.mean()) / std
    sr_bench_period = float(sr_benchmark) / np.sqrt(annualization)

    skew = float(stats.skew(rets, bias=False))
    # Pearson kurtosis (normal == 3.0 -> (kurt - 1)/4 == 0.5)
    kurt_pearson = float(stats.kurtosis(rets, fisher=False, bias=False))

    var_sr = (1.0 - skew * sr_period + ((kurt_pearson - 1.0) / 4.0) * (sr_period**2)) / max(n - 1, 1)
    se_sr = float(np.sqrt(max(var_sr, 1e-12)))

    return float(stats.norm.cdf((sr_period - sr_bench_period) / se_sr))


def deflated_sharpe_ratio(
    returns: np.ndarray,
    n_trials: int,
    trial_sharpes: np.ndarray | None = None,
    annualization: float = 252.0,
) -> float:
    """Deflated Sharpe Ratio (Bailey & Lopez de Prado, 2014).

    Corrects for multiple testing across ``n_trials`` using the cross-sectional
    standard deviation of trial Sharpe ratios (when available) and the exact
    Euler-Mascheroni extreme-value expectation. Safe for ``n_trials == 1``.
    """
    rets = np.asarray(returns, dtype=np.float64)
    rets = rets[np.isfinite(rets)]
    if len(rets) < 10 or n_trials < 1:
        return 0.0

    if n_trials == 1:
        return probabilistic_sharpe_ratio(rets, sr_benchmark=0.0, annualization=annualization)

    if trial_sharpes is not None and len(trial_sharpes) > 1:
        sr_std = float(np.std(np.asarray(trial_sharpes, dtype=np.float64), ddof=1))
        sr_std = max(sr_std, 1e-6)
    else:
        # Fallback: standard error scale of Sharpe across T observations
        sr_std = float(np.sqrt(annualization / max(len(rets), 1)))

    euler_gamma = 0.5772156649015329
    z1 = float(stats.norm.ppf(1.0 - 1.0 / n_trials))
    z2 = float(stats.norm.ppf(1.0 - 1.0 / (n_trials * np.e)))
    e_max_sr = sr_std * ((1.0 - euler_gamma) * z1 + euler_gamma * z2)

    return probabilistic_sharpe_ratio(rets, sr_benchmark=e_max_sr, annualization=annualization)


def probability_of_backtest_overfitting(
    trial_returns: np.ndarray,
    n_splits: int = 8,
    annualization: float = 252.0,
) -> dict[str, Any]:
    """Probability of Backtest Overfitting (Bailey et al., 2017 — CSCV).

    Parameters
    ----------
    trial_returns : np.ndarray
        Matrix of shape ``(n_periods, n_trials)`` containing daily returns for
        each candidate model/hyperparameter configuration.
    n_splits : int
        Even number of chronological blocks ``S`` for Combinatorially Symmetric CV.

    Returns
    -------
    dict[str, Any]
        ``pbo`` in [0, 1], ``logits`` array, and ``n_combinations``.
    """
    mat = np.asarray(trial_returns, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[1] < 2 or n_splits < 4 or n_splits % 2 != 0:
        return {"pbo": 0.5, "logits": [], "n_combinations": 0}

    n_periods, n_trials = mat.shape
    block_len = n_periods // n_splits
    if block_len < 5:
        return {"pbo": 0.5, "logits": [], "n_combinations": 0}

    blocks = [mat[i * block_len : (i + 1) * block_len] for i in range(n_splits)]
    half = n_splits // 2
    logits: list[float] = []

    def _sharpe_vec(m: np.ndarray) -> np.ndarray:
        mu = np.nanmean(m, axis=0)
        sd = np.nanstd(m, axis=0, ddof=1)
        return np.where(sd > 1e-12, (mu / sd) * np.sqrt(annualization), 0.0)

    for is_indices in combinations(range(n_splits), half):
        oos_indices = [i for i in range(n_splits) if i not in is_indices]
        is_mat = np.vstack([blocks[i] for i in is_indices])
        oos_mat = np.vstack([blocks[i] for i in oos_indices])

        sr_is = _sharpe_vec(is_mat)
        sr_oos = _sharpe_vec(oos_mat)

        best_idx = int(np.argmax(sr_is))
        best_oos = sr_oos[best_idx]
        # Relative OOS rank omega_c in (0, 1)
        rank_pos = float(np.sum(sr_oos <= best_oos))
        omega = np.clip(rank_pos / (n_trials + 1.0), 1e-4, 1.0 - 1e-4)
        logits.append(float(np.log(omega / (1.0 - omega))))

    arr_logits = np.asarray(logits, dtype=np.float64)
    pbo = float(np.mean(arr_logits <= 0.0)) if len(arr_logits) > 0 else 0.5
    return {"pbo": round(pbo, 4), "logits": logits, "n_combinations": len(logits)}


def _stationary_bootstrap_indices(
    n_periods: int,
    avg_block_len: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Politis-Romano (1994) stationary bootstrap indices."""
    p = 1.0 / max(avg_block_len, 1)
    idx = np.empty(n_periods, dtype=np.int64)
    idx[0] = int(rng.integers(0, n_periods))
    for t in range(1, n_periods):
        if rng.random() < p:
            idx[t] = int(rng.integers(0, n_periods))
        else:
            idx[t] = (idx[t - 1] + 1) % n_periods
    return idx


def whites_reality_check(
    strategy_returns: np.ndarray,
    benchmark_returns: np.ndarray | None = None,
    n_bootstrap: int = 500,
    avg_block_len: int = 10,
    seed: int = 42,
) -> dict[str, float]:
    """White's (2000) Reality Check test across ``n_models`` competing strategies."""
    mat = np.asarray(strategy_returns, dtype=np.float64)
    if mat.ndim == 1:
        mat = mat[:, None]
    n_periods = mat.shape[0]
    bench = np.zeros((n_periods, 1), dtype=np.float64) if benchmark_returns is None else np.asarray(benchmark_returns, dtype=np.float64).reshape(-1, 1)

    diff = mat - bench
    mean_diff = np.nanmean(diff, axis=0)
    t_obs = float(np.sqrt(n_periods) * np.max(mean_diff))

    centered = diff - mean_diff
    rng = np.random.default_rng(seed)
    boot_stats = np.empty(n_bootstrap, dtype=np.float64)
    for b in range(n_bootstrap):
        b_idx = _stationary_bootstrap_indices(n_periods, avg_block_len, rng)
        boot_mean = np.nanmean(centered[b_idx], axis=0)
        boot_stats[b] = float(np.sqrt(n_periods) * np.max(boot_mean))

    p_value = float(np.mean(boot_stats >= t_obs))
    return {"test_stat": round(t_obs, 4), "p_value": round(p_value, 4)}


def hansens_spa_test(
    strategy_returns: np.ndarray,
    benchmark_returns: np.ndarray | None = None,
    n_bootstrap: int = 500,
    avg_block_len: int = 10,
    seed: int = 42,
) -> dict[str, float]:
    """Hansen's (2005) Superior Predictive Ability (SPA) test (studentized + sample-dependent recentering)."""
    mat = np.asarray(strategy_returns, dtype=np.float64)
    if mat.ndim == 1:
        mat = mat[:, None]
    n_periods = mat.shape[0]
    bench = np.zeros((n_periods, 1), dtype=np.float64) if benchmark_returns is None else np.asarray(benchmark_returns, dtype=np.float64).reshape(-1, 1)

    diff = mat - bench
    mean_diff = np.nanmean(diff, axis=0)
    std_diff = np.maximum(np.nanstd(diff, axis=0, ddof=1), 1e-8)

    t_obs = float(np.max(np.maximum(0.0, np.sqrt(n_periods) * mean_diff / std_diff)))

    # Hansen (2005) consistent recentering threshold removes obviously inferior strategies
    threshold = -std_diff * np.sqrt(2.0 * np.log(np.log(max(n_periods, 4))) / max(n_periods, 1))
    recenter = np.where(mean_diff >= threshold, mean_diff, 0.0)
    centered = diff - recenter

    rng = np.random.default_rng(seed)
    boot_stats = np.empty(n_bootstrap, dtype=np.float64)
    for b in range(n_bootstrap):
        b_idx = _stationary_bootstrap_indices(n_periods, avg_block_len, rng)
        b_mean = np.nanmean(centered[b_idx], axis=0)
        boot_stats[b] = float(np.max(np.maximum(0.0, np.sqrt(n_periods) * b_mean / std_diff)))

    p_value = float(np.mean(boot_stats >= t_obs))
    return {"spa_stat": round(t_obs, 4), "p_value": round(p_value, 4)}


def monte_carlo_simulation(
    returns: np.ndarray,
    n_sims: int = 1000,
    n_days: int = 252,
    initial_capital: float = 1_000_000,
) -> dict[str, Any]:
    """Monte Carlo simulation of portfolio paths."""
    mu = float(np.mean(returns))
    sigma = float(np.std(returns))

    rng = np.random.default_rng(42)
    sim_returns = rng.normal(mu, sigma, size=(n_sims, n_days))
    paths = initial_capital * np.cumprod(1.0 + sim_returns, axis=1)
    final_values = paths[:, -1]

    cummax = np.maximum.accumulate(paths, axis=1)
    drawdowns = (paths - cummax) / cummax
    max_dds = drawdowns.min(axis=1)

    return {
        "median_final": float(np.median(final_values)),
        "p5_final": float(np.percentile(final_values, 5)),
        "p95_final": float(np.percentile(final_values, 95)),
        "prob_loss": float(np.mean(final_values < initial_capital)),
        "median_max_dd": float(np.median(max_dds)),
        "mean_return": float(np.mean(final_values / initial_capital - 1.0)),
        "paths": paths,
    }


def factor_exposure(
    returns: np.ndarray,
    factors_df: np.ndarray,
    factor_names: list[str] | None = None,
) -> dict[str, Any]:
    """Compute factor exposures via OLS regression (Fama-French style)."""
    n_factors = factors_df.shape[1]
    if factor_names is None:
        factor_names = [f"Factor_{i + 1}" for i in range(n_factors)]

    X = np.column_stack([np.ones(len(returns)), factors_df])
    y = returns

    try:
        coeffs = np.linalg.lstsq(X, y, rcond=None)[0]
    except np.linalg.LinAlgError:
        return {"alpha": 0.0, "betas": {}, "r_squared": 0.0, "residual_vol": 0.0}

    alpha = coeffs[0]
    betas = {name: float(coeffs[i + 1]) for i, name in enumerate(factor_names)}

    y_pred = X @ coeffs
    ss_res = np.sum((y - y_pred) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    r_squared = 1.0 - ss_res / max(ss_tot, 1e-10)
    residual_vol = float((y - y_pred).std() * np.sqrt(252))

    return {
        "alpha": float(alpha) * 252.0,
        "betas": betas,
        "r_squared": float(r_squared),
        "residual_vol": residual_vol,
    }
