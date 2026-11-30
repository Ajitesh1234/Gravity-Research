"""Advanced performance metrics — PSR, DSR, Monte Carlo, Factor Attribution."""

from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger(__name__)


def probabilistic_sharpe_ratio(
    returns: np.ndarray,
    sr_benchmark: float = 0.0,
    annualization: float = 252.0,
) -> float:
    """Probabilistic Sharpe Ratio (Bailey & Lopez de Prado, 2012).

    Tests whether the observed Sharpe ratio is statistically significant
    above a benchmark, accounting for skewness and kurtosis.

    Parameters
    ----------
    returns : np.ndarray
        Daily returns, shape (n_days,).
    sr_benchmark : float
        Benchmark Sharpe ratio to test against (default 0).
    annualization : float
        Annualization factor (252 for daily).

    Returns
    -------
    float
        PSR value in [0, 1]. Values > 0.95 indicate 95% confidence.
    """
    from scipy import stats

    n = len(returns)
    if n < 10:
        return 0.0

    sr = returns.mean() / max(returns.std(), 1e-10) * np.sqrt(annualization)
    skew = float(stats.skew(returns))
    kurt = float(stats.kurtosis(returns))

    # Standard error of Sharpe ratio
    se_sr = np.sqrt(
        (1 - skew * sr + (kurt - 1) / 4 * sr**2) / (n - 1)
    )

    if se_sr < 1e-10:
        return 1.0 if sr > sr_benchmark else 0.0

    psr = float(stats.norm.cdf((sr - sr_benchmark) / se_sr))
    return psr


def deflated_sharpe_ratio(
    returns: np.ndarray,
    n_trials: int,
    annualization: float = 252.0,
) -> float:
    """Deflated Sharpe Ratio (Bailey & Lopez de Prado, 2014).

    Adjusts the Sharpe ratio for the number of trials (strategies tested),
    correcting for multiple testing bias.

    Parameters
    ----------
    returns : np.ndarray
        Daily returns of the selected strategy.
    n_trials : int
        Number of strategies/parameter combinations tested.
    annualization : float
        Annualization factor.

    Returns
    -------
    float
        DSR value in [0, 1].
    """
    from scipy import stats

    n = len(returns)
    if n < 10 or n_trials < 1:
        return 0.0

    sr = returns.mean() / max(returns.std(), 1e-10) * np.sqrt(annualization)

    # Expected maximum Sharpe ratio under null (Euler-Mascheroni approx)
    euler_mascheroni = 0.5772156649
    e_max_sr = np.sqrt(2 * np.log(n_trials)) - (
        np.log(np.pi) + euler_mascheroni
    ) / (2 * np.sqrt(2 * np.log(n_trials)))

    return probabilistic_sharpe_ratio(returns, sr_benchmark=e_max_sr, annualization=annualization)


def monte_carlo_simulation(
    returns: np.ndarray,
    n_sims: int = 1000,
    n_days: int = 252,
    initial_capital: float = 1_000_000,
) -> dict:
    """Monte Carlo simulation of portfolio paths.

    Parameters
    ----------
    returns : np.ndarray
        Historical daily returns.
    n_sims : int
        Number of simulations.
    n_days : int
        Forward simulation horizon in days.
    initial_capital : float
        Starting capital.

    Returns
    -------
    dict
        Keys: median_final, p5_final, p95_final, prob_loss,
        median_max_dd, paths (np.ndarray shape (n_sims, n_days)).
    """
    mu = returns.mean()
    sigma = returns.std()

    # Generate random paths
    rng = np.random.default_rng(42)
    sim_returns = rng.normal(mu, sigma, size=(n_sims, n_days))

    # Cumulative wealth paths
    paths = initial_capital * np.cumprod(1 + sim_returns, axis=1)

    # Final values
    final_values = paths[:, -1]

    # Maximum drawdowns per path
    cummax = np.maximum.accumulate(paths, axis=1)
    drawdowns = (paths - cummax) / cummax
    max_dds = drawdowns.min(axis=1)

    result = {
        "median_final": float(np.median(final_values)),
        "p5_final": float(np.percentile(final_values, 5)),
        "p95_final": float(np.percentile(final_values, 95)),
        "prob_loss": float(np.mean(final_values < initial_capital)),
        "median_max_dd": float(np.median(max_dds)),
        "mean_return": float(np.mean(final_values / initial_capital - 1)),
        "paths": paths,
    }

    logger.info(
        "Monte Carlo: median final=%.0f, P5=%.0f, P95=%.0f, P(loss)=%.1f%%",
        result["median_final"],
        result["p5_final"],
        result["p95_final"],
        result["prob_loss"] * 100,
    )

    return result


def factor_exposure(
    returns: np.ndarray,
    factors_df: np.ndarray,
    factor_names: list[str] | None = None,
) -> dict:
    """Compute factor exposures via OLS regression (Fama-French style).

    Parameters
    ----------
    returns : np.ndarray
        Strategy excess returns, shape (n_days,).
    factors_df : np.ndarray
        Factor returns, shape (n_days, n_factors).
    factor_names : list[str] | None
        Names for the factors (default: Factor_1, Factor_2, ...).

    Returns
    -------
    dict
        Keys: alpha, betas (dict), r_squared, residual_vol.
    """
    from scipy import stats as sp_stats

    n_factors = factors_df.shape[1]
    if factor_names is None:
        factor_names = [f"Factor_{i+1}" for i in range(n_factors)]

    # Add constant for intercept
    X = np.column_stack([np.ones(len(returns)), factors_df])
    y = returns

    # OLS: β = (X'X)^-1 X'y
    try:
        coeffs = np.linalg.lstsq(X, y, rcond=None)[0]
    except np.linalg.LinAlgError:
        return {"alpha": 0.0, "betas": {}, "r_squared": 0.0, "residual_vol": 0.0}

    alpha = coeffs[0]
    betas = {name: float(coeffs[i + 1]) for i, name in enumerate(factor_names)}

    # R-squared
    y_pred = X @ coeffs
    ss_res = np.sum((y - y_pred) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    r_squared = 1 - ss_res / max(ss_tot, 1e-10)

    residuals = y - y_pred
    residual_vol = float(residuals.std() * np.sqrt(252))

    return {
        "alpha": float(alpha) * 252,  # Annualized
        "betas": betas,
        "r_squared": float(r_squared),
        "residual_vol": residual_vol,
    }
