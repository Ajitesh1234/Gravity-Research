"""Performance tearsheet generation via QuantStats."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


def generate_tearsheet(
    returns: np.ndarray | Any,
    benchmark_returns: np.ndarray | Any | None = None,
    output_path: str | Path = "tearsheet.html",
    title: str = "Gravity Research Strategy",
) -> str:
    """Generate a full HTML tearsheet using QuantStats.

    Parameters
    ----------
    returns : np.ndarray or pd.Series
        Daily strategy returns.
    benchmark_returns : np.ndarray or pd.Series | None
        Daily benchmark returns (e.g. SPY).
    output_path : str | Path
        Where to save the HTML file.
    title : str
        Report title.

    Returns
    -------
    str
        Path to the generated HTML tearsheet.
    """
    import pandas as pd
    import quantstats as qs

    # Convert to pandas Series (QuantStats requires pandas)
    if isinstance(returns, np.ndarray):
        returns = pd.Series(returns)

    if benchmark_returns is not None and isinstance(benchmark_returns, np.ndarray):
        benchmark_returns = pd.Series(benchmark_returns)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    qs.reports.html(
        returns,
        benchmark=benchmark_returns,
        output=str(output_path),
        title=title,
        download_filename=str(output_path),
    )

    logger.info("Tearsheet saved to %s", output_path)
    return str(output_path)


def compute_summary_metrics(
    returns: np.ndarray,
    risk_free_rate: float = 0.05,
    annualization: float = 252.0,
) -> dict[str, float]:
    """Compute key performance summary metrics.

    Parameters
    ----------
    returns : np.ndarray
        Daily returns.
    risk_free_rate : float
        Annual risk-free rate.
    annualization : float
        Annualization factor.

    Returns
    -------
    dict
        Key performance metrics.
    """
    n = len(returns)
    if n < 2:
        return {}

    daily_rf = risk_free_rate / annualization
    excess = returns - daily_rf

    # Cumulative return
    cum_return = float(np.prod(1 + returns) - 1)

    # Annualized return
    ann_return = float((1 + cum_return) ** (annualization / n) - 1)

    # Annualized volatility
    ann_vol = float(returns.std() * np.sqrt(annualization))

    # Sharpe ratio
    sharpe = float(excess.mean() / max(excess.std(), 1e-10) * np.sqrt(annualization))

    # Sortino ratio (downside deviation)
    downside = returns[returns < 0]
    downside_std = float(downside.std() * np.sqrt(annualization)) if len(downside) > 1 else 1e-10
    sortino = float(ann_return / max(downside_std, 1e-10))

    # Max drawdown
    cum_wealth = np.cumprod(1 + returns)
    running_max = np.maximum.accumulate(cum_wealth)
    drawdowns = cum_wealth / running_max - 1
    max_dd = float(drawdowns.min())

    # Calmar ratio
    calmar = float(ann_return / max(abs(max_dd), 1e-10))

    # Win rate
    win_rate = float(np.mean(returns > 0))

    # Profit factor
    gross_profits = returns[returns > 0].sum() if np.any(returns > 0) else 0
    gross_losses = abs(returns[returns < 0].sum()) if np.any(returns < 0) else 1e-10
    profit_factor = float(gross_profits / max(gross_losses, 1e-10))

    return {
        "total_return": cum_return,
        "annualized_return": ann_return,
        "annualized_volatility": ann_vol,
        "sharpe_ratio": sharpe,
        "sortino_ratio": sortino,
        "max_drawdown": max_dd,
        "calmar_ratio": calmar,
        "win_rate": win_rate,
        "profit_factor": profit_factor,
        "n_observations": n,
    }
