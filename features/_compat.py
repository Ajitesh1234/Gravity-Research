"""Polars version compatibility helpers."""

from __future__ import annotations

import inspect

import polars as pl

_MIN_KEY = "min_samples" if "min_samples" in inspect.signature(pl.Expr.rolling_mean).parameters else "min_periods"


def min_kw(n: int) -> dict[str, int]:
    """Return version-safe rolling min_samples/min_periods keyword argument."""
    return {_MIN_KEY: n}


def r_mean(expr: pl.Expr, window_size: int, min_n: int = 1) -> pl.Expr:
    if _MIN_KEY == "min_samples":
        return expr.rolling_mean(window_size=window_size, min_samples=min_n)
    return expr.rolling_mean(window_size=window_size, min_periods=min_n)  # type: ignore[call-arg]


def r_std(expr: pl.Expr, window_size: int, min_n: int = 2) -> pl.Expr:
    if _MIN_KEY == "min_samples":
        return expr.rolling_std(window_size=window_size, min_samples=min_n)
    return expr.rolling_std(window_size=window_size, min_periods=min_n)  # type: ignore[call-arg]


def r_sum(expr: pl.Expr, window_size: int, min_n: int = 1) -> pl.Expr:
    if _MIN_KEY == "min_samples":
        return expr.rolling_sum(window_size=window_size, min_samples=min_n)
    return expr.rolling_sum(window_size=window_size, min_periods=min_n)  # type: ignore[call-arg]


def r_var(expr: pl.Expr, window_size: int, min_n: int = 2) -> pl.Expr:
    if _MIN_KEY == "min_samples":
        return expr.rolling_var(window_size=window_size, min_samples=min_n)
    return expr.rolling_var(window_size=window_size, min_periods=min_n)  # type: ignore[call-arg]


def r_max(expr: pl.Expr, window_size: int, min_n: int = 1) -> pl.Expr:
    if _MIN_KEY == "min_samples":
        return expr.rolling_max(window_size=window_size, min_samples=min_n)
    return expr.rolling_max(window_size=window_size, min_periods=min_n)  # type: ignore[call-arg]
