"""Polars version compatibility helpers."""

from __future__ import annotations

import inspect
import polars as pl

_MIN_KEY = "min_samples" if "min_samples" in inspect.signature(pl.Expr.rolling_mean).parameters else "min_periods"


def min_kw(n: int) -> dict[str, int]:
    """Return version-safe rolling min_samples/min_periods keyword argument."""
    return {_MIN_KEY: n}
