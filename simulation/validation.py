"""Combinatorial Purged K-Fold Cross-Validation (CPCV).

Implementation based on de Prado, "Advances in Financial Machine Learning" (2018).
Supports date-grouped panel data so no single trading date is split across
train and test, and purging/embargo operate in trading-date units >= label horizon.
"""

from __future__ import annotations

import logging
from collections.abc import Generator
from itertools import combinations
from math import comb
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


class CombinatorialPurgedKFold:
    """Combinatorial Purged K-Fold Cross-Validation.

    Parameters
    ----------
    n_splits : int
        Number of contiguous date groups to split data into.
    n_test_groups : int
        Number of groups combined for each test fold.
    purge_gap : int
        Minimum number of unique dates (or rows when ungrouped) to purge before test boundaries.
    embargo_pct : float
        Fraction of unique dates (or rows) to embargo immediately after test boundaries.
    """

    def __init__(
        self,
        n_splits: int = 5,
        n_test_groups: int = 2,
        purge_gap: int = 20,
        embargo_pct: float = 0.02,
    ) -> None:
        if n_test_groups >= n_splits:
            raise ValueError("n_test_groups must be < n_splits")
        if purge_gap < 0:
            raise ValueError("purge_gap must be >= 0")
        self.n_splits = n_splits
        self.n_test_groups = n_test_groups
        self.purge_gap = purge_gap
        self.embargo_pct = embargo_pct

    @classmethod
    def from_training_config(cls, train_cfg: dict[str, Any]) -> CombinatorialPurgedKFold:
        """Instantiate CPCV from training.yaml while enforcing purge_gap >= max_holding_days."""
        cpcv_cfg = train_cfg.get("cpcv", {})
        horizon = int(train_cfg.get("labels", {}).get("triple_barrier", {}).get("max_holding_days", 20))
        purge_gap = int(cpcv_cfg.get("purge_gap", horizon))
        if purge_gap < horizon:
            raise ValueError(
                f"cpcv.purge_gap ({purge_gap}) must be >= labels.triple_barrier.max_holding_days ({horizon})"
            )
        return cls(
            n_splits=int(cpcv_cfg.get("n_splits", 5)),
            n_test_groups=int(cpcv_cfg.get("n_test_groups", 2)),
            purge_gap=purge_gap,
            embargo_pct=float(cpcv_cfg.get("embargo_pct", 0.02)),
        )

    def split(
        self,
        X: np.ndarray,
        y: np.ndarray | None = None,
        groups: np.ndarray | None = None,
    ) -> Generator[tuple[np.ndarray, np.ndarray], None, None]:
        """Generate train/test indices with date-grouped purging and embargo."""
        n_samples = X.shape[0]
        group_pos: np.ndarray
        if groups is None:
            group_pos = np.arange(n_samples, dtype=np.int64)
            n_units = n_samples
        else:
            if len(groups) != n_samples:
                raise ValueError("groups length must match X.shape[0]")
            # Preserve chronological order of unique sorted dates/groups
            unique_groups = np.unique(groups)
            group_pos = np.asarray(np.searchsorted(unique_groups, groups), dtype=np.int64)
            n_units = len(unique_groups)

        if n_units < self.n_splits:
            raise ValueError(f"Number of unique groups ({n_units}) must be >= n_splits ({self.n_splits})")

        group_size = n_units // self.n_splits
        unit_boundaries: list[tuple[int, int]] = []
        for i in range(self.n_splits):
            start = i * group_size
            end = (i + 1) * group_size if i < self.n_splits - 1 else n_units
            unit_boundaries.append((start, end))

        embargo_size = max(int(n_units * self.embargo_pct), self.purge_gap)

        for test_group_indices in combinations(range(self.n_splits), self.n_test_groups):
            # Merge adjacent test groups into contiguous unit intervals [t_start, t_end)
            raw_ranges = [unit_boundaries[gi] for gi in test_group_indices]
            merged_ranges: list[tuple[int, int]] = []
            for s, e in sorted(raw_ranges):
                if merged_ranges and s <= merged_ranges[-1][1]:
                    merged_ranges[-1] = (merged_ranges[-1][0], max(merged_ranges[-1][1], e))
                else:
                    merged_ranges.append((s, e))

            test_mask = np.zeros(n_units, dtype=bool)
            purge_or_embargo_mask = np.zeros(n_units, dtype=bool)

            for t_start, t_end in merged_ranges:
                test_mask[t_start:t_end] = True
                # Purge strictly `purge_gap` units before t_start (so t_start - pos > purge_gap)
                p_lo = max(0, t_start - self.purge_gap)
                purge_or_embargo_mask[p_lo:t_start] = True
                # Embargo strictly `embargo_size` units after t_end - 1 (last test unit)
                e_hi = min(n_units, t_end + embargo_size)
                purge_or_embargo_mask[t_end:e_hi] = True

            sample_is_test = test_mask[group_pos]
            sample_is_train = (~test_mask[group_pos]) & (~purge_or_embargo_mask[group_pos])

            yield np.flatnonzero(sample_is_train), np.flatnonzero(sample_is_test)

    def get_n_splits(
        self,
        X: np.ndarray | None = None,
        y: np.ndarray | None = None,
        groups: np.ndarray | None = None,
    ) -> int:
        """Return the number of train/test splits."""
        return comb(self.n_splits, self.n_test_groups)

    def __repr__(self) -> str:
        return (
            f"CombinatorialPurgedKFold(n_splits={self.n_splits}, "
            f"n_test_groups={self.n_test_groups}, "
            f"purge_gap={self.purge_gap}, "
            f"embargo_pct={self.embargo_pct})"
        )
