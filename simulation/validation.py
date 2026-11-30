"""Combinatorial Purged K-Fold Cross-Validation (CPCV).

Implementation based on de Prado, "Advances in Financial Machine Learning" (2018).
Prevents information leakage in time-series financial data by:
1. Purging: Removing training observations near the test set boundary
2. Embargo: Adding a buffer after the test set before training resumes
3. Combinatorial: Testing all possible combinations of test groups
"""

from __future__ import annotations

import logging
from itertools import combinations
from typing import Generator

import numpy as np

logger = logging.getLogger(__name__)


class CombinatorialPurgedKFold:
    """Combinatorial Purged K-Fold Cross-Validation.

    Parameters
    ----------
    n_splits : int
        Number of folds (groups) to split data into.
    n_test_groups : int
        Number of groups to combine for each test set.
    purge_gap : int
        Number of observations to purge from training around test boundaries.
    embargo_pct : float
        Fraction of total observations to embargo after test set.
    """

    def __init__(
        self,
        n_splits: int = 5,
        n_test_groups: int = 2,
        purge_gap: int = 10,
        embargo_pct: float = 0.01,
    ) -> None:
        assert n_test_groups < n_splits, "n_test_groups must be < n_splits"
        self.n_splits = n_splits
        self.n_test_groups = n_test_groups
        self.purge_gap = purge_gap
        self.embargo_pct = embargo_pct

    def split(
        self,
        X: np.ndarray,
        y: np.ndarray | None = None,
        groups: np.ndarray | None = None,
    ) -> Generator[tuple[np.ndarray, np.ndarray], None, None]:
        """Generate train/test indices with purging and embargo.

        Parameters
        ----------
        X : np.ndarray
            Feature matrix, shape (n_samples, n_features).
        y : np.ndarray | None
            Labels (unused, for sklearn compatibility).
        groups : np.ndarray | None
            Group labels (unused, for sklearn compatibility).

        Yields
        ------
        tuple[np.ndarray, np.ndarray]
            Train indices and test indices.
        """
        n_samples = X.shape[0]
        indices = np.arange(n_samples)

        # Split into n_splits equal groups
        group_size = n_samples // self.n_splits
        group_boundaries = []
        for i in range(self.n_splits):
            start = i * group_size
            end = (i + 1) * group_size if i < self.n_splits - 1 else n_samples
            group_boundaries.append((start, end))

        embargo_size = int(n_samples * self.embargo_pct)

        # Generate all combinations of test groups
        for test_group_indices in combinations(range(self.n_splits), self.n_test_groups):
            test_indices = []
            test_ranges = []

            # Collect test indices
            for gi in test_group_indices:
                start, end = group_boundaries[gi]
                test_indices.extend(range(start, end))
                test_ranges.append((start, end))

            test_set = set(test_indices)

            # Build training set with purging and embargo
            train_indices = []
            for idx in indices:
                if idx in test_set:
                    continue

                # Check purge: skip if too close to any test boundary
                skip = False
                for t_start, t_end in test_ranges:
                    # Purge before test set
                    if t_start - self.purge_gap <= idx < t_start:
                        skip = True
                        break
                    # Embargo after test set
                    if t_end <= idx < t_end + embargo_size:
                        skip = True
                        break

                if not skip:
                    train_indices.append(idx)

            yield np.array(train_indices), np.array(test_indices)

    def get_n_splits(
        self,
        X: np.ndarray | None = None,
        y: np.ndarray | None = None,
        groups: np.ndarray | None = None,
    ) -> int:
        """Return the number of train/test splits."""
        from math import comb

        return comb(self.n_splits, self.n_test_groups)

    def __repr__(self) -> str:
        return (
            f"CombinatorialPurgedKFold(n_splits={self.n_splits}, "
            f"n_test_groups={self.n_test_groups}, "
            f"purge_gap={self.purge_gap}, "
            f"embargo_pct={self.embargo_pct})"
        )
