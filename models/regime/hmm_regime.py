"""Causal HMM market regime detector (filtered-only probabilities & expanding refits)."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


def _logsumexp(arr: np.ndarray) -> float:
    m = float(np.max(arr))
    if not np.isfinite(m):
        return float("-inf")
    return m + float(np.log(np.sum(np.exp(arr - m))))


class HMMRegimeDetector:
    """Gaussian HMM with causal forward-only filtering and expanding-window refits."""

    def __init__(
        self,
        n_regimes: int = 3,
        covariance_type: str = "full",
        n_iter: int = 200,
        random_state: int = 42,
    ) -> None:
        self.n_regimes = n_regimes
        self.covariance_type = covariance_type
        self.n_iter = n_iter
        self.random_state = random_state
        self.model: Any = None
        self.state_order_: np.ndarray | None = None
        self.fitted: bool = False

    def fit(self, features: np.ndarray) -> HMMRegimeDetector:
        """Fit GaussianHMM strictly on the supplied training prefix."""
        from hmmlearn.hmm import GaussianHMM

        X = np.asarray(features, dtype=np.float64)
        self.model = GaussianHMM(
            n_components=self.n_regimes,
            covariance_type=self.covariance_type,
            n_iter=self.n_iter,
            random_state=self.random_state,
        )
        self.model.fit(X)
        # Canonical ordering by first feature mean (e.g. volatility: 0=low, K-1=high)
        self.state_order_ = np.argsort(self.model.means_[:, 0])
        self.fitted = True

        logger.info(
            "HMM fitted with %d regimes. Converged: %s",
            self.n_regimes,
            self.model.monitor_.converged,
        )
        return self

    def predict_filtered_proba(self, features: np.ndarray) -> np.ndarray:
        """Compute causal filtered probabilities P(S_t | x_1:t) via forward recursion only.

        Never uses observations at > t (unlike hmmlearn.predict_proba / predict).
        """
        assert self.fitted, "Model must be fitted first"
        X = np.asarray(features, dtype=np.float64)
        n_samples = X.shape[0]
        if n_samples == 0:
            return np.empty((0, self.n_regimes), dtype=np.float64)

        log_emiss = self.model._compute_log_likelihood(X)
        log_start = np.log(np.clip(self.model.startprob_, 1e-12, 1.0))
        log_trans = np.log(np.clip(self.model.transmat_, 1e-12, 1.0))

        filtered = np.empty((n_samples, self.n_regimes), dtype=np.float64)
        log_alpha = log_start + log_emiss[0]
        log_alpha -= _logsumexp(log_alpha)
        filtered[0] = np.exp(log_alpha)

        for t in range(1, n_samples):
            # alpha_t(j) = emiss_t(j) * sum_i alpha_{t-1}(i) * A_{ij}
            next_log = np.empty(self.n_regimes, dtype=np.float64)
            for j in range(self.n_regimes):
                next_log[j] = log_emiss[t, j] + _logsumexp(log_alpha + log_trans[:, j])
            next_log -= _logsumexp(next_log)
            log_alpha = next_log
            filtered[t] = np.exp(log_alpha)

        if self.state_order_ is not None:
            return np.asarray(filtered[:, self.state_order_], dtype=np.float64)
        return filtered

    def predict_filtered(self, features: np.ndarray) -> np.ndarray:
        """Return causal filtered regime argmax labels."""
        probs = self.predict_filtered_proba(features)
        return np.argmax(probs, axis=1)

    @classmethod
    def expanding_refit_filter(
        cls,
        features: np.ndarray,
        n_regimes: int = 3,
        min_train_size: int = 252,
        refit_frequency: int = 63,
        covariance_type: str = "diag",
        random_state: int = 42,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Run leak-free expanding-window HMM refits and forward-only filtering.

        Samples prior to ``min_train_size`` receive NaN probabilities and ``-1``
        labels so no in-sample EM fit leaks into backtest evaluations.
        """
        X = np.asarray(features, dtype=np.float64)
        n_samples = X.shape[0]
        probs = np.full((n_samples, n_regimes), np.nan, dtype=np.float64)
        labels = np.full(n_samples, -1, dtype=np.int64)

        if n_samples <= min_train_size:
            return labels, probs

        for t_refit in range(min_train_size, n_samples, refit_frequency):
            t_end = min(t_refit + refit_frequency, n_samples)
            det = cls(
                n_regimes=n_regimes,
                covariance_type=covariance_type,
                random_state=random_state,
            ).fit(X[:t_refit])
            # Run forward filter up to t_end and slice strictly [t_refit:t_end]
            filt = det.predict_filtered_proba(X[:t_end])
            probs[t_refit:t_end] = filt[t_refit:t_end]
            labels[t_refit:t_end] = np.argmax(filt[t_refit:t_end], axis=1)

        return labels, probs

    def predict(self, features: np.ndarray) -> np.ndarray:
        """Deprecated smoothed Viterbi predict — forwards to causal ``predict_filtered``."""
        logger.warning("HMMRegimeDetector.predict() forwarded to causal predict_filtered() to prevent lookahead")
        return self.predict_filtered(features)

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        """Deprecated smoothed posterior — forwards to causal ``predict_filtered_proba``."""
        logger.warning("HMMRegimeDetector.predict_proba() forwarded to causal predict_filtered_proba()")
        return self.predict_filtered_proba(features)

    @property
    def transition_matrix(self) -> np.ndarray:
        assert self.fitted, "Model must be fitted first"
        return self.model.transmat_

    @property
    def means(self) -> np.ndarray:
        assert self.fitted, "Model must be fitted first"
        return self.model.means_
