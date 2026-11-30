"""HMM-based market regime detector using hmmlearn."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


class HMMRegimeDetector:
    """Gaussian HMM for market regime classification.

    Regimes are typically: low-vol bull, high-vol bear, transition/sideways.

    Parameters
    ----------
    n_regimes : int
        Number of hidden states (default 3).
    covariance_type : str
        HMM covariance type (default "full").
    n_iter : int
        Max EM iterations (default 200).
    random_state : int
        Random seed for reproducibility.
    """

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
        self.fitted: bool = False

    def fit(self, features: np.ndarray) -> "HMMRegimeDetector":
        """Fit the HMM on macro/market features.

        Parameters
        ----------
        features : np.ndarray
            Shape (n_samples, n_features). Typically: [vol, yield_slope, vix].

        Returns
        -------
        self
        """
        from hmmlearn.hmm import GaussianHMM

        self.model = GaussianHMM(
            n_components=self.n_regimes,
            covariance_type=self.covariance_type,
            n_iter=self.n_iter,
            random_state=self.random_state,
        )
        self.model.fit(features)
        self.fitted = True

        logger.info(
            "HMM fitted with %d regimes. Converged: %s",
            self.n_regimes,
            self.model.monitor_.converged,
        )
        return self

    def predict(self, features: np.ndarray) -> np.ndarray:
        """Predict regime labels via Viterbi decoding.

        Returns
        -------
        np.ndarray
            Integer regime labels, shape (n_samples,).
        """
        assert self.fitted, "Model must be fitted first"
        return self.model.predict(features)

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        """Return regime posterior probabilities.

        Returns
        -------
        np.ndarray
            Shape (n_samples, n_regimes).
        """
        assert self.fitted, "Model must be fitted first"
        return self.model.predict_proba(features)

    @property
    def transition_matrix(self) -> np.ndarray:
        """Return the transition probability matrix."""
        assert self.fitted, "Model must be fitted first"
        return self.model.transmat_

    @property
    def means(self) -> np.ndarray:
        """Return the means of each regime."""
        assert self.fitted, "Model must be fitted first"
        return self.model.means_
