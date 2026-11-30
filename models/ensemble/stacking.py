"""Stacking ensemble — meta-learner on out-of-fold predictions."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


class StackingEnsemble:
    """Stacking ensemble using Ridge or LightGBM as meta-learner.

    Collects out-of-fold (OOF) predictions from base models,
    then trains a meta-learner to combine them.

    Parameters
    ----------
    meta_learner : str
        Type of meta-learner: "ridge" or "lgbm".
    meta_params : dict
        Parameters for the meta-learner.
    """

    def __init__(
        self,
        meta_learner: str = "ridge",
        meta_params: dict[str, Any] | None = None,
    ) -> None:
        self.meta_learner_type = meta_learner
        self.meta_params = meta_params or {}
        self.meta_model: Any = None
        self.fitted: bool = False

    def fit(
        self,
        oof_predictions: np.ndarray,
        y: np.ndarray,
    ) -> "StackingEnsemble":
        """Train the meta-learner on OOF predictions.

        Parameters
        ----------
        oof_predictions : np.ndarray
            Shape (n_samples, n_base_models). Each column is one base model's OOF prediction.
        y : np.ndarray
            True labels, shape (n_samples,).

        Returns
        -------
        self
        """
        if self.meta_learner_type == "ridge":
            from sklearn.linear_model import RidgeClassifier

            self.meta_model = RidgeClassifier(
                alpha=self.meta_params.get("alpha", 1.0),
            )
        elif self.meta_learner_type == "lgbm":
            import lightgbm as lgb

            self.meta_model = lgb.LGBMClassifier(
                n_estimators=self.meta_params.get("n_estimators", 200),
                learning_rate=self.meta_params.get("learning_rate", 0.05),
                max_depth=self.meta_params.get("max_depth", 3),
                num_leaves=self.meta_params.get("num_leaves", 8),
                verbose=-1,
            )
        else:
            raise ValueError(f"Unknown meta learner: {self.meta_learner_type}")

        # Remove NaN rows
        mask = ~np.isnan(oof_predictions).any(axis=1)
        self.meta_model.fit(oof_predictions[mask], y[mask])
        self.fitted = True

        logger.info("Meta-learner fitted: %s", self.meta_learner_type)
        return self

    def predict(self, base_predictions: np.ndarray) -> np.ndarray:
        """Combine base model predictions via the meta-learner.

        Parameters
        ----------
        base_predictions : np.ndarray
            Shape (n_samples, n_base_models).

        Returns
        -------
        np.ndarray
            Final predictions, shape (n_samples,).
        """
        assert self.fitted, "Meta-learner must be fitted first"
        return self.meta_model.predict(base_predictions)

    def predict_proba(self, base_predictions: np.ndarray) -> np.ndarray:
        """Return probability predictions if the meta-learner supports it."""
        assert self.fitted, "Meta-learner must be fitted first"

        if hasattr(self.meta_model, "predict_proba"):
            return self.meta_model.predict_proba(base_predictions)

        # Ridge doesn't have predict_proba, use decision function
        if hasattr(self.meta_model, "decision_function"):
            scores = self.meta_model.decision_function(base_predictions)
            # Sigmoid transform
            probs = 1 / (1 + np.exp(-scores))
            return np.column_stack([1 - probs, probs])

        preds = self.meta_model.predict(base_predictions).astype(float)
        return np.column_stack([1 - preds, preds])
