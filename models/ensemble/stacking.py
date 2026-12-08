"""Stacking & calibrated probability blending ensemble on OOF predictions."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


class StackingEnsemble:
    """Stacking ensemble with optional Platt probability calibration.

    Collects out-of-fold (OOF) probability predictions from base models,
    learns meta-weights (Logistic/Platt, Ridge, or LightGBM), and exports
    lightweight JSON calibration/blend parameters for ONNX runtime scoring.
    """

    def __init__(
        self,
        meta_learner: str = "logistic",
        meta_params: dict[str, Any] | None = None,
        calibrate: bool = True,
    ) -> None:
        self.meta_learner_type = meta_learner
        self.meta_params = meta_params or {}
        self.calibrate = calibrate
        self.meta_model: Any = None
        self.calibrator: Any = None
        self.fitted: bool = False

    def fit(
        self,
        oof_predictions: np.ndarray,
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> "StackingEnsemble":
        """Train the meta-learner and optional Platt calibrator on OOF predictions."""
        mask = ~np.isnan(oof_predictions).any(axis=1)
        X_clean = oof_predictions[mask]
        y_clean = y[mask]
        w_clean = sample_weight[mask] if sample_weight is not None else None

        if self.meta_learner_type == "logistic":
            from sklearn.linear_model import LogisticRegression

            self.meta_model = LogisticRegression(
                C=float(self.meta_params.get("C", 1.0)),
                max_iter=500,
            )
            self.meta_model.fit(X_clean, y_clean, sample_weight=w_clean)
        elif self.meta_learner_type == "ridge":
            from sklearn.linear_model import RidgeClassifier

            self.meta_model = RidgeClassifier(alpha=float(self.meta_params.get("alpha", 1.0)))
            self.meta_model.fit(X_clean, y_clean, sample_weight=w_clean)
        elif self.meta_learner_type == "lgbm":
            import lightgbm as lgb

            self.meta_model = lgb.LGBMClassifier(
                n_estimators=int(self.meta_params.get("n_estimators", 200)),
                learning_rate=float(self.meta_params.get("learning_rate", 0.05)),
                max_depth=int(self.meta_params.get("max_depth", 3)),
                num_leaves=int(self.meta_params.get("num_leaves", 8)),
                verbose=-1,
            )
            self.meta_model.fit(X_clean, y_clean, sample_weight=w_clean)
        else:
            raise ValueError(f"Unknown meta learner: {self.meta_learner_type}")

        if self.calibrate and self.meta_learner_type != "logistic":
            from sklearn.linear_model import LogisticRegression

            raw_scores = self._raw_positive_scores(X_clean).reshape(-1, 1)
            self.calibrator = LogisticRegression(C=1.0)
            self.calibrator.fit(raw_scores, y_clean)

        self.fitted = True
        logger.info("Meta-learner fitted: %s (calibrate=%s)", self.meta_learner_type, self.calibrate)
        return self

    def _raw_positive_scores(self, base_predictions: np.ndarray) -> np.ndarray:
        if hasattr(self.meta_model, "predict_proba"):
            return self.meta_model.predict_proba(base_predictions)[:, 1]
        if hasattr(self.meta_model, "decision_function"):
            scores = self.meta_model.decision_function(base_predictions)
            return 1.0 / (1.0 + np.exp(-np.clip(scores, -30.0, 30.0)))
        return self.meta_model.predict(base_predictions).astype(float)

    def predict(self, base_predictions: np.ndarray) -> np.ndarray:
        assert self.fitted, "Meta-learner must be fitted first"
        return (self.predict_proba(base_predictions)[:, 1] >= 0.5).astype(int)

    def predict_proba(self, base_predictions: np.ndarray) -> np.ndarray:
        assert self.fitted, "Meta-learner must be fitted first"
        if self.calibrator is not None:
            raw_scores = self._raw_positive_scores(base_predictions).reshape(-1, 1)
            return self.calibrator.predict_proba(raw_scores)
        pos = self._raw_positive_scores(base_predictions)
        return np.column_stack([1.0 - pos, pos])

    def export_blend_config(
        self,
        model_filenames: list[str],
        path: str | Path,
    ) -> dict[str, Any]:
        """Export linear stacking weights & intercept for lightweight ONNX runtime blending."""
        assert self.fitted, "Meta-learner must be fitted first"
        if hasattr(self.meta_model, "coef_") and hasattr(self.meta_model, "intercept_"):
            weights = np.asarray(self.meta_model.coef_).ravel().tolist()
            intercept = float(np.asarray(self.meta_model.intercept_).ravel()[0])
            mode = "logistic_logits"
        else:
            n = len(model_filenames)
            weights = [1.0 / n] * n
            intercept = 0.0
            mode = "equal_average"

        cfg: dict[str, Any] = {
            "models": model_filenames,
            "weights": weights,
            "intercept": intercept,
            "mode": mode,
        }
        if self.calibrator is not None:
            cfg["platt_coef"] = float(self.calibrator.coef_[0, 0])
            cfg["platt_intercept"] = float(self.calibrator.intercept_[0])

        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        return cfg
