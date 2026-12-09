"""CatBoost model wrapper with ONNX export."""

from __future__ import annotations

from typing import Any

import numpy as np

from .base import BaseModel


class CatBoostModel(BaseModel):
    """CatBoost classifier/regressor with ONNX export."""

    def __init__(self, params: dict[str, Any]) -> None:
        super().__init__(params)
        self._early_stopping_rounds: int = self.params.pop("early_stopping_rounds", 100)

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        eval_set: list[tuple[np.ndarray, np.ndarray]] | None = None,
    ) -> "CatBoostModel":
        from catboost import CatBoostClassifier, CatBoostRegressor, Pool

        eval_metric = self.params.get("eval_metric", "AUC")
        is_classifier = eval_metric.upper() in ("AUC", "LOGLOSS", "ACCURACY")

        # Remove non-catboost params
        params = {k: v for k, v in self.params.items() if k not in ("objective",)}

        if is_classifier:
            self.model = CatBoostClassifier(**params, early_stopping_rounds=self._early_stopping_rounds)
        else:
            self.model = CatBoostRegressor(**params, early_stopping_rounds=self._early_stopping_rounds)

        fit_kwargs: dict[str, Any] = {"verbose": 100}
        if eval_set:
            fit_kwargs["eval_set"] = Pool(eval_set[0][0], eval_set[0][1])

        self.model.fit(X, y, **fit_kwargs)
        self.fitted = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.fitted, "Model must be fitted first"
        return self.model.predict(X).flatten()

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        assert self.fitted, "Model must be fitted first"
        if hasattr(self.model, "predict_proba"):
            return self.model.predict_proba(X)
        preds = self.model.predict(X).flatten()
        return np.column_stack([1 - preds, preds])

    def feature_importance(self) -> np.ndarray:
        assert self.fitted, "Model must be fitted first"
        return np.array(self.model.get_feature_importance())

    def to_onnx(self, path: str, input_dim: int) -> None:
        """Export CatBoost to ONNX (native support)."""
        assert self.fitted, "Model must be fitted first"
        self.model.save_model(
            path,
            format="onnx",
            export_parameters={"onnx_domain": "ai.catboost", "onnx_model_version": 1},
        )
