"""LightGBM model wrapper with ONNX export."""

from __future__ import annotations

from typing import Any

import numpy as np

from .base import BaseModel


class LGBMModel(BaseModel):
    """LightGBM classifier/regressor with early stopping and ONNX export."""

    def __init__(self, params: dict[str, Any]) -> None:
        super().__init__(params)
        self._early_stopping_rounds: int = self.params.pop("early_stopping_rounds", 100)

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        eval_set: list[tuple[np.ndarray, np.ndarray]] | None = None,
    ) -> "LGBMModel":
        import lightgbm as lgb

        callbacks = [
            lgb.early_stopping(stopping_rounds=self._early_stopping_rounds, verbose=False),
            lgb.log_evaluation(period=100),
        ]

        objective = self.params.get("objective", "binary")

        if objective in ("binary", "multiclass"):
            self.model = lgb.LGBMClassifier(**self.params)
        else:
            self.model = lgb.LGBMRegressor(**self.params)

        fit_params: dict[str, Any] = {"callbacks": callbacks}
        if eval_set:
            fit_params["eval_set"] = eval_set

        self.model.fit(X, y, **fit_params)
        self.fitted = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.fitted, "Model must be fitted first"
        return self.model.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        assert self.fitted, "Model must be fitted first"
        if hasattr(self.model, "predict_proba"):
            return self.model.predict_proba(X)
        # Regressor fallback
        preds = self.model.predict(X)
        return np.column_stack([1 - preds, preds])

    def feature_importance(self) -> np.ndarray:
        assert self.fitted, "Model must be fitted first"
        return self.model.feature_importances_

    def to_onnx(self, path: str, input_dim: int) -> None:
        """Export to ONNX via onnxmltools (primary) or skl2onnx."""
        assert self.fitted, "Model must be fitted first"
        try:
            import onnxmltools
            from onnxmltools.convert.common.data_types import FloatTensorType as OnnxFloatTensorType

            initial_type = [("X", OnnxFloatTensorType([None, input_dim]))]
            onnx_model = onnxmltools.convert_lightgbm(
                self.model,
                initial_types=initial_type,
                target_opset=13,
            )
        except Exception:
            from skl2onnx import convert_sklearn
            from skl2onnx.common.data_types import FloatTensorType as SklFloatTensorType

            initial_type = [("X", SklFloatTensorType([None, input_dim]))]
            onnx_model = convert_sklearn(self.model, initial_types=initial_type, target_opset=13)

        with open(path, "wb") as f:
            f.write(onnx_model.SerializeToString())
