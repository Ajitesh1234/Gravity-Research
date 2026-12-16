"""TabNet model wrapper (pytorch_tabnet) — stub for Colab GPU training."""

from __future__ import annotations

from typing import Any

import numpy as np

from .base import BaseModel


class TabNetModel(BaseModel):
    """TabNet classifier via pytorch_tabnet. Requires GPU for practical use."""

    def __init__(self, params: dict[str, Any]) -> None:
        super().__init__(params)

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        eval_set: list[tuple[np.ndarray, np.ndarray]] | None = None,
    ) -> TabNetModel:
        from pytorch_tabnet.tab_model import TabNetClassifier

        self.model = TabNetClassifier(
            n_d=self.params.get("n_d", 64),
            n_a=self.params.get("n_a", 64),
            n_steps=self.params.get("n_steps", 5),
            gamma=self.params.get("gamma", 1.5),
            optimizer_params={"lr": self.params.get("lr", 0.02)},
            verbose=1,
        )

        fit_kwargs: dict[str, Any] = {
            "max_epochs": self.params.get("max_epochs", 200),
            "patience": self.params.get("patience", 20),
            "batch_size": self.params.get("batch_size", 1024),
        }
        if eval_set:
            fit_kwargs["eval_set"] = eval_set
            fit_kwargs["eval_metric"] = ["auc"]

        self.model.fit(X, y, **fit_kwargs)
        self.fitted = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.fitted, "Model must be fitted first"
        return self.model.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        assert self.fitted, "Model must be fitted first"
        return self.model.predict_proba(X)

    def feature_importance(self) -> np.ndarray:
        assert self.fitted, "Model must be fitted first"
        return self.model.feature_importances_

    def to_onnx(self, path: str, input_dim: int) -> None:
        """Export TabNet to ONNX via torch.onnx."""
        assert self.fitted, "Model must be fitted first"
        import inspect

        import torch

        self.model.network.eval()
        dummy_input = torch.zeros(1, input_dim, dtype=torch.float32)
        if "dynamo" in inspect.signature(torch.onnx.export).parameters:
            torch.onnx.export(
                self.model.network,
                (dummy_input,),
                path,
                input_names=["input"],
                output_names=["output"],
                dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
                opset_version=13,
                dynamo=False,
            )
        else:
            torch.onnx.export(
                self.model.network,
                (dummy_input,),
                path,
                input_names=["input"],
                output_names=["output"],
                dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
                opset_version=13,
            )
