"""Abstract base class for all models in the zoo."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np


class BaseModel(ABC):
    """Sklearn-compatible interface for all models."""

    def __init__(self, params: dict[str, Any]) -> None:
        self.params = params.copy()
        self.model: Any = None
        self.fitted: bool = False

    @abstractmethod
    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        eval_set: list[tuple[np.ndarray, np.ndarray]] | None = None,
    ) -> "BaseModel":
        """Train the model."""
        ...

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return class predictions."""
        ...

    @abstractmethod
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return probability predictions (n_samples, n_classes)."""
        ...

    @abstractmethod
    def feature_importance(self) -> np.ndarray:
        """Return feature importances."""
        ...

    @abstractmethod
    def to_onnx(self, path: str, input_dim: int) -> None:
        """Export model to ONNX format."""
        ...

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(fitted={self.fitted})"
