"""PyTorch residual MLP classifier with LayerNorm, SiLU, sample weights, and ONNX export."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from .base import BaseModel

logger = logging.getLogger(__name__)


class TorchMLPModel(BaseModel):
    """Lightweight residual tabular MLP trained on GPU/CPU and exported to ONNX."""

    def __init__(self, params: dict[str, Any] | None = None) -> None:
        super().__init__(params or {})
        self.input_dim: int = 0

    def _build_network(self, input_dim: int) -> Any:
        import torch
        import torch.nn as nn

        hidden = int(self.params.get("hidden_dim", 128))
        dropout = float(self.params.get("dropout", 0.25))

        class _ResidualBlock(nn.Module):
            def __init__(self, dim: int, drop: float) -> None:
                super().__init__()
                self.block = nn.Sequential(
                    nn.LayerNorm(dim),
                    nn.Linear(dim, dim),
                    nn.SiLU(),
                    nn.Dropout(drop),
                    nn.Linear(dim, dim),
                    nn.Dropout(drop),
                )

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x + self.block(x)

        class _TabularResNet(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.in_proj = nn.Sequential(
                    nn.Linear(input_dim, hidden),
                    nn.LayerNorm(hidden),
                    nn.SiLU(),
                )
                self.res1 = _ResidualBlock(hidden, dropout)
                self.res2 = _ResidualBlock(hidden, dropout)
                self.head = nn.Sequential(
                    nn.LayerNorm(hidden),
                    nn.Linear(hidden, 2),
                )

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                h = self.in_proj(x)
                h = self.res1(h)
                h = self.res2(h)
                logits = self.head(h)
                return torch.softmax(logits, dim=-1)

        return _TabularResNet()

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        eval_set: list[tuple[np.ndarray, np.ndarray]] | None = None,
        sample_weight: np.ndarray | None = None,
    ) -> TorchMLPModel:
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, TensorDataset

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.input_dim = X.shape[1]
        torch.manual_seed(int(self.params.get("seed", 42)))

        self.model = self._build_network(self.input_dim).to(device)
        epochs = int(self.params.get("epochs", 25))
        batch_size = int(self.params.get("batch_size", 1024))
        lr = float(self.params.get("lr", 1e-3))
        weight_decay = float(self.params.get("weight_decay", 1e-3))
        patience = int(self.params.get("patience", 5))

        X_t = torch.tensor(np.nan_to_num(X, nan=0.0), dtype=torch.float32)
        y_t = torch.tensor(y.astype(np.int64), dtype=torch.long)
        w_t = (
            torch.tensor(sample_weight.astype(np.float32), dtype=torch.float32)
            if sample_weight is not None
            else torch.ones(len(y), dtype=torch.float32)
        )

        loader = DataLoader(TensorDataset(X_t, y_t, w_t), batch_size=batch_size, shuffle=True)
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
        criterion = nn.NLLLoss(reduction="none")

        best_val_loss = float("inf")
        best_state: dict[str, Any] | None = None
        no_improve = 0

        X_val_t = None
        y_val_t = None
        if eval_set:
            X_val, y_val = eval_set[0]
            X_val_t = torch.tensor(np.nan_to_num(X_val, nan=0.0), dtype=torch.float32, device=device)
            y_val_t = torch.tensor(y_val.astype(np.int64), dtype=torch.long, device=device)

        for _ in range(epochs):
            self.model.train()
            for xb, yb, wb in loader:
                xb, yb, wb = xb.to(device), yb.to(device), wb.to(device)
                optimizer.zero_grad()
                probs = self.model(xb).clamp(1e-6, 1.0 - 1e-6)
                loss = (criterion(torch.log(probs), yb) * wb).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
            scheduler.step()

            if X_val_t is not None and y_val_t is not None:
                self.model.eval()
                with torch.no_grad():
                    vprobs = self.model(X_val_t).clamp(1e-6, 1.0 - 1e-6)
                    vloss = float(criterion(torch.log(vprobs), y_val_t).mean().item())
                if vloss < best_val_loss:
                    best_val_loss = vloss
                    best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
                    no_improve = 0
                else:
                    no_improve += 1
                    if no_improve >= patience:
                        break

        if best_state is not None:
            self.model.load_state_dict(best_state)
        self.model.cpu().eval()
        self.fitted = True
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        assert self.fitted, "Model must be fitted first"
        import torch

        self.model.eval()
        with torch.no_grad():
            X_t = torch.tensor(np.nan_to_num(X, nan=0.0), dtype=torch.float32)
            probs = self.model(X_t).numpy()
        return probs

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

    def feature_importance(self) -> np.ndarray:
        """Input-layer weight L2 norm proxy for feature importance."""
        assert self.fitted, "Model must be fitted first"
        first_linear = self.model.in_proj[0].weight.detach().cpu().numpy()
        return np.linalg.norm(first_linear, axis=0)

    def to_onnx(self, path: str, input_dim: int) -> None:
        assert self.fitted, "Model must be fitted first"
        import inspect

        import torch

        self.model.cpu().eval()
        dummy = torch.zeros(1, input_dim, dtype=torch.float32)
        if "dynamo" in inspect.signature(torch.onnx.export).parameters:
            torch.onnx.export(
                self.model,
                (dummy,),
                path,
                input_names=["X"],
                output_names=["probabilities"],
                dynamic_axes={"X": {0: "batch_size"}, "probabilities": {0: "batch_size"}},
                opset_version=13,
                dynamo=False,
            )
        else:
            torch.onnx.export(
                self.model,
                (dummy,),
                path,
                input_names=["X"],
                output_names=["probabilities"],
                dynamic_axes={"X": {0: "batch_size"}, "probabilities": {0: "batch_size"}},
                opset_version=13,
            )
