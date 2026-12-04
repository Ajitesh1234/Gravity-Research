"""ONNX export utilities for sklearn, torch, and GBDT models."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


def export_sklearn_to_onnx(
    model: Any,
    path: str | Path,
    input_dim: int,
    model_name: str = "model",
) -> None:
    """Export an sklearn-compatible model to ONNX.

    Parameters
    ----------
    model : sklearn estimator
        Fitted sklearn model (or LightGBM/XGBoost sklearn wrapper).
    path : str | Path
        Output .onnx file path.
    input_dim : int
        Number of input features.
    model_name : str
        Name for the ONNX graph.
    """
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType

    initial_type = [("X", FloatTensorType([None, input_dim]))]
    onnx_model = convert_sklearn(model, initial_types=initial_type, target_opset=13)
    onnx_model.graph.name = model_name

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(onnx_model.SerializeToString())

    logger.info("Exported sklearn model to %s", path)


def export_torch_to_onnx(
    model: Any,
    path: str | Path,
    input_shape: tuple[int, ...],
    model_name: str = "model",
) -> None:
    """Export a PyTorch model to ONNX.

    Parameters
    ----------
    model : torch.nn.Module
        Fitted PyTorch model.
    path : str | Path
        Output .onnx file path.
    input_shape : tuple
        Shape of a single input sample (e.g. (n_features,)).
    model_name : str
        Name for the ONNX graph.
    """
    import torch

    model.eval()
    dummy = torch.zeros(1, *input_shape, dtype=torch.float32)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    torch.onnx.export(
        model,
        dummy,
        str(path),
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
        opset_version=13,
    )

    logger.info("Exported torch model to %s", path)


def validate_onnx_model(path: str | Path) -> bool:
    """Validate that an ONNX model is well-formed.

    Parameters
    ----------
    path : str | Path
        Path to the .onnx file.

    Returns
    -------
    bool
        True if the model is valid.
    """
    import onnx

    try:
        model = onnx.load(str(path))
        onnx.checker.check_model(model)
        logger.info("ONNX model at %s is valid", path)
        return True
    except Exception as exc:
        logger.error("ONNX validation failed for %s: %s", path, exc)
        return False


def run_onnx_inference(
    model_path: str | Path,
    input_data: np.ndarray,
) -> np.ndarray:
    """Run inference with an ONNX model via onnxruntime.

    Parameters
    ----------
    model_path : str | Path
        Path to the .onnx file.
    input_data : np.ndarray
        Input array, shape (n_samples, n_features), dtype float32.

    Returns
    -------
    np.ndarray
        Model output.
    """
    import onnxruntime as ort

    session = ort.InferenceSession(str(model_path))
    input_name = session.get_inputs()[0].name

    if input_data.dtype != np.float32:
        input_data = input_data.astype(np.float32)

    outputs = session.run(None, {input_name: input_data})
    if len(outputs) > 1:
        probs_out = outputs[1]
        if isinstance(probs_out, list) and probs_out and isinstance(probs_out[0], dict):
            return np.array([[d.get(0, 0.0), d.get(1, 0.0)] for d in probs_out], dtype=np.float32)
        if isinstance(probs_out, np.ndarray) and probs_out.ndim == 2:
            return probs_out.astype(np.float32)
    return np.asarray(outputs[0])
