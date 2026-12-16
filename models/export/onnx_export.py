"""ONNX export and calibrated multi-model ensemble inference utilities."""

from __future__ import annotations

import json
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
    """Export an sklearn-compatible model to ONNX."""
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
    """Export a PyTorch model to ONNX."""
    import inspect

    import torch

    model.eval()
    dummy = torch.zeros(1, *input_shape, dtype=torch.float32)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        torch.onnx.export(
            model,
            (dummy,),
            str(path),
            input_names=["input"],
            output_names=["output"],
            dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
            opset_version=13,
            dynamo=False,
        )
    else:
        torch.onnx.export(
            model,
            (dummy,),
            str(path),
            input_names=["input"],
            output_names=["output"],
            dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
            opset_version=13,
        )

    logger.info("Exported torch model to %s", path)


def validate_onnx_model(path: str | Path) -> bool:
    """Validate that an ONNX model is well-formed."""
    import onnx

    try:
        model = onnx.load(str(path))
        onnx.checker.check_model(model)
        logger.info("ONNX model at %s is valid", path)
        return True
    except Exception as exc:
        logger.error("ONNX validation failed for %s: %s", path, exc)
        return False


def _extract_positive_probs(outputs: list[Any]) -> np.ndarray:
    """Extract (N, 2) probabilities cleanly from GBDT zipmap/tensor or PyTorch ONNX outputs."""
    if len(outputs) > 1:
        probs_out = outputs[1]
        if isinstance(probs_out, list) and probs_out and isinstance(probs_out[0], dict):
            return np.array([[float(d.get(0, 0.0)), float(d.get(1, 0.0))] for d in probs_out], dtype=np.float32)
        if isinstance(probs_out, np.ndarray) and probs_out.ndim == 2:
            return probs_out.astype(np.float32)
    arr = np.asarray(outputs[0], dtype=np.float32)
    if arr.ndim == 2 and arr.shape[1] >= 2:
        return arr
    p1 = arr.ravel()
    return np.column_stack([1.0 - p1, p1]).astype(np.float32)


def run_onnx_inference(
    model_path: str | Path,
    input_data: np.ndarray,
) -> np.ndarray:
    """Run CPU inference with an ONNX model via onnxruntime."""
    import onnxruntime as ort

    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name

    if input_data.dtype != np.float32:
        input_data = input_data.astype(np.float32)

    outputs = session.run(None, {input_name: input_data})
    return _extract_positive_probs(outputs)


def run_onnx_ensemble_inference(
    models_dir: str | Path,
    input_data: np.ndarray,
) -> np.ndarray:
    """Score a calibrated multi-model ONNX ensemble if ``ensemble_config.json`` exists.

    Falls back cleanly to ``model.onnx`` when single-model mode is active.
    """
    mdir = Path(models_dir)
    cfg_path = mdir / "ensemble_config.json"

    if not cfg_path.exists():
        return run_onnx_inference(mdir / "model.onnx", input_data)[:, 1]

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    model_files: list[str] = cfg.get("models", [])
    weights: list[float] = cfg.get("weights", [])

    preds: list[np.ndarray] = []
    valid_weights: list[float] = []
    for fname, w in zip(model_files, weights, strict=False):
        fpath = mdir / fname
        if fpath.exists():
            p1 = run_onnx_inference(fpath, input_data)[:, 1].astype(np.float64)
            preds.append(p1)
            valid_weights.append(float(w))

    if not preds:
        return run_onnx_inference(mdir / "model.onnx", input_data)[:, 1]

    mat = np.column_stack(preds)
    w_arr = np.asarray(valid_weights, dtype=np.float64)
    mode = cfg.get("mode", "equal_average")

    if mode == "logistic_logits":
        logits = mat @ w_arr + float(cfg.get("intercept", 0.0))
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
    else:
        w_sum = max(float(np.sum(np.abs(w_arr))), 1e-10)
        probs = (mat @ w_arr) / w_sum

    if "platt_coef" in cfg and "platt_intercept" in cfg:
        platt_logits = probs * float(cfg["platt_coef"]) + float(cfg["platt_intercept"])
        probs = 1.0 / (1.0 + np.exp(-np.clip(platt_logits, -30.0, 30.0)))

    return probs.astype(np.float32)
