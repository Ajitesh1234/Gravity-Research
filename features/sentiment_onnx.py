"""FinBERT sentiment inference via INT8 ONNX Runtime (zero PyTorch at inference time).

Includes a Colab helper ``export_finbert_int8_onnx`` to export and dynamically
quantize ``ProsusAI/finbert``, plus ``FinBERTOnnxScorer`` for fast CPU scoring
with a deterministic financial-lexicon fallback when no ONNX model is staged.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

_POS_LEXICON = {
    "beat", "beats", "surge", "surges", "rally", "rallies", "upgrade", "upgraded",
    "growth", "profit", "record", "bullish", "outperform", "strong", "gain", "gains",
    "raise", "raised", "buyback", "dividend", "expansion", "breakthrough",
}
_NEG_LEXICON = {
    "miss", "misses", "plunge", "plunges", "drop", "drops", "downgrade", "downgraded",
    "loss", "losses", "bearish", "underperform", "weak", "cut", "cuts", "layoff",
    "lawsuit", "investigation", "default", "bankruptcy", "warning", "slump",
}


def export_finbert_int8_onnx(
    output_dir: str | Path,
    model_id: str = "ProsusAI/finbert",
) -> Path:
    """Export and INT8-quantize FinBERT in Colab for lightweight CPU inference."""
    import inspect

    import torch
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    fp32_path = out / "finbert_fp32.onnx"
    int8_path = out / "finbert_int8.onnx"

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSequenceClassification.from_pretrained(model_id)
    model.eval()

    tokenizer.save_pretrained(str(out))
    dummy = tokenizer("Markets rallied after strong earnings.", return_tensors="pt", padding="max_length", max_length=64)

    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        torch.onnx.export(
            model,
            (dummy["input_ids"], dummy["attention_mask"]),
            str(fp32_path),
            input_names=["input_ids", "attention_mask"],
            output_names=["logits"],
            dynamic_axes={
                "input_ids": {0: "batch_size", 1: "seq_len"},
                "attention_mask": {0: "batch_size", 1: "seq_len"},
                "logits": {0: "batch_size"},
            },
            opset_version=14,
            dynamo=False,
        )
    else:
        torch.onnx.export(
            model,
            (dummy["input_ids"], dummy["attention_mask"]),
            str(fp32_path),
            input_names=["input_ids", "attention_mask"],
            output_names=["logits"],
            dynamic_axes={
                "input_ids": {0: "batch_size", 1: "seq_len"},
                "attention_mask": {0: "batch_size", 1: "seq_len"},
                "logits": {0: "batch_size"},
            },
            opset_version=14,
        )
    quantize_dynamic(str(fp32_path), str(int8_path), weight_type=QuantType.QInt8)
    fp32_path.unlink(missing_ok=True)
    logger.info("Exported INT8 FinBERT ONNX to %s", int8_path)
    return int8_path


class FinBERTOnnxScorer:
    """CPU sentiment scorer returning scores in [-1.0, +1.0]."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        tokenizer_json_path: str | Path | None = None,
        max_length: int = 64,
    ) -> None:
        self.max_length = max_length
        self.session = None
        self.tokenizer = None

        if model_path and Path(model_path).exists():
            try:
                import onnxruntime as ort
                from tokenizers import Tokenizer

                tok_file = (
                    Path(tokenizer_json_path)
                    if tokenizer_json_path
                    else Path(model_path).parent / "tokenizer.json"
                )
                if tok_file.exists():
                    self.session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
                    self.tokenizer = Tokenizer.from_file(str(tok_file))
                    self.tokenizer.enable_truncation(max_length=max_length)
                    self.tokenizer.enable_padding(length=max_length)
                    logger.info("Loaded FinBERT INT8 ONNX scorer from %s", model_path)
            except Exception as exc:
                logger.warning("Falling back to lexicon sentiment scorer: %s", exc)
                self.session = None
                self.tokenizer = None

    @staticmethod
    def _lexicon_score(text: str) -> float:
        tokens = {w.strip(".,!?:;\"'()[]{}").lower() for w in text.split()}
        pos = len(tokens & _POS_LEXICON)
        neg = len(tokens & _NEG_LEXICON)
        total = pos + neg
        return float((pos - neg) / total) if total > 0 else 0.0

    def score(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        """Score a list of headlines into continuous sentiment in [-1, +1]."""
        if not texts:
            return np.array([], dtype=np.float32)

        if self.session is None or self.tokenizer is None:
            return np.array([self._lexicon_score(t) for t in texts], dtype=np.float32)

        scores: list[np.ndarray] = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            encs = self.tokenizer.encode_batch(batch)
            input_ids = np.array([e.ids for e in encs], dtype=np.int64)
            attention_mask = np.array([e.attention_mask for e in encs], dtype=np.int64)

            logits = self.session.run(
                None,
                {"input_ids": input_ids, "attention_mask": attention_mask},
            )[0]
            # ProsusAI/finbert label order: [0=positive, 1=negative, 2=neutral]
            exp = np.exp(logits - np.max(logits, axis=1, keepdims=True))
            probs = exp / np.sum(exp, axis=1, keepdims=True)
            scores.append((probs[:, 0] - probs[:, 1]).astype(np.float32))

        return np.concatenate(scores)
