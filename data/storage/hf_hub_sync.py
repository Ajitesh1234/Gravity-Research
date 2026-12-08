"""Hugging Face Hub sync bridge for scaling Parquet datasets & model artifacts.

Allows storing full S&P 500 / Nifty 500 feature stores, EDGAR caches, and
quantized FinBERT ONNX weights in a private Hugging Face Dataset/Model repo
without using local disk or Google Drive quota.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Optional

import polars as pl

logger = logging.getLogger(__name__)


def _resolve_token(token: Optional[str]) -> Optional[str]:
    return token or os.environ.get("HF_TOKEN")


def push_parquet_to_hf(
    df: pl.DataFrame,
    repo_id: str,
    path_in_repo: str,
    repo_type: str = "dataset",
    token: Optional[str] = None,
    tmp_dir: str | Path = "/tmp",
) -> str:
    """Serialize a Polars DataFrame to temporary Parquet and upload to HF Hub."""
    from huggingface_hub import HfApi

    tok = _resolve_token(token)
    api = HfApi(token=tok)
    api.create_repo(repo_id=repo_id, repo_type=repo_type, private=True, exist_ok=True)

    tmp_path = Path(tmp_dir) / Path(path_in_repo).name
    tmp_path.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(tmp_path)

    try:
        url = api.upload_file(
            path_or_fileobj=str(tmp_path),
            path_in_repo=path_in_repo,
            repo_id=repo_id,
            repo_type=repo_type,
        )
        logger.info("Uploaded %s (%s rows) to HF %s:%s", path_in_repo, df.height, repo_id, path_in_repo)
        return str(url)
    finally:
        tmp_path.unlink(missing_ok=True)


def pull_parquet_from_hf(
    repo_id: str,
    path_in_repo: str,
    repo_type: str = "dataset",
    token: Optional[str] = None,
    cache_dir: str | Path = "/tmp/hf_cache",
) -> pl.DataFrame:
    """Download a Parquet file from HF Hub into ephemeral storage and load as Polars."""
    from huggingface_hub import hf_hub_download

    local_file = hf_hub_download(
        repo_id=repo_id,
        filename=path_in_repo,
        repo_type=repo_type,
        token=_resolve_token(token),
        cache_dir=str(cache_dir),
    )
    return pl.read_parquet(local_file)


def push_model_bundle_to_hf(
    model_dir: str | Path,
    repo_id: str,
    token: Optional[str] = None,
) -> str:
    """Upload ONNX models, scalers, and ensemble metadata folder to an HF Model repo."""
    from huggingface_hub import HfApi

    api = HfApi(token=_resolve_token(token))
    api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)
    url = api.upload_folder(
        folder_path=str(model_dir),
        repo_id=repo_id,
        repo_type="model",
    )
    logger.info("Uploaded model bundle %s to HF model repo %s", model_dir, repo_id)
    return str(url)
