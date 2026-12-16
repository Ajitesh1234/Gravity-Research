"""Remote storage connectors (Hugging Face Hub, GitHub Releases) — zero local persistence."""

from .hf_hub_sync import pull_parquet_from_hf, push_model_bundle_to_hf, push_parquet_to_hf

__all__ = ["pull_parquet_from_hf", "push_model_bundle_to_hf", "push_parquet_to_hf"]
