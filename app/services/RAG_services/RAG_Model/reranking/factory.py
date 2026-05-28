from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from .base import BaseReranker
from .bge_reranker_layerwise import BGERerankerLayerWise
from .bge_reranker_m3 import BGERerankerM3
from .prompt_config import RerankerPromptProfile


def build_reranker(
    reranker_type: str,
    *,
    prompt_profile: Optional[RerankerPromptProfile] = None,
    cutoff_layers: Optional[list[int]] = None,
    use_fp16: bool = True,
    use_bf16: bool = False,
    rerank_top_k: Optional[int] = None,
    model_name_or_path: Optional[str] = None,
    use_device: str = "cpu",
) -> BaseReranker:
    """
    Factory to build a reranker implementation.

    Args:
        reranker_type:
            - "bge-reranker-v2-m3"
            - "bge-reranker-v2-minicpm-layerwise"
    """
    key = (reranker_type or "").strip().lower()
    if key in {"bge-reranker-v2-m3", "baai/bge-reranker-v2-m3", "m3"}:
        return BGERerankerM3(
            model_name_or_path=model_name_or_path or "BAAI/bge-reranker-v2-m3",
            use_fp16=use_fp16,
            prompt_profile=prompt_profile,
            rerank_top_k=rerank_top_k,
            use_device=use_device,
        )
    if key in {
        "bge-reranker-v2-minicpm-layerwise",
        "baai/bge-reranker-v2-minicpm-layerwise",
        "layerwise",
    }:
        return BGERerankerLayerWise(
            model_name_or_path=model_name_or_path or "BAAI/bge-reranker-v2-minicpm-layerwise",
            use_fp16=use_fp16,
            use_bf16=use_bf16,
            cutoff_layers=cutoff_layers,
            prompt_profile=prompt_profile,
            rerank_top_k=rerank_top_k,
        )
    raise ValueError(f"Unknown reranker_type: {reranker_type!r}")


