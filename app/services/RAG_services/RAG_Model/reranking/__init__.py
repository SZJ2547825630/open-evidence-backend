"""
Reranking module.

提供统一的重排序接口（rerank service），用于在初检（dense/sparse/hybrid）之后对候选文档/段落重新排序，
改善“泛化但间接的证据”被排在“医学上更直接的证据”之前的问题。
"""

from .base import BaseReranker
from .bge_reranker_m3 import BGERerankerM3
from .api_reranker_router import ApiRerankerRouter
from .http_reranker_m3 import BGERerankerM3Http
from .bge_reranker_layerwise import BGERerankerLayerWise
from .prompt_config import RerankerPromptProfile, load_reranker_prompt_profile
from .factory import build_reranker

__all__ = [
    "BaseReranker",
    "BGERerankerM3",
    "ApiRerankerRouter",
    "BGERerankerM3Http",
    "BGERerankerLayerWise",
    "RerankerPromptProfile",
    "load_reranker_prompt_profile",
    "build_reranker",
]


