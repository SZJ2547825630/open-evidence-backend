"""
指南处理模块

包含：
- MDNormalizer: MD文件标准化处理器
- RecommendationExtractor: Recommendation抽取器（优化版，支持动态批处理和JSON修复）
- GuidelineIndexer: 指南索引构建器（优化版，增强向量化文本）
"""

from .md_normalizer import MDNormalizer, NormalizedDocument, ContentBlock
from .recommendation_extractor import (
    RecommendationExtractor, 
    ExtractedRecommendation,
    Applicability,
    CandidateBlock
)
from .guideline_indexer import GuidelineIndexer, IndexResult

__all__ = [
    # MD标准化
    'MDNormalizer',
    'NormalizedDocument', 
    'ContentBlock',
    # Recommendation抽取
    'RecommendationExtractor',
    'ExtractedRecommendation',
    'Applicability',
    'CandidateBlock',
    # 索引构建
    'GuidelineIndexer',
    'IndexResult'
]
