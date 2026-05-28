#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BaseRAG - 基于 LangChain 和 ChromaDB 的混合检索 RAG 系统

主要功能：
1. 文本索引：将文档按类型分类存储到向量库
2. 混合检索：结合向量检索和 BM25 检索
3. 句子级向量化，段落级召回
"""

from .vector_store import VectorStore
from .text_indexer import TextIndexer
from .retriever import HybridRetriever
from .config import RAGConfig

__all__ = [
    'VectorStore',
    'TextIndexer', 
    'HybridRetriever',
    'RAGConfig'
]

__version__ = '1.0.0'

