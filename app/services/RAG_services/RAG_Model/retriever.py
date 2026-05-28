#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
混合检索器
结合向量检索和 BM25 检索，实现句子级检索、段落级召回
"""

from typing import List, Dict, Any, Optional, Tuple
from collections import defaultdict
from rank_bm25 import BM25Okapi
import numpy as np
import json
import os
import time
import threading
import pickle
import hashlib
from functools import lru_cache
import base64
from .vector_store import VectorStore
from .config import RAGConfig
from .encoders import SparseEncoder
import logging

# 导入msgpack（用于解析SPLADE向量）
try:
    import msgpack
    MSGPACK_AVAILABLE = True
except ImportError:
    MSGPACK_AVAILABLE = False

logger = logging.getLogger(__name__)

@lru_cache(maxsize=20000)
def _decode_splade_vec_item_cached(vec_item: str) -> Optional[Dict[int, float]]:
    """
    解码单个 splade 向量项（字符串），支持：
    - msgpack:...（base64 + msgpack）
    - JSON 字符串（向后兼容）

    注意：不修改存储格式，仅做“解码 + 规范化”的缓存。
    该缓存能显著减少 P/I/C/Co 多路召回中对同一候选区块重复解码的开销。
    """
    if not vec_item:
        return None

    # msgpack 格式（推荐）
    if vec_item.startswith("msgpack:"):
        if not MSGPACK_AVAILABLE:
            return None
        encoded = vec_item[8:]
        try:
            packed = base64.b64decode(encoded)
            vec = msgpack.unpackb(packed, raw=False, strict_map_key=False)
        except Exception:
            return None

        if not isinstance(vec, dict) or not vec:
            return None

        # fast-path：msgpack 解出来的 key 通常已经是 int
        any_key = next(iter(vec.keys()))
        if isinstance(any_key, int):
            try:
                return {k: float(v) for k, v in vec.items()}
            except Exception:
                return None

        # fallback：key 是 str/bytes 等，做 int(k)
        try:
            return {int(k): float(v) for k, v in vec.items()}
        except Exception:
            return None

    # JSON 字符串（向后兼容）
    try:
        vec = json.loads(vec_item)
    except Exception:
        return None

    if not isinstance(vec, dict) or not vec:
        return None

    any_key = next(iter(vec.keys()))
    if isinstance(any_key, int):
        try:
            return {k: float(v) for k, v in vec.items()}
        except Exception:
            return None

    try:
        return {int(k): float(v) for k, v in vec.items()}
    except Exception:
        return None


def _normalize_splade_vec_dict(vec: Dict[Any, Any]) -> Optional[Dict[int, float]]:
    """规范化已经是 dict 的 SPLADE 向量（ChromaDB 可能已经解析 JSON）。"""
    if not isinstance(vec, dict) or not vec:
        return None
    any_key = next(iter(vec.keys()))
    if isinstance(any_key, int):
        try:
            return {k: float(v) for k, v in vec.items()}
        except Exception:
            return None
    try:
        return {int(k): float(v) for k, v in vec.items()}
    except Exception:
        return None


class HybridRetriever:
    """混合检索器：向量检索 + BM25 检索"""
    
    def __init__(
        self,
        vector_store: VectorStore,
        config: Optional[RAGConfig] = None
    ):
        """
        初始化混合检索器
        
        Args:
            vector_store: 向量库管理器
            config: RAG 配置
        """
        self.vector_store = vector_store
        self.config = config or RAGConfig()

        # SPLADE 阶段独立限流：并发时避免 JSON/msgpack 解码、tokenizer/encode 等步骤互相争用锁/GIL，
        # 出现“HTTP 已 200，但 SPLADE 150/150 完成被拖到 40-60s”的现象。
        _splade_workers = int(getattr(self.config, "max_splade_workers", 1) or 1)
        if _splade_workers < 1:
            _splade_workers = 1
        self._splade_semaphore = threading.BoundedSemaphore(value=_splade_workers)
        
        # BM25 索引（按 doc_type 存储，已废弃但保留用于兼容）
        self.bm25_indices: Dict[str, BM25Okapi] = {}
        self.bm25_texts: Dict[str, List[str]] = {}  # 存储原始文本用于 BM25
        self.bm25_metadatas: Dict[str, List[Dict]] = {}  # 存储元数据
        
        # BM25索引缓存（优化：按collection_type缓存，避免每次重建）
        self.bm25_cache_dir = os.path.join(self.config.chroma_db_path, "bm25_cache")
        os.makedirs(self.bm25_cache_dir, exist_ok=True)
        self.bm25_cache: Dict[str, Tuple[BM25Okapi, List[str], int]] = {}  # {collection_name: (index, texts, hash)}
        
        # 结果缓存（LRU缓存，缓存常见查询结果）
        self.result_cache_size = getattr(config, 'result_cache_size', 100) if config else 100
        self._result_cache: Dict[str, List[Dict[str, Any]]] = {}
        
        # 初始化稀疏编码器（同时初始化 BM25 和 SPLADE，根据 method 选择使用）
        self.bm25_encoder = None
        self.splade_encoder = None
        self.sparse_encoder = None  # 默认使用配置中的方法对应的编码器
        
        if self.config.use_hybrid_search:
            # 初始化 BM25 编码器
            try:
                self.bm25_encoder = SparseEncoder(
                    method="bm25",
                    splade_model_path=None,
                    device=self.config.use_device
                )
                logger.info("BM25 编码器初始化成功")
            except Exception as e:
                logger.warning(f"BM25 编码器初始化失败: {e}")
            
            # 初始化 SPLADE 编码器（如果 enable_sparse_encoding=True 或 sparse_retrieval_method=splade）
            if self.config.enable_sparse_encoding or self.config.sparse_retrieval_method == "splade":
                try:
                    self.splade_encoder = SparseEncoder(
                        method="splade",
                        splade_model_path=self.config.splade_model_path,
                        device=self.config.use_device
                    )
                    logger.info("SPLADE 编码器初始化成功")
                except Exception as e:
                    logger.warning(f"SPLADE 编码器初始化失败: {e}")
            
            # 根据配置的默认方法设置当前使用的编码器
            if self.config.sparse_retrieval_method == "bm25" and self.bm25_encoder:
                self.sparse_encoder = self.bm25_encoder
            elif self.config.sparse_retrieval_method == "splade" and self.splade_encoder:
                self.sparse_encoder = self.splade_encoder
            else:
                # 如果默认方法的编码器初始化失败，尝试使用另一个
                if self.bm25_encoder:
                    self.sparse_encoder = self.bm25_encoder
                    logger.warning(f"默认方法 {self.config.sparse_retrieval_method} 的编码器初始化失败，使用 BM25 编码器")
                elif self.splade_encoder:
                    self.sparse_encoder = self.splade_encoder
                    logger.warning(f"默认方法 {self.config.sparse_retrieval_method} 的编码器初始化失败，使用 SPLADE 编码器")
                else:
                    logger.warning("所有稀疏编码器初始化失败，将回退到仅使用向量检索")
    
    def _build_bm25_index(self, doc_type: str):
        """
        构建指定类型的 BM25 索引（已废弃）
        
        注意：此方法已废弃。现在 BM25 检索基于向量检索的候选区块动态计算，
        不再需要预先构建全量索引。保留此方法仅用于向后兼容。
        
        Args:
            doc_type: 文档类型
        """
        logger.warning(
            f"_build_bm25_index 已废弃。现在 BM25 检索基于向量检索的候选区块动态计算，"
            f"不再需要预先构建索引。此调用将被忽略。"
        )
        # 不再构建索引，直接返回
        return
    
    def _tokenize(self, text: str) -> List[str]:
        """简单的文本分词"""
        import re
        # 按空格和标点分割
        tokens = re.findall(r'\b\w+\b', text.lower())
        return tokens
    
    def _retrieve_with_vector(
        self,
        doc_type: str,
        query: str,
        k: int,
        where: Optional[Dict[str, Any]] = None,
        vector_search_threshold: Optional[float] = None
    ) -> List[Tuple[Dict, float]]:
        """
        使用向量检索
        
        Args:
            doc_type: 文档类型
            query: 查询文本
            k: 返回数量
            where: 元数据过滤条件（可选），例如 {"doi": "10.1001/jama.2010.884"}
            vector_search_threshold: 向量库检索时的基本过滤阈值（可选），如果为 None 则使用 config.score_threshold
                                    用于过滤明显无关的候选区块
            
        Returns:
            [(元数据, 分数), ...]
        """
        # 检查向量库是否存在
        if doc_type not in self.vector_store.get_all_collections():
            logger.warning(f"向量库 {doc_type} 不存在，跳过向量检索")
            return []
        
        # 使用传入的阈值或配置中的默认值（向量库检索时的基本过滤）
        threshold = vector_search_threshold if vector_search_threshold is not None else self.config.score_threshold
        
        t0 = time.perf_counter()
        results = self.vector_store.similarity_search_with_score(
            doc_type=doc_type,
            query=query,
            k=k,
            score_threshold=threshold,  # 向量库检索时的基本过滤
            where=where
        )
        t1 = time.perf_counter()
        
        # 转换为元数据格式
        vector_results = []
        parse_t0 = time.perf_counter()
        for doc, score in results:
            metadata = doc.metadata.copy()
            metadata['sentence_text'] = doc.page_content
            # 解析 JSON 字符串格式的元数据（列表和字典）
            metadata = self._parse_metadata_json(metadata)
            vector_results.append((metadata, score))
        parse_t1 = time.perf_counter()

        vec_cost = t1 - t0
        parse_cost = parse_t1 - parse_t0
        total_cost = parse_t1 - t0
        if total_cost >= 1.0:
            logger.info(
                f"向量检索耗时: doc_type={doc_type}, k={k}, where={'Y' if where else 'N'}, "
                f"vector_store={vec_cost:.3f}s, metadata_parse={parse_cost:.3f}s, total={total_cost:.3f}s, "
                f"returned={len(results)}"
            )
        
        return vector_results
    
    def _get_cache_key(self, query: str, doc_type: str, top_k: int) -> str:
        """生成缓存键"""
        cache_str = f"{query}_{doc_type}_{top_k}"
        return hashlib.md5(cache_str.encode('utf-8')).hexdigest()
    
    def _retrieve_with_sparse(
        self,
        candidate_results: List[Tuple[Dict, float]],
        query: str,
        doc_type: Optional[str] = None,
        sparse_retrieval_method: Optional[str] = None
    ) -> List[Tuple[Dict, float]]:
        """
        基于候选区块计算稀疏检索分数（BM25或SPLADE）
        
        根据传入的 sparse_retrieval_method 参数选择使用BM25或SPLADE进行稀疏检索
        如果未指定，则使用配置中的默认值
        优化：对于BM25，使用缓存的索引（如果可用）
        
        Args:
            candidate_results: 向量检索得到的候选区块列表，格式为 [(metadata, score), ...]
            query: 查询文本
            doc_type: 文档类型（可选，用于缓存优化）
            sparse_retrieval_method: 稀疏检索方法（"bm25" 或 "splade"），如果为 None 则使用配置中的默认值
            
        Returns:
            [(元数据, 稀疏分数), ...]
        """
        # 确定使用的稀疏检索方法（严格按照配置和参数，不受 enable_sparse_encoding 影响）
        method = sparse_retrieval_method or self.config.sparse_retrieval_method
        # 确保 method 是有效的值
        if method not in ["bm25", "splade"]:
            logger.warning(f"无效的稀疏检索方法: {method}，回退到配置默认值: {self.config.sparse_retrieval_method}")
            method = self.config.sparse_retrieval_method
        
        logger.info(f"稀疏检索方法确定: method={method}, 参数={sparse_retrieval_method}, 配置={self.config.sparse_retrieval_method}")
        
        if not candidate_results:
            return []
        
        # 如果使用 BM25，需要确保有 BM25 编码器
        if method == "bm25":
            # 优先使用 bm25_encoder，如果没有则尝试从 sparse_encoder 获取
            if self.bm25_encoder:
                self.sparse_encoder = self.bm25_encoder
            elif self.sparse_encoder:
                from .encoders.sparse_encoder import BM25Encoder
                if not isinstance(self.sparse_encoder.encoder, BM25Encoder):
                    # 如果当前编码器不是 BM25，尝试使用 bm25_encoder
                    if self.bm25_encoder:
                        self.sparse_encoder = self.bm25_encoder
                    else:
                        logger.warning("BM25 编码器未初始化，跳过稀疏检索")
                        return []
            else:
                logger.warning("BM25 编码器未初始化，跳过稀疏检索")
                return []
        
        # 如果使用 SPLADE，需要确保有 SPLADE 编码器
        elif method == "splade":
            # 优先使用 splade_encoder，如果没有则尝试从其他来源获取
            if self.splade_encoder:
                self.sparse_encoder = self.splade_encoder
            elif self.sparse_encoder:
                from .encoders.sparse_encoder import SPLADEEncoder
                if not isinstance(self.sparse_encoder.encoder, SPLADEEncoder):
                    # 如果当前编码器不是 SPLADE，尝试使用 splade_encoder
                    if self.splade_encoder:
                        self.sparse_encoder = self.splade_encoder
                    else:
                        # 尝试从 vector_store 获取已初始化的 SPLADE 编码器（系统启动时已加载）
                        if hasattr(self.vector_store, 'splade_encoder_for_indexing') and self.vector_store.splade_encoder_for_indexing:
                            self.sparse_encoder = self.vector_store.splade_encoder_for_indexing
                            logger.info("使用 vector_store 中已初始化的 SPLADE 编码器（系统启动时已加载）")
                        elif hasattr(self.vector_store, 'sparse_encoder') and self.vector_store.sparse_encoder:
                            if isinstance(self.vector_store.sparse_encoder.encoder, SPLADEEncoder):
                                self.sparse_encoder = self.vector_store.sparse_encoder
                                logger.info("使用 vector_store 中的 SPLADE 编码器（sparse_encoder）")
                            else:
                                logger.warning("SPLADE 编码器未初始化，跳过稀疏检索")
                                return []
                        else:
                            logger.warning("SPLADE 编码器未初始化，跳过稀疏检索")
                            return []
            else:
                # 尝试从 vector_store 获取已初始化的 SPLADE 编码器（系统启动时已加载）
                if hasattr(self.vector_store, 'splade_encoder_for_indexing') and self.vector_store.splade_encoder_for_indexing:
                    self.sparse_encoder = self.vector_store.splade_encoder_for_indexing
                    logger.info("使用 vector_store 中已初始化的 SPLADE 编码器（系统启动时已加载）")
                elif hasattr(self.vector_store, 'sparse_encoder') and self.vector_store.sparse_encoder:
                    from .encoders.sparse_encoder import SPLADEEncoder
                    if isinstance(self.vector_store.sparse_encoder.encoder, SPLADEEncoder):
                        self.sparse_encoder = self.vector_store.sparse_encoder
                        logger.info("使用 vector_store 中的 SPLADE 编码器（sparse_encoder）")
                    else:
                        logger.warning("SPLADE 编码器未初始化，跳过稀疏检索")
                        return []
                else:
                    logger.warning("SPLADE 编码器未初始化，跳过稀疏检索")
                    return []
        
        # 提取候选区块的文本和元数据
        candidate_texts = []
        candidate_metadatas = []
        for metadata, _ in candidate_results:
            text = metadata.get('sentence_text', '')
            if text:
                candidate_texts.append(text)
                candidate_metadatas.append(metadata)
        
        if not candidate_texts:
            return []

        # SPLADE 阶段耗时统计（用于定位“HTTP 200 → SPLADE 150/150 完成”时间洞）
        splade_parse_s = 0.0
        splade_encode_s = 0.0
        splade_sim_s = 0.0
        splade_wait_parse_s = 0.0
        splade_wait_compute_s = 0.0
        splade_stage_t0 = time.perf_counter()
        
        # 提取SPLADE向量（如果使用SPLADE且存在）
        # 优化：统一使用splade_vectors（JSON数组字符串），即使只有一个向量也存储为数组格式
        splade_vectors_list = None  # 每个候选区块可能有多个SPLADE向量
        if method == "splade":
            logger.debug(f"开始提取SPLADE向量，候选区块数: {len(candidate_metadatas)}")
            try:
                from .encoders.sparse_encoder import SPLADEEncoder
                if isinstance(self.sparse_encoder.encoder, SPLADEEncoder):
                    splade_vectors_list = []
                    # 统计信息
                    has_field_count = 0
                    parse_success_count = 0
                    parse_empty_count = 0
                    parse_failed_count = 0
                    no_field_count = 0
                    
                    # 优化：直接解析当前批次的区块，减少日志输出
                    logger.debug(f"开始提取SPLADE向量，候选区块数: {len(candidate_metadatas)}")

                    # 并发限流：SPLADE 解析阶段（JSON/msgpack decode）避免多线程互相抢锁/GIL
                    t_wait0 = time.perf_counter()
                    self._splade_semaphore.acquire()
                    splade_wait_parse_s = time.perf_counter() - t_wait0
                    t_parse0 = time.perf_counter()
                    for idx, metadata in enumerate(candidate_metadatas):
                        # 统一使用splade_vectors（JSON数组字符串格式）
                        # 注意：ChromaDB 在检索时可能会自动将 JSON 字符串解析为 Python 对象（列表）
                        # 需要同时支持字符串和列表两种格式
                        splade_vectors_raw = metadata.get('splade_vectors')
                        if splade_vectors_raw:
                            has_field_count += 1
                            
                            try:
                                import json
                                # 处理两种情况：1) 字符串格式（需要 JSON 解析） 2) 列表格式（ChromaDB 已解析）
                                if isinstance(splade_vectors_raw, str):
                                    # 如果是字符串，需要 JSON 解析
                                    splade_vecs = json.loads(splade_vectors_raw)
                                elif isinstance(splade_vectors_raw, list):
                                    # 如果已经是列表，直接使用（ChromaDB 可能已经解析）
                                    splade_vecs = splade_vectors_raw
                                else:
                                    # 其他类型，记录错误并跳过
                                    parse_failed_count += 1
                                    splade_vectors_list.append(None)
                                    continue
                                
                                # 确保是列表格式（统一格式）
                                if isinstance(splade_vecs, list):
                                    # 解析每个向量（支持msgpack和JSON格式）
                                    parsed_vecs = []
                                    
                                    for vec_item in splade_vecs:
                                        if isinstance(vec_item, str):
                                            vec = _decode_splade_vec_item_cached(vec_item)
                                            if vec:
                                                parsed_vecs.append(vec)
                                            continue
                                        if isinstance(vec_item, dict):
                                            vec = _normalize_splade_vec_dict(vec_item)
                                            if vec:
                                                parsed_vecs.append(vec)
                                            continue
                                        # 其他类型直接跳过
                                        continue
                                    
                                    if parsed_vecs:
                                        splade_vectors_list.append(parsed_vecs)
                                        parse_success_count += 1
                                    else:
                                        splade_vectors_list.append(None)
                                        parse_empty_count += 1
                                else:
                                    # 如果不是列表格式，记录警告并跳过（不再支持旧格式）
                                    parse_failed_count += 1
                                    splade_vectors_list.append(None)
                            except (json.JSONDecodeError, ValueError, TypeError):
                                parse_failed_count += 1
                                splade_vectors_list.append(None)
                        else:
                            # 没有splade_vectors字段，跳过
                            no_field_count += 1
                            splade_vectors_list.append(None)
                    
                    splade_parse_s = time.perf_counter() - t_parse0
                    try:
                        self._splade_semaphore.release()
                    except Exception:
                        pass

                    success_count = sum(1 for v in splade_vectors_list if v is not None)
                    logger.info(
                        f"SPLADE向量提取完成统计: "
                        f"成功提取={success_count}/{len(splade_vectors_list)}, "
                        f"有字段={has_field_count}, "
                        f"解析成功={parse_success_count}, "
                        f"解析后为空={parse_empty_count}, "
                        f"解析失败={parse_failed_count}, "
                        f"无字段={no_field_count}"
                    )
                    
                    # 如果所有候选区块都没有有效的SPLADE向量，回退到BM25
                    if success_count == 0:
                        logger.warning(
                            f"所有 {len(splade_vectors_list)} 个候选区块都没有有效的SPLADE向量，"
                            f"回退到BM25检索方法"
                        )
                        # 回退到BM25，重新调用方法
                        return self._retrieve_with_sparse(
                            candidate_results=candidate_results,
                            query=query,
                            doc_type=doc_type,
                            sparse_retrieval_method="bm25"  # 强制使用BM25
                        )
            except Exception as e:
                logger.error(f"提取SPLADE向量失败: {e}，回退到BM25")
                import traceback
                logger.error(traceback.format_exc())
                # 提取失败，回退到BM25，重新调用方法
                return self._retrieve_with_sparse(
                    candidate_results=candidate_results,
                    query=query,
                    doc_type=doc_type,
                    sparse_retrieval_method="bm25"  # 强制使用BM25
                )
        
        # 计算稀疏相似度
        try:
            # 如果 method 在提取 SPLADE 向量时被改为 "bm25"（回退），直接使用 BM25
            if method == "bm25":
                # BM25模式：使用文本计算（优化：尝试使用缓存索引）
                # BM25Encoder.calculate_similarity_from_text 已经使用 sigmoid 归一化，返回 0-1 范围的分数
                # 不需要再次归一化，保持 sigmoid 归一化的分布特性
                sparse_scores = self._calculate_bm25_with_cache(
                    query=query,
                    doc_texts=candidate_texts,
                    doc_type=doc_type
                )
                if sparse_scores:
                    logger.debug(f"BM25分数（sigmoid归一化后）: min={min(sparse_scores):.4f}, max={max(sparse_scores):.4f}, count={len(sparse_scores)}")
                else:
                    logger.warning("BM25分数列表为空")
            elif method == "splade":
                # SPLADE模式：需要处理多个向量的情况
                sparse_scores = []
                
                logger.debug(f"开始SPLADE检索，候选区块数: {len(candidate_texts)}")
                
                # 对查询文本进行SPLADE编码
                logger.debug("正在对查询文本进行SPLADE编码...")
                # 并发限流：SPLADE 计算阶段（encode + similarity）避免线程安全/锁竞争放大耗时
                t_wait0 = time.perf_counter()
                self._splade_semaphore.acquire()
                splade_wait_compute_s = time.perf_counter() - t_wait0

                t_enc0 = time.perf_counter()
                query_vector = self.sparse_encoder.encoder.encode([query])[0]
                splade_encode_s = time.perf_counter() - t_enc0
                logger.debug(f"查询向量编码完成，向量大小: {len(query_vector)}")
                
                # 如果有预编码的SPLADE向量列表，使用它们；否则重新编码
                if splade_vectors_list:
                    logger.debug(f"使用预编码的SPLADE向量，向量列表长度: {len(splade_vectors_list)}")
                    t_sim0 = time.perf_counter()
                    for idx, splade_vecs in enumerate(splade_vectors_list):
                        try:
                            if splade_vecs is None or len(splade_vecs) == 0:
                                # 如果没有SPLADE向量，不应该重新编码（编码应该在索引阶段完成）
                                # 设置稀疏分数为0，并记录警告
                                if idx < 3:  # 只记录前3个的警告，避免日志过多
                                    logger.warning(
                                        f"候选区块 {idx} 没有有效的SPLADE向量（索引时可能未生成），"
                                        f"将设置稀疏分数为0"
                                    )
                                sparse_scores.append(0.0)
                            elif len(splade_vecs) == 1:
                                # 单个SPLADE向量，直接计算（返回原始点积值）
                                sub_scores = self.sparse_encoder.encoder.calculate_similarity(query_vector, splade_vecs)
                                sparse_scores.append(sub_scores[0] if sub_scores else 0.0)
                            else:
                                # 多个SPLADE向量，需要聚合
                                # 对每个子向量计算相似度（返回原始点积值）
                                sub_scores = self.sparse_encoder.encoder.calculate_similarity(query_vector, splade_vecs)
                                
                                # 使用最大值聚合（符合标准做法：取最相关的子向量）
                                # 因为一个文档的多个子向量中，最相关的子向量最能代表文档的相关性
                                aggregated_score = max(sub_scores) if sub_scores else 0.0
                                
                                sparse_scores.append(aggregated_score)
                                if idx < 5:  # 只记录前5个的详细信息，避免日志过多
                                    logger.debug(
                                        f"候选区块 {idx} 有 {len(splade_vecs)} 个SPLADE子向量，"
                                        f"聚合分数（最大值）: {aggregated_score:.4f}"
                                    )
                        except Exception as e:
                            logger.warning(f"计算候选区块 {idx} 的SPLADE相似度失败: {e}，使用0.0")
                            import traceback
                            logger.debug(traceback.format_exc())
                            sparse_scores.append(0.0)
                    splade_sim_s = time.perf_counter() - t_sim0
                    
                    logger.debug(f"SPLADE相似度计算完成，共 {len(sparse_scores)} 个分数")
                else:
                    # 没有预编码向量，不应该重新编码（编码应该在索引阶段完成）
                    if splade_vectors_list is None:
                        logger.warning(
                            f"SPLADE向量列表为None，无法进行SPLADE检索。"
                            f"这可能是因为：1) 索引时未生成SPLADE向量（检查 enable_sparse_encoding 配置）；"
                            f"2) 向量提取过程出错。回退到BM25检索。"
                        )
                        # 回退到BM25
                        method = "bm25"
                        # 确保有BM25编码器
                        if not self.sparse_encoder:
                            from .encoders import SparseEncoder
                            try:
                                self.sparse_encoder = SparseEncoder(
                                    method="bm25",
                                    splade_model_path=None,
                                    device=self.config.use_device
                                )
                                logger.info("已初始化BM25编码器用于回退")
                            except Exception as e:
                                logger.error(f"初始化BM25编码器失败: {e}，跳过稀疏检索")
                                return []
                        from .encoders.sparse_encoder import BM25Encoder
                        if not isinstance(self.sparse_encoder.encoder, BM25Encoder):
                            from .encoders import SparseEncoder
                            try:
                                self.sparse_encoder = SparseEncoder(
                                    method="bm25",
                                    splade_model_path=None,
                                    device=self.config.use_device
                                )
                                logger.info("已切换到BM25编码器用于回退")
                            except Exception as e:
                                logger.error(f"初始化BM25编码器失败: {e}，跳过稀疏检索")
                                return []
                        # 回退到BM25，重新调用方法
                        logger.info("SPLADE向量提取失败，回退到BM25检索")
                        return self._retrieve_with_sparse(
                            candidate_results=candidate_results,
                            query=query,
                            doc_type=doc_type,
                            sparse_retrieval_method="bm25"  # 强制使用BM25
                        )
                    else:
                        # splade_vectors_list 不为 None，但可能所有元素都是 None
                        valid_count = sum(1 for v in splade_vectors_list if v is not None)
                        if valid_count == 0:
                            logger.warning(
                                f"所有 {len(candidate_texts)} 个候选区块都没有有效的SPLADE向量。"
                                f"这可能是因为：1) 索引时未生成SPLADE向量（旧数据或索引配置问题）；"
                                f"2) SPLADE向量解析失败（格式问题）。回退到BM25检索。"
                            )
                            # 回退到BM25，重新调用方法
                            return self._retrieve_with_sparse(
                                candidate_results=candidate_results,
                                query=query,
                                doc_type=doc_type,
                                sparse_retrieval_method="bm25"  # 强制使用BM25
                            )
                        else:
                            logger.warning(
                                f"只有 {valid_count}/{len(candidate_texts)} 个候选区块有有效的SPLADE向量。"
                                f"缺失SPLADE向量的区块可能是旧数据或索引配置问题。"
                                f"将为缺失的区块设置稀疏分数为0。"
                            )
                            # 为有向量的区块计算分数，为没有向量的区块设置0
                            sparse_scores = []
                            for idx, splade_vecs in enumerate(splade_vectors_list):
                                if splade_vecs is None or len(splade_vecs) == 0:
                                    sparse_scores.append(0.0)
                                elif len(splade_vecs) == 1:
                                    sub_scores = self.sparse_encoder.encoder.calculate_similarity(query_vector, splade_vecs)
                                    sparse_scores.append(sub_scores[0] if sub_scores else 0.0)
                                else:
                                    sub_scores = self.sparse_encoder.encoder.calculate_similarity(query_vector, splade_vecs)
                                    aggregated_score = max(sub_scores) if sub_scores else 0.0
                                    sparse_scores.append(aggregated_score)
                try:
                    self._splade_semaphore.release()
                except Exception:
                    pass
                
                # 对 SPLADE 分数进行归一化，使其与 BM25 和向量分数在同一尺度（0-1）
                # SPLADE 点积值可能很大，需要归一化以便与 BM25（sigmoid归一化，0-1）和向量分数（0-1）合并
                # 使用 sigmoid 归一化，与 BM25 保持一致，确保两种稀疏检索方法使用相同的归一化策略
                if sparse_scores:
                    logger.debug(f"SPLADE分数归一化前: min={min(sparse_scores):.4f}, max={max(sparse_scores):.4f}, count={len(sparse_scores)}")
                    # 使用 sigmoid 归一化到 0-1 范围（与 BM25 保持一致）
                    # sigmoid 归一化公式：1 / (1 + exp(-score / scale))
                    # scale 参数用于调整 sigmoid 曲线的陡峭程度，这里使用与 BM25 相同的 scale=10
                    sparse_scores_array = np.array(sparse_scores)
                    normalized_scores = 1 / (1 + np.exp(-sparse_scores_array / 10))
                    sparse_scores = normalized_scores.tolist()
                    logger.debug(f"SPLADE分数归一化后（sigmoid）: min={min(sparse_scores):.4f}, max={max(sparse_scores):.4f}")
                else:
                    logger.warning("SPLADE分数列表为空")
            else:
                # 未知的检索方法，记录错误并跳过
                logger.error(f"未知的稀疏检索方法: {method}，跳过稀疏检索")
                return []
        except Exception as e:
            logger.warning(f"计算稀疏相似度失败: {e}，跳过稀疏检索")
            import traceback
            logger.debug(traceback.format_exc())
            return []

        # SPLADE 阶段汇总埋点：如果明显慢，打印拆分耗时，便于判断是服务端排队还是本地解析/编码导致
        if method == "splade":
            total_splade_s = time.perf_counter() - splade_stage_t0
            if total_splade_s >= 3.0 or splade_wait_parse_s >= 0.5 or splade_wait_compute_s >= 0.5:
                logger.info(
                    f"SPLADE阶段耗时: doc_type={doc_type}, candidates={len(candidate_texts)}, "
                    f"wait_parse={splade_wait_parse_s:.3f}s, parse={splade_parse_s:.3f}s, "
                    f"wait_compute={splade_wait_compute_s:.3f}s, encode={splade_encode_s:.3f}s, "
                    f"sim={splade_sim_s:.3f}s, total={total_splade_s:.3f}s"
                )
        
        # 构建结果列表（确保所有候选区块都被包含）
        sparse_results = []
        text_idx = 0
        for metadata, _ in candidate_results:
            text = metadata.get('sentence_text', '')
            if text and text_idx < len(sparse_scores):
                sparse_results.append((metadata, sparse_scores[text_idx]))
                text_idx += 1
            else:
                # 如果没有文本或分数，分数设为0
                sparse_results.append((metadata, 0.0))
        
        return sparse_results
    
    def _calculate_bm25_with_cache(
        self,
        query: str,
        doc_texts: List[str],
        doc_type: Optional[str] = None
    ) -> List[float]:
        """
        使用缓存的BM25索引计算分数（优化）
        
        Args:
            query: 查询文本
            doc_texts: 文档文本列表
            doc_type: 文档类型（用于缓存键）
            
        Returns:
            BM25分数列表
        """
        # 对于候选区块，直接使用动态计算（因为候选是动态的）
        # 缓存主要用于全量索引场景，这里保持原有逻辑
        return self.sparse_encoder.calculate_similarity_from_text(
            query_text=query,
            doc_texts=doc_texts,
            doc_vectors=None
        )
    
    def _retrieve_with_bm25(
        self,
        candidate_results: List[Tuple[Dict, float]],
        query: str
    ) -> List[Tuple[Dict, float]]:
        """
        基于候选区块计算 BM25 分数（已废弃，使用 _retrieve_with_sparse）
        
        保留此方法用于向后兼容
        
        Args:
            candidate_results: 向量检索得到的候选区块列表，格式为 [(metadata, score), ...]
            query: 查询文本
            
        Returns:
            [(元数据, BM25分数), ...]
        """
        logger.warning("_retrieve_with_bm25 已废弃，请使用 _retrieve_with_sparse")
        return self._retrieve_with_sparse(candidate_results, query, sparse_retrieval_method=None)
        if not candidate_results:
            return []
        
        # 提取候选区块的文本，并建立索引映射
        candidate_texts = []
        candidate_indices = []  # 记录每个候选文本在原始 candidate_results 中的索引
        for idx, (metadata, _) in enumerate(candidate_results):
            text = metadata.get('sentence_text', '')
            if text:
                candidate_texts.append(text)
                candidate_indices.append(idx)
        
        if not candidate_texts:
            return []
        
        # 对候选文本进行分词
        tokenized_texts = [self._tokenize(text) for text in candidate_texts]
        
        # 创建临时 BM25 索引（只包含候选区块）
        try:
            bm25_index = BM25Okapi(tokenized_texts)
        except Exception as e:
            logger.warning(f"构建 BM25 索引失败: {e}，跳过 BM25 计算")
            return []
        
        # 分词查询
        query_tokens = self._tokenize(query)
        if not query_tokens:
            return []
        
        # 计算 BM25 分数
        scores = bm25_index.get_scores(query_tokens)
        
        # 构建结果，使用索引映射确保与原始 candidate_results 对应
        # 注意：返回所有候选区块的 BM25 分数（即使为 0），确保合并时不会丢失候选区块
        bm25_results = []
        max_score = max(scores) if len(scores) > 0 and max(scores) > 0 else 1.0
        
        for candidate_idx, original_idx in enumerate(candidate_indices):
            if candidate_idx < len(scores):
                # 获取原始元数据
                metadata, _ = candidate_results[original_idx]
                # 归一化 BM25 分数到 0-1 范围（即使分数为 0 也返回，确保合并时包含所有候选区块）
                normalized_score = min(scores[candidate_idx] / max_score, 1.0) if max_score > 0 else 0.0
                bm25_results.append((metadata, normalized_score))
        
        return bm25_results
    
    def _merge_sentence_results(
        self,
        vector_results: List[Tuple[Dict, float]],
        sparse_results: List[Tuple[Dict, float]]
    ) -> List[Tuple[Dict, float]]:
        """
        合并向量检索和稀疏检索结果（BM25或SPLADE）
        
        确保所有 vector_results 中的候选区块都会被包含在最终结果中，
        即使它们在 sparse_results 中不存在（稀疏分数为 0）
        
        Args:
            vector_results: 向量检索结果
            sparse_results: 稀疏检索结果（BM25或SPLADE，应该包含所有候选区块的稀疏分数，即使为 0）
            
        Returns:
            合并后的结果（包含所有候选区块）
        """
        # 使用字典存储每个句子的分数
        # 格式：{sentence_id: (vector_score, sparse_score, metadata)}
        sentence_scores: Dict[str, Tuple[float, float, Dict]] = {}
        
        # 首先处理所有向量检索结果（确保所有候选区块都被包含）
        for metadata, score in vector_results:
            sentence_id = self._get_sentence_id(metadata)
            # 初始化：向量分数 = score，稀疏分数 = 0.0（如果后续在 sparse_results 中找到会更新）
            sentence_scores[sentence_id] = (score, 0.0, metadata)
        
        # 然后更新稀疏分数（只更新在 sparse_results 中存在的候选区块）
        for metadata, score in sparse_results:
            sentence_id = self._get_sentence_id(metadata)
            if sentence_id in sentence_scores:
                # 更新稀疏分数
                vec_score, _, meta = sentence_scores[sentence_id]
                sentence_scores[sentence_id] = (vec_score, score, meta)
            else:
                # 如果 sparse_results 中有但 vector_results 中没有（不应该发生，但为了健壮性处理）
                logger.warning(
                    f"稀疏检索结果中发现不在向量检索结果中的句子: {sentence_id}，"
                    f"将添加（向量分数为 0）"
                )
                sentence_scores[sentence_id] = (0.0, score, metadata)
        
        # 合并分数
        merged_results = []
        for sentence_id, (vec_score, sparse_score, metadata) in sentence_scores.items():
            # 加权平均
            combined_score = (
                self.config.vector_search_weight * vec_score +
                self.config.sparse_search_weight * sparse_score
            )
            merged_results.append((metadata, combined_score))
        
        # 按分数排序
        merged_results.sort(key=lambda x: x[1], reverse=True)
        
        logger.debug(
            f"合并结果: 向量检索 {len(vector_results)} 个，"
            f"{self.config.sparse_retrieval_method.upper()} 检索 {len(sparse_results)} 个，"
            f"合并后 {len(merged_results)} 个"
        )
        
        return merged_results
    
    def _get_sentence_id(self, metadata: Dict) -> str:
        """
        生成句子唯一 ID
        
        优化：使用元数据中的信息生成唯一ID，用于结果合并
        注意：由于ID格式已改为hash，这里使用doi+doc_name+chunk_index作为唯一标识
        """
        # 使用doi、doc_name和chunk_index作为唯一标识（用于结果合并）
        return f"{metadata.get('doi', '')}_{metadata.get('doc_name', '')}_{metadata.get('chunk_index', '')}"
    
    def _parse_metadata_json(self, metadata: Dict) -> Dict:
        """
        解析元数据中的 JSON 字符串字段
        
        Args:
            metadata: 元数据字典
            
        Returns:
            解析后的元数据字典
        """
        parsed_metadata = metadata.copy()

        # 只解析“确定小且必要”的字段，避免误解析超大字段导致性能问题
        # 特别是 `splade_vectors` 可能非常大，必须在稀疏检索阶段按需解析
        allowed_json_fields = {'publication_types', 'publication_types_list'}
        skip_keys = {"splade_vectors", "splade_vector", "splade", "sparse_vector", "sparse_vectors"}

        for key, value in parsed_metadata.items():
            if key in skip_keys:
                continue
            if key not in allowed_json_fields:
                continue

            # 如果值是字符串且看起来像 JSON，尝试解析
            if isinstance(value, str) and value.strip().startswith(('{', '[')):
                # 保护：避免解析异常长字符串
                if len(value) > 8192:
                    continue
                try:
                    parsed_value = json.loads(value)
                    parsed_metadata[key] = parsed_value
                except (json.JSONDecodeError, ValueError):
                    # 如果不是有效的 JSON，保持原值
                    pass

        return parsed_metadata
    
    def _merge_to_paragraphs(
        self,
        sentence_results: List[Tuple[Dict, float]],
        result_filter_threshold: Optional[float] = None
    ) -> List[Dict[str, Any]]:
        """
        将句子级/区块级结果合并为段落级结果
        
        优化：完全从元信息中提取段落信息进行合并
        - 使用 paragraph_index 进行段落分组
        - 使用 chunk_index 进行排序
        - 使用 chunk_granularity 决定合并方式
        
        Args:
            sentence_results: 句子级/区块级检索结果
            result_filter_threshold: 混合检索后结果过滤的阈值（可选），如果为 None 则使用配置中的默认值
            
        Returns:
            段落级结果列表（已通过result_filter_threshold过滤）
        """
        # 使用传入的阈值或配置中的默认值
        threshold = result_filter_threshold if result_filter_threshold is not None else self.config.score_threshold
        
        # 按段落分组（从元信息中提取：DOI + doc_name + paragraph_index）
        paragraph_groups: Dict[str, List[Tuple[Dict, float]]] = defaultdict(list)
        
        for metadata, score in sentence_results:
            # 从元信息中提取段落索引（用于段落分组）
            paragraph_index = metadata.get('paragraph_index', 0)
            para_key = f"{metadata.get('doi', '')}_{metadata.get('doc_name', '')}_{paragraph_index}"
            paragraph_groups[para_key].append((metadata, score))
        
        # 合并每个段落
        paragraph_results = []
        for para_key, sentences in paragraph_groups.items():
            if not sentences:
                continue
            
            # 过滤低相关性句子（使用指定的阈值）
            filtered_sentences = [
                (meta, score) for meta, score in sentences
                if score >= threshold
            ]
            
            if not filtered_sentences:
                # 如果所有句子都被过滤，保留最高分的句子
                filtered_sentences = [max(sentences, key=lambda x: x[1])]
            
            # 计算段落分数（使用高相关性句子的平均分数）
            paragraph_scores = [score for _, score in filtered_sentences]
            paragraph_score = np.mean(paragraph_scores) if paragraph_scores else 0.0
            
            # 获取段落信息（从第一个句子获取）
            first_meta = filtered_sentences[0][0]
            
            # 从元信息中提取chunk_index进行排序，然后合并所有chunk的文本得到完整段落
            # 排序确保文本按原始顺序合并（从元信息中的chunk_index提取）
            sorted_sentences = sorted(
                filtered_sentences,
                key=lambda x: x[0].get('chunk_index', 0)  # 从元信息中提取chunk_index
            )
            
            # 合并所有chunk的文本得到完整段落（从元信息中的sentence_text提取）
            paragraph_text_parts = []
            for meta, _ in sorted_sentences:
                chunk_text = meta.get('sentence_text', '')  # 从元信息中提取文本
                if chunk_text:
                    paragraph_text_parts.append(chunk_text)
            
            # 根据元信息中的chunk_granularity决定如何合并
            chunk_granularity = first_meta.get('chunk_granularity', 'sentence')  # 从元信息中提取
            if chunk_granularity == "sentence":
                # 句子模式：用空格连接
                paragraph_text = " ".join(paragraph_text_parts)
            else:
                # 段落模式：直接连接（可能已经是完整段落，或需要合并多个段落块）
                paragraph_text = "".join(paragraph_text_parts)
            
            # 构建段落结果
            paragraph_result = {
                'doi': first_meta.get('doi', ''),
                'doc_name': first_meta.get('doc_name', ''),
                'doc_title': first_meta.get('doc_title', ''),
                'doc_type': first_meta.get('doc_type', ''),  # 原始 doc_type（如 "Reliable research"）
                'analysis_type': first_meta.get('analysis_type', ''),  # 分析类型（如 "PICO"、"PI-Co"、"PCC"）
                'paragraph_text': paragraph_text,
                'score': paragraph_score,
                'sentence_count': len(filtered_sentences),
                'all_sentences': [
                    {
                        'text': meta.get('sentence_text', ''),
                        'score': score,
                        'index': meta.get('chunk_index', -1)
                    }
                    for meta, score in filtered_sentences
                ]
            }
            paragraph_results.append(paragraph_result)
        
        # 按分数排序
        paragraph_results.sort(key=lambda x: x['score'], reverse=True)
        
        return paragraph_results
    
    def retrieve(
        self,
        query: str,
        doc_types: Optional[List[str]] = None,
        top_k_sentences: Optional[int] = None,
        where: Optional[Dict[str, Any]] = None,
        result_filter_threshold: Optional[float] = None,
        merge_to_paragraphs: bool = False,
        use_cache: bool = True,
        sparse_retrieval_method: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        执行混合检索
        
        优化：支持结果缓存和参数优化
        
        Args:
            query: 查询文本
            doc_types: 指定的向量库类型列表，None 表示搜索所有类型
            top_k_sentences: 从向量库检索的候选区块数量（默认使用配置值，优化后为500），用于控制召回数量
            where: 元数据过滤条件（可选），例如 {"doi": "10.1001/jama.2010.884"}
                   支持 ChromaDB 的 where 查询语法，可用于限定搜索范围
            result_filter_threshold: 混合检索后结果过滤的阈值（可选），如果为 None 则使用配置中的默认值
            merge_to_paragraphs: 是否将句子级结果合并为段落级结果（默认 False，返回句子级结果）
            use_cache: 是否使用结果缓存（默认 True）
            sparse_retrieval_method: 稀疏检索方法（"bm25" 或 "splade"），如果为 None 则使用配置中的默认值
            -- TODO 证据检索中，因为文献本来就依照内容切分好了，所以无需去合并（而且evidence_collection中当前数据，paragraph_index记录错误都为0）
            -- 使用merge_to_paragraphs会错误的将全文合并
            
        Returns:
            如果 merge_to_paragraphs=False: 句子级检索结果列表（已通过result_filter_threshold过滤）
            如果 merge_to_paragraphs=True: 段落级检索结果列表（已通过result_filter_threshold过滤）
        """
        
        # 使用配置的默认值（优化后为500）
        if top_k_sentences is None:
            top_k_sentences = self.config.top_k_sentences
        
        # 结果缓存（优化）
        if use_cache and not where:  # 缓存不适用于带过滤条件的查询
            cache_key = self._get_cache_key(query, str(doc_types), top_k_sentences)
            if cache_key in self._result_cache:
                logger.debug(f"从缓存获取结果: {cache_key[:16]}...")
                return self._result_cache[cache_key]
        
        # 确定要搜索的文档类型
        if doc_types is None:
            doc_types = self.vector_store.get_all_collections()
        
        if not doc_types:
            logger.warning("没有可用的向量库")
            return []
        
        # 获取所有已存在的向量库集合
        available_collections = self.vector_store.get_all_collections()
        
        # 过滤出存在的向量库
        existing_doc_types = [dt for dt in doc_types if dt in available_collections]
        missing_doc_types = [dt for dt in doc_types if dt not in available_collections]
        
        if missing_doc_types:
            logger.info(f"以下向量库不存在，将跳过: {missing_doc_types}")
        
        if not existing_doc_types:
            logger.warning("没有可用的向量库进行检索")
            return []
        
        # 在所有存在的类型中检索
        all_sentence_results = []
        
        for doc_type in existing_doc_types:
            try:
                # 优化：并行执行向量检索和稀疏检索（如果启用）
                if self.config.use_hybrid_search and self.sparse_encoder:
                    # 并行检索：向量检索和稀疏检索可以并行（但稀疏检索依赖向量结果，所以先向量后稀疏）
                    vector_results = self._retrieve_with_vector(
                        doc_type=doc_type,
                        query=query,
                        k=top_k_sentences,
                        where=where,
                        vector_search_threshold=self.config.score_threshold
                    )
                    
                    # 稀疏检索：基于向量检索的候选区块计算稀疏分数
                    if vector_results:
                        # 确定使用的稀疏检索方法
                        method = sparse_retrieval_method or self.config.sparse_retrieval_method
                        sparse_results = self._retrieve_with_sparse(
                            candidate_results=vector_results,
                            query=query,
                            doc_type=doc_type,
                            sparse_retrieval_method=sparse_retrieval_method  # 使用传入的参数或配置中的默认值
                        )
                        logger.debug(
                            f"{doc_type}: 向量检索得到 {len(vector_results)} 个候选，"
                            f"{method.upper()} 计算得到 {len(sparse_results)} 个结果"
                        )
                    else:
                        sparse_results = []
                else:
                    # 仅向量检索
                    vector_results = self._retrieve_with_vector(
                        doc_type=doc_type,
                        query=query,
                        k=top_k_sentences,
                        where=where,
                        vector_search_threshold=self.config.score_threshold
                    )
                    sparse_results = []
                    logger.debug(
                        f"{doc_type}: 未使用稀疏检索，向量检索得到 {len(vector_results)} 个结果"
                    )
                
                # 合并结果
                # 注意：即使 sparse_results 不为空，也应该包含所有 vector_results 中的候选区块
                # 因为 _retrieve_with_sparse 现在返回所有候选区块的稀疏分数（即使为 0）
                if sparse_results and self.config.use_hybrid_search:
                    merged_results = self._merge_sentence_results(
                        vector_results=vector_results,
                        sparse_results=sparse_results
                    )
                    logger.debug(
                        f"{doc_type}: 合并后得到 {len(merged_results)} 个结果"
                    )
                else:
                    # 如果稀疏结果为空或未启用混合检索，直接使用向量检索结果
                    merged_results = vector_results
                    logger.debug(
                        f"{doc_type}: 未使用稀疏检索合并，直接使用向量检索结果 {len(merged_results)} 个"
                    )

                all_sentence_results.extend(merged_results)

            except Exception as e:
                logger.error(f"在 {doc_type} 中检索失败: {e}")
                continue

        # 合并所有类型的结果，按分数排序
        all_sentence_results.sort(key=lambda x: x[1], reverse=True)
        # 注意：向量库检索时已经通过 k=top_k_sentences 限制了数量，这里不需要再次截断

        # 确定使用的分数阈值（混合检索后的过滤阈值）
        final_filter_threshold = result_filter_threshold if result_filter_threshold is not None else self.config.score_threshold
        
        # 根据 merge_to_paragraphs 参数决定返回格式
        if merge_to_paragraphs:
            # 转换为段落级结果（使用指定的阈值进行过滤）
            paragraph_results = self._merge_to_paragraphs(
                all_sentence_results,
                result_filter_threshold=final_filter_threshold
            )
            
            # 缓存结果（优化）
            if use_cache and not where:
                cache_key = self._get_cache_key(query, str(doc_types), top_k_sentences)
                if len(self._result_cache) >= self.result_cache_size:
                    oldest_key = next(iter(self._result_cache))
                    del self._result_cache[oldest_key]
                self._result_cache[cache_key] = paragraph_results
                logger.debug(f"结果已缓存: {cache_key[:16]}...")
            
            # 返回所有通过阈值过滤的段落级结果
            return paragraph_results
        else:
            # 返回句子级结果（应用分数阈值过滤）
            sentence_results = []
            for metadata, score in all_sentence_results:
                if score >= final_filter_threshold:
                    # 转换为字典格式，保持与段落级结果类似的格式
                    # 同时保留完整的 metadata 以支持临床版等其他模块
                    sentence_result = {
                        'doi': metadata.get('doi', ''),
                        'doc_name': metadata.get('doc_name', ''),
                        'doc_title': metadata.get('doc_title', ''),
                        'doc_type': metadata.get('doc_type', ''),
                        'analysis_type': metadata.get('analysis_type', ''),
                        'paragraph_text': metadata.get('sentence_text', ''),  # 句子级结果，paragraph_text 就是句子文本
                        'score': score,
                        'sentence_count': 1,  # 句子级结果，每个结果只有1个句子
                        'chunk_index': metadata.get('chunk_index', -1),
                        'paragraph_index': metadata.get('paragraph_index', 0),
                        'chunk_granularity': metadata.get('chunk_granularity', 'sentence'),
                        'all_sentences': [
                            {
                                'text': metadata.get('sentence_text', ''),
                                'score': score,
                                'index': metadata.get('chunk_index', -1)
                            }
                        ],
                        # 保留完整的 metadata，支持临床版等模块获取所有字段
                        # 临床版需要: rec_id, scenario, rec_text, topic, applicability, 
                        # strength, evidence_level, supporting_context, heading_path
                        'metadata': metadata
                    }
                    sentence_results.append(sentence_result)
            
            # 缓存结果（优化）
            if use_cache and not where:
                cache_key = self._get_cache_key(query, str(doc_types), top_k_sentences)
                # LRU缓存：如果超过大小限制，删除最旧的
                if len(self._result_cache) >= self.result_cache_size:
                    # 删除第一个（FIFO）
                    oldest_key = next(iter(self._result_cache))
                    del self._result_cache[oldest_key]
                self._result_cache[cache_key] = sentence_results
                logger.debug(f"结果已缓存: {cache_key[:16]}...")
            
            # 返回所有通过阈值过滤的句子级结果
            return sentence_results

    def rebuild_bm25_indices(self, doc_types: Optional[List[str]] = None):
        """
        重建 BM25 索引（已废弃）

        注意：此方法已废弃。现在 BM25 检索基于向量检索的候选区块动态计算，
        不再需要预先构建或重建索引。保留此方法仅用于向后兼容。

        Args:
            doc_types: 要重建的类型列表，None 表示重建所有类型
        """
        logger.warning(
            f"rebuild_bm25_indices 已废弃。现在 BM25 检索基于向量检索的候选区块动态计算，"
            f"不再需要预先构建索引。此调用将被忽略。"
        )
        # 清理旧的索引数据（如果存在）
        if doc_types is None:
            doc_types = self.vector_store.get_all_collections()

        for doc_type in doc_types:
            if doc_type in self.bm25_indices:
                del self.bm25_indices[doc_type]
            if doc_type in self.bm25_texts:
                del self.bm25_texts[doc_type]
            if doc_type in self.bm25_metadatas:
                del self.bm25_metadatas[doc_type]

        logger.info(f"已清理 {len(doc_types)} 个旧的 BM25 索引数据（不再需要）")

    def calculate_text_similarity(
        self,
        text1: str,
        text2: str
    ) -> float:
        """
        计算两个文本的相似度（使用BM25+向量相似度）

        结合 BM25 和向量相似度，使用配置中的权重进行合并

        Args:
            text1: 文本1（查询文本）
            text2: 文本2（文档文本）

        Returns:
            相似度分数（0-1之间）
        """
        # 1. 计算BM25相似度
        bm25_score = self._calculate_bm25_similarity(text1, text2)

        # 2. 计算向量相似度（如果可用）
        vector_score = self._calculate_vector_similarity(text1, text2)

        # 3. 合并分数（使用配置中的权重）
        if vector_score is not None:
            # 使用配置的权重合并
            combined_score = (
                self.config.dense_search_weight * vector_score +
                self.config.sparse_search_weight * bm25_score
            )
        else:
            # 如果向量相似度不可用，只使用BM25
            combined_score = bm25_score

        return float(combined_score)

    def calculate_text_similarities_batch(
        self,
        query_text: str,
        doc_texts: List[str]
    ) -> List[float]:
        """
        批量计算一个查询文本与多个文档文本的相似度（优化版本）
        
        对于相同的查询文本，只嵌入一次，然后与多个文档文本批量计算相似度
        这可以显著提升性能，特别是当有多个文档需要与同一个查询文本比较时
        
        Args:
            query_text: 查询文本（单个）
            doc_texts: 文档文本列表（多个）
            
        Returns:
            相似度分数列表，与 doc_texts 一一对应
        """
        if not doc_texts:
            return []
        
        results = []
        
        try:
            # 优化：对于相同的查询文本，只嵌入一次
            embeddings = self.vector_store.embeddings
            
            # 批量嵌入文档文本（如果支持）
            try:
                # 尝试批量嵌入（如果嵌入模型支持）
                doc_embeddings = embeddings.embed_documents(doc_texts)
                query_embedding = embeddings.embed_query(query_text)
                
                # 批量计算余弦相似度
                import numpy as np
                query_array = np.array(query_embedding)
                query_norm = np.linalg.norm(query_array)
                
                if query_norm == 0:
                    # 如果查询向量为零，所有相似度都为0
                    vector_scores = [0.0] * len(doc_texts)
                else:
                    query_normalized = query_array / query_norm
                    
                    # 批量计算余弦相似度
                    doc_arrays = np.array(doc_embeddings)
                    doc_norms = np.linalg.norm(doc_arrays, axis=1, keepdims=True)
                    doc_norms = np.where(doc_norms == 0, 1, doc_norms)  # 避免除零
                    doc_normalized = doc_arrays / doc_norms
                    
                    # 批量计算点积（余弦相似度）
                    cosine_sims = np.dot(doc_normalized, query_normalized)
                    
                    # 将余弦相似度从[-1, 1]映射到[0, 1]
                    vector_scores = ((cosine_sims + 1) / 2.0).tolist()
            except (AttributeError, TypeError):
                # 如果嵌入模型不支持批量嵌入，回退到逐个计算
                vector_scores = []
                for doc_text in doc_texts:
                    vector_score = self._calculate_vector_similarity(query_text, doc_text)
                    vector_scores.append(vector_score if vector_score is not None else 0.0)
            
            # 批量计算BM25相似度（需要逐个计算，因为BM25需要为每个文档创建索引）
            bm25_scores = []
            for doc_text in doc_texts:
                bm25_score = self._calculate_bm25_similarity(query_text, doc_text)
                bm25_scores.append(bm25_score)
            
            # 合并分数
            for i in range(len(doc_texts)):
                vector_score = vector_scores[i] if i < len(vector_scores) else 0.0
                bm25_score = bm25_scores[i] if i < len(bm25_scores) else 0.0
                
                # vector_score 在批量计算中已经是 float，不会是 None
                if vector_score is not None and vector_score > 0:
                    combined_score = (
                        self.config.dense_search_weight * vector_score +
                        self.config.sparse_search_weight * bm25_score
                    )
                else:
                    combined_score = bm25_score
                
                results.append(float(combined_score))
                
        except Exception as e:
            logger.warning(f"批量计算相似度失败: {e}，回退到逐个计算")
            # 回退到逐个计算
            for doc_text in doc_texts:
                similarity = self.calculate_text_similarity(query_text, doc_text)
                results.append(similarity)
        
        return results

    def _calculate_bm25_similarity(
        self,
        query_text: str,
        doc_text: str
    ) -> float:
        """
        计算两个文本之间的BM25相似度
        
        Args:
            query_text: 查询文本
            doc_text: 文档文本
            
        Returns:
            BM25相似度分数（0-1之间，已归一化）
        """
        try:
            from rank_bm25 import BM25Okapi
        except ImportError:
            logger.warning("rank_bm25未安装，使用简单的词汇重叠度计算相似度")
            # 回退到简单的词汇重叠度
            query_words = set(query_text.lower().split())
            doc_words = set(doc_text.lower().split())
            if not query_words or not doc_words:
                return 0.0
            intersection = query_words.intersection(doc_words)
            union = query_words.union(doc_words)
            return len(intersection) / len(union) if union else 0.0
        
        try:
            # 使用 HybridRetriever 的分词方法
            tokenized_doc = self._tokenize(doc_text)
            if not tokenized_doc:
                return 0.0
            
            # 创建临时BM25索引（只包含文档文本）
            bm25_index = BM25Okapi([tokenized_doc])
            
            # 对查询文本进行分词
            query_tokens = self._tokenize(query_text)
            if not query_tokens:
                return 0.0
            
            # 计算BM25分数
            scores = bm25_index.get_scores(query_tokens)
            bm25_raw_score = scores[0] if len(scores) > 0 else 0.0
            
            # 归一化BM25分数到0-1范围
            # BM25分数可能为负或很大，需要进行归一化
            if bm25_raw_score <= 0:
                normalized_score = 0.0
            else:
                # 使用简单的缩放方法：min(score / max_score, 1.0)
                # 假设最大分数约为10
                normalized_score = min(bm25_raw_score / 10.0, 1.0)
            
            return float(normalized_score)
            
        except Exception as e:
            logger.warning(f"计算BM25相似度失败: {e}，使用简单匹配")
            # 回退到简单匹配
            query_words = set(query_text.lower().split())
            doc_words = set(doc_text.lower().split())
            if not query_words or not doc_words:
                return 0.0
            intersection = query_words.intersection(doc_words)
            union = query_words.union(doc_words)
            return len(intersection) / len(union) if union else 0.0
    
    def _calculate_vector_similarity(
        self,
        text1: str,
        text2: str
    ) -> Optional[float]:
        """
        计算两个文本之间的向量相似度
        
        使用向量库的嵌入模型计算相似度
        
        Args:
            text1: 文本1
            text2: 文本2
            
        Returns:
            向量相似度分数（0-1之间），如果不可用则返回None
        """
        try:
            # 使用向量库的嵌入模型
            embeddings = self.vector_store.embeddings
            
            # 获取两个文本的嵌入向量
            emb1 = embeddings.embed_query(text1)
            emb2 = embeddings.embed_query(text2)
            
            # 计算余弦相似度
            import numpy as np
            emb1_array = np.array(emb1)
            emb2_array = np.array(emb2)
            
            # 归一化向量
            norm1 = np.linalg.norm(emb1_array)
            norm2 = np.linalg.norm(emb2_array)
            
            if norm1 == 0 or norm2 == 0:
                return 0.0
            
            emb1_normalized = emb1_array / norm1
            emb2_normalized = emb2_array / norm2
            
            # 计算余弦相似度
            cosine_sim = np.dot(emb1_normalized, emb2_normalized)
            
            # 将余弦相似度从[-1, 1]映射到[0, 1]
            normalized_score = (cosine_sim + 1) / 2.0
            
            return float(normalized_score)
            
        except Exception as e:
            logger.debug(f"计算向量相似度失败: {e}，跳过向量相似度计算")
            return None

