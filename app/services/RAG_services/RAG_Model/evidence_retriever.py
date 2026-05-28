#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
证据检索器（重构版）

使用策略模式和索引器分离，实现清晰的职责划分
"""
import os
import sys
import re
import json
import queue
from typing import List, Dict, Any, Optional
import logging
from sqlalchemy.orm import Session
from pathlib import Path
from concurrent.futures import as_completed

from . import (
    VectorStore,
    TextIndexer,
    HybridRetriever,
    RAGConfig
)
from .evidence_indexer import EvidenceIndexer
from .retrieval_strategies import (
    DirectRetrievalStrategy,
    STRATEGY_MAP
)
from app.services.RAG_services.question_cache_handler import QuestionCacheHandler
from app.utils.doi import normalize_doi, normalize_dois
from .concurrency import shared_executor

# 导入问题扩展相关模块
try:
    from app.utils.file_process.pico_process.query_expander import QueryExpander
    from app.utils.file_process.pico_process.document_extractor import DocumentExtractor
    from app.utils.file_process.pdf_process.md_parser import MDParser
except ImportError:
    # 如果失败，尝试从旧路径导入（兼容旧项目结构）
    import app
    app_dir = os.path.dirname(app.__file__)
    project_root = os.path.dirname(app_dir)
    sys.path.insert(0, project_root)
    try:
        from utils.file_process.pico_process.query_expander import QueryExpander
        from utils.file_process.pico_process.document_extractor import DocumentExtractor
        from utils.file_process.pdf_process.md_parser import MDParser
    except ImportError as e:
        logger = logging.getLogger(__name__)
        logger.warning(f"无法导入问题扩展模块: {e}。问题扩展功能将不可用。")
        QueryExpander = None
        DocumentExtractor = None
        MDParser = None

logger = logging.getLogger(__name__)


class EvidenceRetriever:
    """
    证据检索器（重构版）

    职责：
    1. 组件初始化和生命周期管理
    2. 协调检索策略执行
    3. 提供问题扩展和抽取的辅助方法
    4. 委托索引逻辑给 EvidenceIndexer
    """

    def __init__(
        self,
        chroma_db_path: str = "./chroma_db",
        embedding_model_name: str = "BAAI/bge-m3",
        use_device: str = "cpu",
        score_threshold: float = 0.3,
        local_model_path: Optional[str] = None,
        llm_model_config_path: Optional[str] = None,
        llm_model_name: Optional[str] = None,
        enable_query_expansion: bool = True,
        enable_document_extraction: bool = True,
        prompts_json_path: Optional[str] = None,
        chroma_host: Optional[str] = None,
        chroma_port: Optional[int] = None,
        splade_model_path: Optional[str] = None,
        reranker_type: str = "none",
        rerank_mode: str = "base",
        rerank_use_fp16: bool = True,
        rerank_use_bf16: bool = False,
        rerank_directness_alpha: float = 0.4,
        rerank_directness_tau: float = 0.0,
        rerank_directness_layers: Optional[List[int]] = None,
        reranker_model_name_or_path: Optional[str] = None,
        rerank_backend_mode: str = "local",
        rerank_api_config_path: Optional[str] = None,
    ):
        """
        初始化证据检索器

        Args:
            chroma_db_path: ChromaDB 存储路径
            embedding_model_name: 嵌入模型名称
            use_device: 设备类型（cpu 或 cuda）
            score_threshold: 检索分数阈值（默认 0.9）
            local_model_path: 本地模型路径（可选，用于离线模式）
            sentence_split_method: 文本切分方法（"sentence_split" 或 "no_split"，默认 "no_split"）
            llm_model_config_path: LLM模型配置文件路径（用于问题扩展和文档抽取）
            llm_model_name: LLM模型名称（用于问题扩展，必须在配置文件中定义）
            enable_query_expansion: 是否启用问题扩展功能（默认 True）
            enable_document_extraction: 是否启用文档抽取功能（默认 True）
            prompts_json_path: 文档抽取提示词JSON文件路径（可选）
            chroma_host: ChromaDB 服务器地址（可选）
            chroma_port: ChromaDB 服务器端口（可选）
            splade_model_path: SPLADE模型路径（可选，从app/core/config.py读取，如果为None则使用默认路径）
        """
        # 创建配置
        self.config = RAGConfig(
            chroma_db_path=chroma_db_path,
            embedding_model_name=embedding_model_name,
            use_device=use_device,
            score_threshold=score_threshold,
            splade_model_path=splade_model_path,
            reranker_type=reranker_type,
            rerank_mode=rerank_mode,
            rerank_use_fp16=rerank_use_fp16,
            rerank_use_bf16=rerank_use_bf16,
            directness_alpha=rerank_directness_alpha,
            directness_tau=rerank_directness_tau,
            directness_layers=rerank_directness_layers,
            reranker_model_name_or_path=reranker_model_name_or_path,
            rerank_backend_mode=rerank_backend_mode,
            rerank_api_config_path=rerank_api_config_path,
        )
        self.config.validate()

        # 如果没有指定本地路径，尝试从 modelscope 缓存查找
        if local_model_path is None:
            modelscope_cache = os.path.expanduser("~/.cache/modelscope/hub")
            potential_path = os.path.join(modelscope_cache, embedding_model_name)
            if os.path.exists(potential_path):
                local_model_path = potential_path
                logger.info(f"自动检测到 modelscope 模型路径: {local_model_path}")

        # 创建向量库管理器（传入config以初始化SPLADE编码器）
        self.vector_store = VectorStore(
            db_path=self.config.chroma_db_path,
            embedding_model_name=self.config.embedding_model_name,
            use_device=self.config.use_device,
            local_model_path=local_model_path,
            chroma_host=chroma_host,
            chroma_port=chroma_port,
            config=self.config
        )

        # 创建索引器
        self.indexer = TextIndexer(
            vector_store=self.vector_store,
            config=self.config
        )

        # 创建检索器
        self.retriever = HybridRetriever(
            vector_store=self.vector_store,
            config=self.config
        )

        # 初始化 reranker（可选）
        self.reranker = None
        try:
            from app.services.RAG_services.RAG_Model.reranking import build_reranker
            from app.services.RAG_services.RAG_Model.reranking.bge_reranker_layerwise import BGERerankerLayerWise
        except Exception:
            build_reranker = None  # type: ignore
            BGERerankerLayerWise = None  # type: ignore

        backend_mode = str(getattr(self.config, "rerank_backend_mode", "local") or "local").lower()
        if self.config.reranker_type and str(self.config.reranker_type).lower() != "none":
            if backend_mode == "api":
                try:
                    from app.services.RAG_services.RAG_Model.reranking.api_reranker_router import ApiRerankerRouter
                    self.reranker = ApiRerankerRouter(
                        config_path=self.config.rerank_api_config_path,
                        rerank_top_k=int(getattr(self.config, "rerank_top_k", 0) or 0) or None,
                    )
                    logger.info("Reranker 初始化完成: backend=api (ApiRerankerRouter)")
                except Exception as e:
                    logger.warning(f"API Reranker 初始化失败，已禁用 rerank: {e}", exc_info=True)
                    self.reranker = None
            elif build_reranker is None:
                logger.warning("Reranking模块导入失败，已禁用 rerank")
            else:
                try:
                    rtype = str(self.config.reranker_type).lower()
                    if rtype == "bge_m3":
                        self.reranker = build_reranker(
                            "bge-reranker-v2-m3",
                            model_name_or_path=self.config.reranker_model_name_or_path or None,
                            use_fp16=self.config.rerank_use_fp16,
                            rerank_top_k=int(getattr(self.config, "rerank_top_k", 0) or 0) or None,
                            use_device=self.config.use_device,
                        )
                    elif rtype == "bge_layerwise":
                        mode = str(self.config.rerank_mode or "base").lower()
                        self.reranker = build_reranker(
                            "bge-reranker-v2-minicpm-layerwise",
                            model_name_or_path=self.config.reranker_model_name_or_path or None,
                            use_fp16=self.config.rerank_use_fp16,
                            use_bf16=self.config.rerank_use_bf16,
                            cutoff_layers=self.config.directness_layers if mode == "directness" else [28],
                            rerank_top_k=int(getattr(self.config, "rerank_top_k", 0) or 0) or None,
                            use_device=self.config.use_device,
                        )
                        if BGERerankerLayerWise is not None and isinstance(self.reranker, BGERerankerLayerWise):
                            if mode == "directness":
                                self.reranker.scoring_mode = "directness"
                                self.reranker.directness_alpha = float(self.config.directness_alpha)
                                self.reranker.directness_tau = float(self.config.directness_tau)
                                self.reranker.directness_layers = list(self.config.directness_layers or [20, 28, 40])
                            else:
                                self.reranker.scoring_mode = "base"
                                self.reranker.base_layer = 28
                    else:
                        logger.warning(f"未知 reranker_type={self.config.reranker_type}，已禁用 rerank")
                        self.reranker = None

                    if self.reranker is not None:
                        logger.info(f"Reranker 初始化完成: type={self.config.reranker_type}, mode={self.config.rerank_mode}")
                        # 参考 embedding 模型的“启动即加载”，在系统启动阶段预加载 reranker，
                        # 以便 DirectRetrievalStrategy 等策略第一次使用 rerank 时不触发昂贵的首次加载。
                        try:
                            warmup_fn = getattr(self.reranker, "warmup", None)
                            if callable(warmup_fn):
                                warmup_fn()
                                logger.info(f"Reranker 预加载完成: type={self.config.reranker_type}")
                        except Exception as e:
                            logger.warning(f"Reranker 预加载失败（将继续采用懒加载）: {e}", exc_info=True)
                except Exception as e:
                    logger.warning(f"Reranker 初始化失败，已禁用 rerank: {e}", exc_info=True)
                    self.reranker = None

        # rerank_parallel 时使用的实例池（懒加载）
        self._reranker_pool: Optional[queue.Queue] = None
        import threading
        self._pool_lock = threading.Lock()

        # 初始化问题扩展相关组件
        self.enable_query_expansion = enable_query_expansion
        self.query_expander = None

        if self.enable_query_expansion:
            self._init_query_expansion(llm_model_config_path, llm_model_name)

        # 初始化文档抽取相关组件
        self.enable_document_extraction = enable_document_extraction
        self.document_extractor = None

        if self.enable_document_extraction:
            self._init_document_extraction(llm_model_config_path, prompts_json_path, llm_model_name)

        # 初始化MD解析器
        self.md_parser = MDParser() if MDParser else None
        if not self.md_parser:
            logger.warning("MD解析器未正确导入，文档内证据索引功能将不可用")

        # 创建证据索引器（将索引逻辑分离）
        self.evidence_indexer = EvidenceIndexer(
            vector_store=self.vector_store,
            indexer=self.indexer,
            document_extractor=self.document_extractor,
            md_parser=self.md_parser,
            enable_document_extraction=self.enable_document_extraction
        )

        # 初始化检索策略（延迟创建，在需要时创建）
        self._retrieval_strategies = {}

        # 初始化问题缓存处理器（在系统启动时加载，避免每次访问都重新加载）
        try:
            self.question_cache_handler = QuestionCacheHandler()
            logger.info("问题缓存处理器初始化完成")
        except Exception as e:
            logger.warning(f"初始化问题缓存处理器失败: {e}，缓存功能将不可用")
            self.question_cache_handler = None

        logger.info("证据检索器初始化完成")

    def _init_query_expansion(
        self,
        llm_model_config_path: Optional[str],
        llm_model_name: Optional[str]
    ):
        """
        初始化问题扩展组件

        Args:
            llm_model_config_path: LLM模型配置文件路径
            llm_model_name: LLM模型名称
        """
        if not QueryExpander:
            logger.warning("问题扩展模块未正确导入，问题扩展功能将不可用")
            self.enable_query_expansion = False
            return

        if not llm_model_config_path or not llm_model_name:
            logger.warning("未提供LLM配置，问题扩展功能将不可用")
            self.enable_query_expansion = False
            return

        try:
            # 创建问题扩展器（支持数据库存储）
            import app
            app_dir = os.path.dirname(app.__file__)
            project_root = os.path.dirname(app_dir)
            cache_dir = os.path.join(project_root, "cache", "extraction_results")
            self.query_expander = QueryExpander(
                llm_model_config_path=llm_model_config_path,
                llm_model_name=llm_model_name,
                disease="Hypertension",
                cache_dir=cache_dir,
                use_db=True
            )

            logger.info(f"问题扩展功能已启用，使用模型: {llm_model_name}")

        except Exception as e:
            logger.error(f"初始化问题扩展组件失败: {e}")
            self.enable_query_expansion = False

    def _init_document_extraction(
        self,
        llm_model_config_path: Optional[str],
        prompts_json_path: Optional[str] = None,
        llm_model_name: Optional[str] = None
    ):
        """
        初始化文档抽取组件

        Args:
            llm_model_config_path: LLM模型配置文件路径
            llm_model_name: LLM模型名称
            prompts_json_path: 提示词JSON文件路径（可选）
        """
        if not DocumentExtractor:
            logger.warning("文档抽取模块未正确导入，文档抽取功能将不可用")
            self.enable_document_extraction = False
            return

        if not llm_model_config_path:
            logger.warning("未提供LLM配置，文档抽取功能将不可用")
            self.enable_document_extraction = False
            return

        try:
            # DocumentExtractor 需要 paradigm_prompts.json 格式的文件
            if prompts_json_path and os.path.exists(prompts_json_path):
                # 检查文件是否包含 templates 字段（paradigm_prompts.json 格式）
                try:
                    with open(prompts_json_path, 'r', encoding='utf-8') as f:
                        config_data = json.load(f)
                    if 'templates' not in config_data:
                        logger.info(f"传入的配置文件不是 paradigm_prompts.json 格式，使用默认配置")
                        prompts_json_path = None
                except Exception:
                    prompts_json_path = None

            # 如果 prompts_json_path 为 None，检查默认路径是否存在
            if prompts_json_path is None:
                import app.utils.prompts.paradigm_extractor as prompts_module
                prompts_dir = os.path.dirname(prompts_module.__file__)
                default_prompts_path = os.path.join(prompts_dir, "paradigm_prompts.json")

                if not os.path.exists(default_prompts_path):
                    logger.warning(
                        f"未找到 paradigm_prompts.json 文件（路径: {default_prompts_path}），"
                        f"文档抽取功能将不可用。"
                    )
                    self.enable_document_extraction = False
                    return

            # 创建文档抽取器（支持数据库存储），与问题扩展使用同一 LLM 模型（.env 中 LLM_MODEL_NAME）
            import app
            app_dir = os.path.dirname(app.__file__)
            project_root = os.path.dirname(app_dir)
            cache_dir = os.path.join(project_root, "cache", "extraction_results")
            doc_model = (llm_model_name or "").strip() or "qwen/qwen3-max"
            self.document_extractor = DocumentExtractor(
                model_config_path=llm_model_config_path,
                prompts_json_path=prompts_json_path,
                default_model_name=doc_model,
                cache_dir=cache_dir,
                use_db=True
            )

            logger.info(f"文档抽取功能已启用")

        except Exception as e:
            logger.error(f"初始化文档抽取组件失败: {e}")
            import traceback
            logger.debug(traceback.format_exc())
            self.enable_document_extraction = False

    def index_literature(
        self,
        db: Session,
        metadata_json_path: str,
        doc_base_path: Optional[str] = None,
        evidence_type: str = "doc",
        analysis_types: Optional[List[str]] = None
    ) -> Dict[str, int]:
        """
        索引文献到向量库（从JSON文件读取并同步到数据库）

        委托给 EvidenceIndexer 处理

        Args:
            db: 数据库会话（必需）
            metadata_json_path: 元数据JSON文件路径（必需）
            doc_base_path: 文献原文件的基础路径（如果 doc_name 是相对路径）
            evidence_type: 证据类型（"doc" 或 "evidence"），用于向量库分类，默认为 "doc"
            analysis_types: 分析类型列表（可选，用于过滤）

        Returns:
            每个 {evidence_type}_{analysis_type} 索引的句子数量统计
        """
        return self.evidence_indexer.index_literature(
            db=db,
            metadata_json_path=metadata_json_path,
            doc_base_path=doc_base_path,
            evidence_type=evidence_type,
            analysis_types=analysis_types
        )

    def index_evidence_chunks(
        self,
        db: Session,
        metadata_json_path: str,
        doc_base_path: Optional[str] = None,
        analysis_types: Optional[List[str]] = None
    ) -> Dict[str, int]:
        """
        索引文档内部区块作为证据（从JSON文件读取并同步到数据库）

        委托给 EvidenceIndexer 处理

        Args:
            db: 数据库会话（必需）
            metadata_json_path: 元数据JSON文件路径（必需）
            doc_base_path: 文献原文件的基础路径（如果 doc_name 是相对路径）
            analysis_types: 分析类型列表（可选，用于过滤）

        Returns:
            每个 {evidence_type}_{analysis_type} 索引的区块数量统计
        """
        return self.evidence_indexer.index_evidence_chunks(
            db=db,
            metadata_json_path=metadata_json_path,
            doc_base_path=doc_base_path,
            analysis_types=analysis_types
        )

    def retrieve_evidence_chunks(
        self,
        doc_results: List[Dict[str, Any]],
        query: str,
        db: Optional[Session] = None,
        top_k_sentences: int = 20,
        result_filter_threshold: float = 0.6,
        sparse_retrieval_method: Optional[str] = None
    ) -> Dict[str, List[Dict[str, Any]]]:
        """
        检索文档内的具体证据区块（从数据库读取）

        在完成文档召回后，根据每个文档的DOI，在向量库中进行where限制范围搜索，
        检索出每个证据文档对应的具体证据

        Args:
            doc_results: 文档召回结果列表，每个结果包含 doi、analysis_type、doc_title 等信息
            query: 原始查询问题（必需，用于检索证据区块）
            db: 数据库会话（可选，如果doc_results中没有DOI信息时从数据库读取）
            top_k_sentences: 每个文献从向量库检索的候选区块数量（默认20），用于控制召回数量
                            在批次查询时，会根据批次中的DOI数量自动放大
            result_filter_threshold: 混合检索后结果过滤的阈值（默认0.6），用于过滤最终返回的结果
            sparse_retrieval_method: 稀疏检索方法（"bm25" 或 "splade"），如果为 None 则使用配置中的默认值

        Returns:
            字典，键为DOI，值为该文档的证据区块列表
            格式: {doi: [evidence_chunk1, evidence_chunk2, ...]}
        """
        logger.info(f"开始检索文档内证据区块，文档数: {len(doc_results)}")

        # 构建DOI到analysis_type和doc_title的映射
        doi_to_info = {}
        target_dois_missing_info = set()
        
        for result in doc_results:
            doi = normalize_doi(result.get('doi', ''))
            analysis_type = result.get('analysis_type', '')
            if isinstance(analysis_type, str):
                analysis_type = analysis_type.strip()
            doc_title = result.get('doc_title', '')
            if doi:
                if analysis_type:
                    if doi not in doi_to_info:
                        doi_to_info[doi] = {
                            'analysis_types': [],
                            'doc_title': doc_title
                        }
                    if analysis_type not in doi_to_info[doi]['analysis_types']:
                        doi_to_info[doi]['analysis_types'].append(analysis_type)
                else:
                    target_dois_missing_info.add(doi)

        # 如果有目标DOI缺失analysis_type信息，或者完全没有传入有效的doc_results，尝试从数据库读取
        if target_dois_missing_info and db:
            normalized_target_dois = normalize_dois(target_dois_missing_info)
            logger.info(f"从数据库读取特定DOI的元数据信息: {normalized_target_dois[:5]}")
            try:
                from app.models.rag_data import ArticlesMetadata
                
                # 直接按照 DOI 查询，不限制 doc_type (允许 Reliable research, Guideline 等)
                articles = db.query(ArticlesMetadata).filter(
                    ArticlesMetadata.doi.in_(normalized_target_dois)
                ).all()

                for article in articles:
                    doi = normalize_doi(article.doi)
                    # 处理可能存在也可能不存在的枚举类型
                    analysis_type = article.analysis_type.value if hasattr(article.analysis_type, 'value') else article.analysis_type
                    doc_title = article.title
                    
                    if doi and analysis_type:
                        if doi not in doi_to_info:
                            doi_to_info[doi] = {
                                'analysis_types': [],
                                'doc_title': doc_title
                            }
                        if analysis_type not in doi_to_info[doi]['analysis_types']:
                            doi_to_info[doi]['analysis_types'].append(analysis_type)
            except Exception as e:
                logger.error(f"从数据库读取DOI信息失败: {e}")

        # 如果 target_dois_missing_info 为空且没有 doc_results，意味着没有传入检索任务
        elif not doc_results and db:
            logger.info("未传入具体 DOI 且 target_dois_missing_info 为空，尝试全量读取(不推荐)")
            # 兼容老逻辑，兜底获取所有 Reliable research
            try:
                from app.services.RAG_services.rag_data_service import get_articles_for_indexing, convert_article_to_dict
                from app.models.rag_data import AnalysisType as AnalysisTypeEnum

                articles = get_articles_for_indexing(
                    db=db,
                    doc_type="Reliable research",
                    analysis_types=[AnalysisTypeEnum.PICO, AnalysisTypeEnum.PI_Co, AnalysisTypeEnum.PCC]
                )
                metadata_list = [convert_article_to_dict(article) for article in articles]

                for metadata in metadata_list:
                    doi = normalize_doi(metadata.get("Digital Object Identifier", ""))
                    analysis_type = metadata.get("analysis_type", "")
                    doc_title = metadata.get("Title", "")
                    
                    if doi and analysis_type and analysis_type in ["PICO", "PI-Co", "PCC"]:
                        if doi not in doi_to_info:
                            doi_to_info[doi] = {
                                'analysis_types': [],
                                'doc_title': doc_title
                            }
                        if analysis_type not in doi_to_info[doi]['analysis_types']:
                            doi_to_info[doi]['analysis_types'].append(analysis_type)
            except Exception as e:
                logger.error(f"全量读取DOI信息失败: {e}")

        if not doi_to_info:
            logger.warning("无法获取DOI信息，无法进行文档内证据检索")
            return {}

        # 优化：按analysis_type分组，批量查询所有DOI的区块
        # 收集所有需要查询的DOI列表
        all_dois = normalize_dois(doi_to_info.keys())
        if not all_dois:
            logger.warning("没有需要查询的DOI")
            return {}

        # 确定查询文本：必须传入query
        if not query or not query.strip():
            logger.warning("retrieve_evidence_chunks 必须传入 query 参数，无法进行证据区块检索")
            return {}

        # 按analysis_type分组，批量查询
        # 优化：使用分批查询策略，确保每个DOI都有足够的配额，避免结果被截断
        evidence_chunks_by_doi = {doi: [] for doi in all_dois}  # 初始化所有DOI的空列表

        # 收集所有analysis_type
        all_analysis_types = set()
        for info in doi_to_info.values():
            all_analysis_types.update(info['analysis_types'])

        # 分批查询的批次大小（每批查询10个DOI）
        BATCH_SIZE = 10  # 每批查询10个DOI
        # top_k_sentences 是每个文献的配额，在批次查询时需要根据批次大小放大
        RESULTS_PER_DOI = top_k_sentences  # 每个DOI分配的配额（从参数传入，默认20）
        BUFFER_SIZE = 50  # 额外50个作为缓冲

        # 收集所有检索任务
        retrieval_tasks = []
        available_collections = self.vector_store.get_all_collections()

        for analysis_type in all_analysis_types:
            # 构建向量库名称：evidence_{analysis_type}
            collection_name = f"evidence_{analysis_type}"

            # 检查向量库是否存在
            if collection_name not in available_collections:
                logger.debug(f"向量库 {collection_name} 不存在，跳过")
                continue

            # 收集该analysis_type下需要查询的DOI
            dois_for_this_type = [
                doi for doi, info in doi_to_info.items()
                if analysis_type in info['analysis_types']
            ]

            if not dois_for_this_type:
                continue

            # 分批查询：将DOI列表分成小批次，每批单独查询
            num_batches = (len(dois_for_this_type) + BATCH_SIZE - 1) // BATCH_SIZE

            for batch_idx in range(num_batches):
                start_idx = batch_idx * BATCH_SIZE
                end_idx = min(start_idx + BATCH_SIZE, len(dois_for_this_type))
                dois_batch = dois_for_this_type[start_idx:end_idx]

                # 构建检索任务
                task = {
                    'analysis_type': analysis_type,
                    'collection_name': collection_name,
                    'batch_idx': batch_idx,
                    'num_batches': num_batches,
                    'dois_batch': dois_batch,
                    'query': query,
                    'results_per_doi': RESULTS_PER_DOI,
                    'buffer_size': BUFFER_SIZE,
                    'result_filter_threshold': result_filter_threshold,
                    'sparse_retrieval_method': sparse_retrieval_method
                }
                retrieval_tasks.append(task)

        # 并行执行检索任务
        if self.config.enable_parallel_retrieval and len(retrieval_tasks) > 1:
            # 使用并行检索
            max_workers = min(self.config.max_retrieval_workers, len(retrieval_tasks))
            logger.info(f"使用并行检索，任务数: {len(retrieval_tasks)}, 并发数: {max_workers}")

            future_to_task = {
                shared_executor.submit(
                    self._retrieve_single_batch,
                    task,
                    max_workers=self.config.max_retrieval_workers
                ): task
                for task in retrieval_tasks
            }

            completed_count = 0
            for future in as_completed(future_to_task):
                task = future_to_task[future]
                completed_count += 1
                try:
                    batch_results = future.result()
                    if batch_results:
                        # 为每个结果添加 analysis_type 信息，并按DOI分组
                        for result in batch_results:
                            result['analysis_type'] = task['analysis_type']
                            result_doi = normalize_doi(result.get('doi', ''))
                            result['doi'] = result_doi
                            if result_doi in evidence_chunks_by_doi:
                                evidence_chunks_by_doi[result_doi].append(result)

                        logger.info(
                            f"批量查询 ({task['analysis_type']}, 批次 {task['batch_idx']+1}/{task['num_batches']}): "
                            f"检索到 {len(batch_results)} 个区块（已过滤，阈值 >= {result_filter_threshold}），"
                            f"涉及 {len(task['dois_batch'])} 个DOI [{completed_count}/{len(retrieval_tasks)}]"
                        )
                except Exception as e:
                    logger.error(
                        f"批量查询 ({task['analysis_type']}, 批次 {task['batch_idx']+1}/{task['num_batches']}) "
                        f"的证据区块失败: {e}",
                        exc_info=True
                    )
                    # 继续处理其他任务，不中断整个流程
                    continue
        else:
            # 串行检索（兼容模式或任务数较少时）
            if not self.config.enable_parallel_retrieval:
                logger.info("并行检索已禁用，使用串行检索")
            else:
                logger.info(f"任务数较少({len(retrieval_tasks)})，使用串行检索")

            for task in retrieval_tasks:
                try:
                    batch_results = self._retrieve_single_batch(task)
                    if batch_results:
                        # 为每个结果添加 analysis_type 信息，并按DOI分组
                        for result in batch_results:
                            result['analysis_type'] = task['analysis_type']
                            result_doi = normalize_doi(result.get('doi', ''))
                            result['doi'] = result_doi
                            if result_doi in evidence_chunks_by_doi:
                                evidence_chunks_by_doi[result_doi].append(result)

                        logger.info(
                            f"批量查询 ({task['analysis_type']}, 批次 {task['batch_idx']+1}/{task['num_batches']}): "
                            f"检索到 {len(batch_results)} 个区块（已过滤，阈值 >= {result_filter_threshold}），"
                            f"涉及 {len(task['dois_batch'])} 个DOI"
                        )
                except Exception as e:
                    logger.error(
                        f"批量查询 ({task['analysis_type']}, 批次 {task['batch_idx']+1}/{task['num_batches']}) "
                        f"的证据区块失败: {e}",
                        exc_info=True
                    )
                    continue

        # 对每个DOI的结果按分数排序
        for doi in all_dois:
            chunks = evidence_chunks_by_doi[doi]
            if chunks:
                chunks.sort(key=lambda x: x.get('score', 0.0), reverse=True)
                logger.info(f"DOI {doi}: 找到 {len(chunks)} 个证据区块")

        logger.info(f"文档内证据检索完成，共 {len([doi for doi, chunks in evidence_chunks_by_doi.items() if chunks])} 个文档有证据区块")
        return evidence_chunks_by_doi

    def _retrieve_single_batch(self, task: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        单个批次的检索任务（用于并行执行）

        Args:
            task: 检索任务字典，包含：
                - analysis_type: 分析类型
                - collection_name: 集合名称
                - batch_idx: 批次索引
                - num_batches: 总批次数
                - dois_batch: 当前批次的DOI列表
                - query: 查询文本
                - results_per_doi: 每个DOI的配额
                - buffer_size: 缓冲大小
                - result_filter_threshold: 结果过滤阈值
                - sparse_retrieval_method: 稀疏检索方法

        Returns:
            检索结果列表
        """
        analysis_type = task['analysis_type']
        collection_name = task['collection_name']
        batch_idx = task['batch_idx']
        num_batches = task['num_batches']
        dois_batch = task['dois_batch']
        query = task['query']
        RESULTS_PER_DOI = task['results_per_doi']
        BUFFER_SIZE = task['buffer_size']
        result_filter_threshold = task['result_filter_threshold']
        sparse_retrieval_method = task['sparse_retrieval_method']

        # 使用ChromaDB的$in操作符批量查询当前批次的DOI
        if len(dois_batch) == 1:
            where_condition = {"doi": dois_batch[0]}
        else:
            where_condition = {"doi": {"$in": dois_batch}}

        # 根据批次大小计算总的 top_k_sentences
        batch_top_k_sentences = len(dois_batch) * RESULTS_PER_DOI + BUFFER_SIZE

        # 注意：当向量库很大时，需要减小 top_k_sentences 以避免 HNSW 索引错误
        # 从计算出的批次配额开始，逐步减小尝试
        sentence_k_values = [batch_top_k_sentences, batch_top_k_sentences // 2, batch_top_k_sentences // 3, 50, 30, 20, 10, 5]
        results = []

        for sentence_k in sentence_k_values:
            try:
                # 调用 retrieve，传入 result_filter_threshold 用于混合检索后的过滤
                results = self.retriever.retrieve(
                    query=query,
                    doc_types=[collection_name],
                    top_k_sentences=sentence_k,
                    where=where_condition,
                    result_filter_threshold=result_filter_threshold,
                    sparse_retrieval_method=sparse_retrieval_method
                )
                # 如果成功，跳出循环
                break
            except Exception as inner_e:
                error_msg = str(inner_e)
                # 检查是否是 HNSW 索引相关的错误
                if "contigious" in error_msg.lower() or "ef or M is too small" in error_msg.lower():
                    # 如果是 HNSW 错误，尝试更小的 k 值
                    if sentence_k == sentence_k_values[-1]:
                        # 如果已经是最小的 k 值，记录警告并抛出异常
                        logger.warning(
                            f"批量查询 ({analysis_type}, 批次 {batch_idx+1}/{num_batches}): HNSW索引错误，"
                            f"即使使用最小k值({sentence_k})仍失败: {inner_e}"
                        )
                        raise inner_e
                    else:
                        # 尝试下一个更小的 k 值
                        logger.debug(
                            f"批量查询 ({analysis_type}, 批次 {batch_idx+1}/{num_batches}): top_k_sentences={sentence_k} 时HNSW错误，"
                            f"尝试更小的k值"
                        )
                        continue
                else:
                    # 如果是其他错误，直接抛出
                    raise inner_e

        return results

    def _retrieve_single_collection(
        self,
        task: Dict[str, Any],
        db: Optional[Session] = None
    ) -> Optional[Dict[str, Any]]:
        """
        单个collection的检索任务（用于并行执行）

        执行检索和publication_types查询，但不进行筛选和RCT判断
        这些后处理在主流程中统一进行

        Args:
            task: 检索任务字典
            db: 数据库会话（可选）。如果为None，会为当前线程创建独立的会话

        Returns:
            包含检索结果和任务信息的字典，格式：
            {
                'results': List[Dict],  # 检索结果
                'original_retrieved_results': List[Dict],  # 原始检索结果（深拷贝）
                'task': Dict  # 任务信息
            }
        """
        search_type = task['search_type']
        analysis_type = task['analysis_type']
        collection_name = task['collection_name']
        query = task['query']
        expanded_query = task['expanded_query']
        where = task.get('where')
        retrieve_count = task['retrieve_count']
        result_filter_threshold = task['result_filter_threshold']
        sparse_retrieval_method = task['sparse_retrieval_method']
        retrieval_strategy = task['retrieval_strategy']
        pi_similarity_threshold = task.get('pi_similarity_threshold')
        other_similarity_threshold = task.get('other_similarity_threshold')

        # 如果db为None，为当前线程创建独立的数据库会话（用于并行执行）
        # 重要：SQLAlchemy Session不是线程安全的，并发时必须为每个线程创建独立的Session
        thread_local_db = None
        if db is None:
            try:
                from app.db.base import SessionLocal
                thread_local_db = SessionLocal()
                logger.debug(f"为线程创建独立的数据库会话（collection: {collection_name}）")
            except Exception as e:
                logger.warning(f"无法创建线程本地数据库会话: {e}，document_extractor将回退到文件缓存")
                thread_local_db = None

        # 使用传入的db或线程本地db
        db_to_use = db if db is not None else thread_local_db

        # rerank_parallel 且并行路径（db 为 None）：从池中取独立 reranker，使多路真正并行 rerank
        reranker_override = None
        if task.get("rerank_parallel") and db is None and getattr(self, "reranker", None) is not None:
            reranker_override = self._get_reranker_from_pool()
            if reranker_override is not None:
                logger.debug(f"使用池内 reranker 进行并行 rerank（{collection_name}）")

        try:
            # 在并发模式下，每个 {search_type}_{analysis_type} 执行完整的检索流程：
            # 1. 问题扩展（rewrite / extraction）- 如果未提供expanded_query，则在此执行
            # 2. 多路召回（P/I/C/Co）- 使用并发版本
            # 3. 合并召回结果
            
            # 如果 expanded_query 为空或与 query 相同，需要重新扩展
            if not expanded_query or expanded_query == query:
                logger.debug(f"在并发单元内执行问题扩展（{collection_name}）")
                expanded_query = self.expand_query_for_analysis_type(query, analysis_type, db=db_to_use)
                if isinstance(expanded_query, dict):
                    expanded_query = expanded_query.get("expanded_query", query)
                elif not isinstance(expanded_query, str):
                    expanded_query = query
            
            # 使用策略模式选择检索策略
            strategy = self._get_retrieval_strategy(retrieval_strategy)

            # 构建策略参数
            strategy_kwargs = {
                'query': query,
                'expanded_query': expanded_query,
                'analysis_type': analysis_type,
                'collection_name': collection_name,
                'where': where,
                'db': db_to_use,  # 使用传入的db或线程本地db
                'top_k_sentences': retrieve_count,
                'result_filter_threshold': result_filter_threshold,
                'sparse_retrieval_method': sparse_retrieval_method,
            }
            # 透传 rerank 开关（由 API 请求控制），让策略层决定是否执行 rerank
            if 'disable_rerank' in task:
                strategy_kwargs['disable_rerank'] = bool(task.get('disable_rerank', False))
            # 透传 rerank_top_k：只对前 N 条候选打分，可减少多集合并行时串行 rerank 的总耗时
            if getattr(self.config, "rerank_top_k", None):
                strategy_kwargs['rerank_top_k'] = int(self.config.rerank_top_k)
            if reranker_override is not None:
                strategy_kwargs['reranker_override'] = reranker_override

            # 如果是增强严格拆解多路召回策略，添加额外的阈值参数
            if retrieval_strategy == 'enhanced_strict_multi_path':
                strategy_kwargs['pi_similarity_threshold'] = pi_similarity_threshold
                strategy_kwargs['other_similarity_threshold'] = other_similarity_threshold

            # 执行检索
            # 重要：只有在启用并行检索时，才允许 multi_path 使用并发多路召回（避免串行模式下仍走并发管理）
            use_parallel = bool(getattr(self.config, "enable_parallel_retrieval", False))
            if use_parallel and retrieval_strategy == 'multi_path' and hasattr(strategy, 'retrieve_parallel'):
                logger.debug(f"使用并发多路召回（{collection_name}）")
                results = strategy.retrieve_parallel(**strategy_kwargs)
            else:
                results = strategy.retrieve(**strategy_kwargs)

            # 为每个结果添加 analysis_type 信息
            for result in results:
                result['analysis_type'] = analysis_type

            # 注意：publication_types查询在主流程中统一进行，避免线程安全问题
            # 这里只返回检索结果，不查询publication_types

            # 保存原始检索结果（深拷贝，用于后续补充非RCT文献）
            original_retrieved_results = [r.copy() for r in results]

            return {
                'results': results,
                'original_retrieved_results': original_retrieved_results,
                'task': task
            }

        except Exception as e:
            logger.error(f"检索 {collection_name} 失败: {e}", exc_info=True)
            raise
        finally:
            if reranker_override is not None:
                self._return_reranker_to_pool(reranker_override)
            # 如果创建了线程本地db，确保关闭它
            # 重要：每个线程必须关闭自己创建的Session，避免连接泄漏
            if thread_local_db is not None:
                try:
                    thread_local_db.close()
                    logger.debug(f"已关闭线程本地数据库会话（collection: {collection_name}）")
                except Exception as e:
                    logger.warning(f"关闭线程本地数据库会话失败: {e}")

    def _retrieve_docs_stage1_parallel(
        self,
        retrieval_tasks: List[Dict[str, Any]],
    ) -> Dict[str, Dict[str, Any]]:
        """
        阶段1：并发执行 {search_type}_{analysis_type} 文献级检索任务。

        重要约束：
        - 并发模式下 **绝不能共享 SQLAlchemy Session**，因此这里不会接收/传递 db，
          每个线程由 `_retrieve_single_collection` 内部自行创建/关闭线程本地 Session。
        - 该函数只负责“任务调度 + 收集结果”，不做后续统一过滤/DB 批量查询等。
        """
        collection_results: Dict[str, Dict[str, Any]] = {}
        if not retrieval_tasks:
            return collection_results

        max_workers = min(self.config.max_retrieval_workers, len(retrieval_tasks))
        logger.info(
            f"使用并行检索，任务数: {len(retrieval_tasks)}, 并发数: {max_workers}。"
            f"将对以下集合并行检索: {[task['collection_name'] for task in retrieval_tasks]}"
        )

        # 并发模式下显式传递 db=None，避免共享 Session
        db_for_parallel = None

        future_to_task = {
            shared_executor.submit(
                self._retrieve_single_collection,
                task,
                db_for_parallel,
                max_workers=self.config.max_retrieval_workers,
            ): task
            for task in retrieval_tasks
        }

        completed_count = 0
        for future in as_completed(future_to_task):
            task = future_to_task[future]
            completed_count += 1
            try:
                result_data = future.result()
                if result_data:
                    collection_results[task["collection_name"]] = result_data
                    logger.info(
                        f"检索完成 ({task['collection_name']}): "
                        f"检索到 {len(result_data.get('results', []))} 个结果 "
                        f"[{completed_count}/{len(retrieval_tasks)}]"
                    )
            except Exception as e:
                logger.error(f"检索 {task['collection_name']} 失败: {e}", exc_info=True)
                # 继续处理其他任务，不中断整个流程
                continue

        return collection_results

    def _retrieve_docs_stage1_serial(
        self,
        retrieval_tasks: List[Dict[str, Any]],
        db: Optional[Session],
    ) -> Dict[str, Dict[str, Any]]:
        """
        阶段1：串行执行 {search_type}_{analysis_type} 文献级检索任务。

        说明：
        - 串行模式下不进行任何线程池/semaphore 等并发管理。
        - 若上层传入 db，则按原逻辑透传给 `_retrieve_single_collection` 使用。
        """
        collection_results: Dict[str, Dict[str, Any]] = {}
        if not retrieval_tasks:
            return collection_results

        logger.info(f"使用串行检索，任务数: {len(retrieval_tasks)}")
        for task in retrieval_tasks:
            try:
                result_data = self._retrieve_single_collection(task, db)
                if result_data:
                    collection_results[task["collection_name"]] = result_data
                    logger.info(
                        f"检索完成 ({task['collection_name']}): "
                        f"检索到 {len(result_data.get('results', []))} 个结果"
                    )
            except Exception as e:
                logger.error(f"检索 {task['collection_name']} 失败: {e}", exc_info=True)
                continue

        return collection_results

    def retrieve_evidence_docs(
        self,
        query: str,
        analysis_types: Optional[List[str]] = None,
        search_types: Optional[List[str]] = None,
        where: Optional[Dict[str, Any]] = None,
        evidence_type: Optional[str] = None,  # 已废弃，使用 search_types 替代
        retrieval_strategy: str = "multi_path",
        pi_similarity_threshold: float = 0.5,
        other_similarity_threshold: float = 0.6,
        top_k_sentences: int = 200,
        result_filter_threshold: Optional[float] = None,
        sparse_retrieval_method: Optional[str] = None,
        disable_rerank: bool = False,
        rerank_parallel: bool = False,
        db: Optional[Session] = None,
        adjust_retrieve_count_by_search_type: bool = True,
        apply_search_type_result_rules: bool = True,
        apply_rct_postprocess: bool = True,
    ) -> List[Dict[str, Any]]:
        """
        检索证据文档

        使用策略模式选择不同的检索算法

        处理顺序：
        ==========
        1. 参数验证和初始化
           - 设置默认的 analysis_types (PICO, PI-Co, PCC)
           - 处理 search_types（替代已废弃的 evidence_type）
           - 验证检索策略名称
           - 判断是否使用 matched_count 逻辑（多路召回策略）

        2. 初始化配置和缓存
           - 初始化结果列表 all_results
           - 获取所有可用的向量库集合
           - 定义 search_type 的检索配置（research/summary/guideline 的数量控制规则）

        3. 预先扩展查询和抽取PICO（按 analysis_type 缓存）
           - 为每种 analysis_type 执行问题扩展并缓存 expanded_query_cache
           - 获取并缓存PICO抽取结果 pico_extraction_cache
           - 避免在循环中重复计算

        4. 对每个 search_type 和 analysis_type 的组合进行检索（双重循环）
           4.1 构建向量库名称：{search_type}_{analysis_type}
           4.2 检查向量库是否存在，不存在则跳过
           4.3 选择检索策略（direct/multi_path/enhanced_strict_multi_path）
           4.4 确定检索数量（根据 search_type 配置和 top_k_sentences）
           4.5 执行检索：调用策略的 retrieve 方法（混合检索：向量+稀疏）
           4.6 为每个结果添加 analysis_type 信息
           4.7 批量查询 publication_types（从数据库，检索后、筛选前）
           4.8 根据 search_type 规则筛选结果：
               - guideline: 只取最多3个，且需要score>0.8
               - research: 取前15个，如果后5个score<0.5则取10个，如果20个最低的score都>0.6则取20个
               - summary: 只取5个，如果后2个score<0.5则取3个，如果7个最低的score都>0.6则取7个
           4.9 RCT判断和matched_count调整（仅多路召回策略）：
               - 检查 publication_types 是否包含 "Randomized Controlled Trial"
               - 如果是RCT且score>0.6，将 matched_count 乘以2
               - 限制RCT不超过60%，但如果非RCT不足40%则允许超过
           4.10 将结果添加到 all_results

        5. 全局排序（合并所有 search_type 和 analysis_type 的结果后）
           - 多路召回策略：按 matched_count 降序 → priority 降序 → score 降序
           - 直接检索策略：只按 score 降序
           - 其他策略：按 priority 降序 → score 降序

        6. 后处理
           - 提取文档抽取结果到 PICO_extraction 字段（从 _doc_extraction）
           - 添加查询元数据到返回结果中（query、expanded_queries、pico_extractions）
           - 清理临时字段

        Args:
            query: 查询问题
            analysis_types: 要检索的 analysis_type 列表，None 表示检索所有类型
            where: 元数据过滤条件（可选），例如 {"doi": "10.1001/jama.2010.884"}
                   支持 ChromaDB 的 where 查询语法，可用于限定搜索范围
            evidence_type: 证据类型（"doc" 或 "evidence"），用于确定检索的向量库，默认为 "doc"
            retrieval_strategy: 检索策略名称（默认 "direct"）
                               - "direct": 直接检索
                               - "multi_path": 多路召回
                               - "enhanced_strict_multi_path": 增强严格拆解多路召回
            pi_similarity_threshold: P+I合并匹配的相似度阈值（用于增强严格拆解多路召回，默认0.5）
            other_similarity_threshold: 其他字段的相似度阈值（用于增强严格拆解多路召回，默认0.6）
            top_k_sentences: 从向量库检索的候选区块数量（默认200），用于控制召回数量
            result_filter_threshold: 混合检索后结果过滤的阈值（可选），如果为None则使用config.score_threshold
            sparse_retrieval_method: 稀疏检索方法（"bm25" 或 "splade"），如果为 None 则使用配置中的默认值
            db: 数据库会话（可选），如果提供则优先使用数据库存储抽取结果

        Returns:
            检索结果列表（已通过 result_filter_threshold 过滤）。
            注意：默认会应用 search_type 规则筛选与 RCT 后处理；如需“评估模式”返回给定参数下的全部结果，
            请使用 retrieve_evidence_docs_evaluate 或将 apply_* / adjust_* 参数设为 False。
        """
        if analysis_types is None:
            analysis_types = ["PICO", "PI-Co", "PCC"]

        # 处理 search_types（替代 evidence_type）
        if search_types is None:
            if evidence_type:
                # 向后兼容：使用 evidence_type
                logger.warning("使用已废弃的 evidence_type 参数，建议使用 search_types")
                search_types = [evidence_type]
            else:
                # 默认使用 "doc"
                search_types = ["doc"]

        # 验证策略名称
        if retrieval_strategy not in STRATEGY_MAP:
            logger.warning(f"未知的检索策略: {retrieval_strategy}，使用默认策略 'direct'")
            retrieval_strategy = "direct"

        # 判断是否使用多路召回策略（需要 matched_count 逻辑）
        use_matched_count_logic = retrieval_strategy in ["multi_path", "enhanced_strict_multi_path"]

        logger.info(f"开始检索证据，查询: {query}")
        logger.info(f"检索类型: {search_types}_{analysis_types}")
        logger.info(f"检索策略: {retrieval_strategy}")
        logger.info(f"使用 matched_count 逻辑: {use_matched_count_logic}")

        all_results = []

        # 获取所有可用的向量库集合
        available_collections = self.vector_store.get_all_collections()

        # RCT判断和matched_count调整的配置（仅适用于research类型）超过上限的除非分数达到0.8
        rct_config = {
            "max_ratio": 0.4,  # RCT上限比例（20%）
            "min_non_rct_ratio": 0.8,  # 至少保留的非RCT比例（80%）
            "high_score_threshold": 0.7,  # 超过上限时，分数达到此阈值仍可保留
            "conditions": [
                {
                    "score_threshold": 0.7,  # score阈值
                    "matched_count": 1,  # matched_count条件
                    "multiply_factor": 2  # matched_count乘以的倍数
                },
                {
                    "score_threshold": 0.6,  # score阈值
                    "matched_count": 2,  # matched_count条件
                    "multiply_factor": 2  # matched_count乘以的倍数
                }
            ]
        }

        # 定义每个 search_type 的检索配置（用于控制每个analysis_type的结果数量）
        search_type_configs = {
            "research": {
                "default_count": 30,
                "fallback_count": 25,  # 如果后5个score<0.5则取10个
                "expand_count": 40,  # 如果20个最低的score都>0.6则取20个
                "check_count": 35,   # 检查20个最低分数
                "fallback_threshold": 0.55,
                "expand_threshold": 0.7
            },
            "summary": {
                "default_count": 5,
                "fallback_count": 3,   # 如果后2个score<0.5则取3个
                "expand_count": 7,     # 如果7个最低的score都>0.6则取7个
                "check_count": 7,      # 检查7个最低分数
                "fallback_threshold": 0.5,
                "expand_threshold": 0.6
            },
            "guideline": {
                "default_count": 3,
                "min_score": 0.8,      # 需要score>0.8才纳入
                "max_count": 3
            }
        }

        # 阶段1：文献级检索准备
        # 预先为每种 analysis_type 执行一次问题扩展并缓存结果
        # 注意：在并发模式下，每个并发单元会独立执行问题扩展（如果缓存未命中）
        # 但为了效率，这里预先批量执行一次，避免并发单元重复查询数据库
        expanded_query_cache = {}
        pico_extraction_cache = {}  # 缓存PICO抽取结果

        for analysis_type in analysis_types:
            logger.info(f"为 {analysis_type} 执行问题扩展...")
            expanded_query = self.expand_query_for_analysis_type(query, analysis_type, db=db)

            # 确保 expanded_query 是字符串（防止返回字典）
            if isinstance(expanded_query, dict):
                expanded_query = expanded_query.get("expanded_query", query)
            elif not isinstance(expanded_query, str):
                logger.warning(f"问题扩展返回了意外的类型: {type(expanded_query)}，使用原始问题")
                expanded_query = query

            expanded_query_cache[analysis_type] = expanded_query

            # 获取PICO抽取结果（批量查询，避免逐个查询）
            if self.enable_query_expansion and self.query_expander:
                extraction_list = self.query_expander.get_extraction_for_analysis_type(query, analysis_type, db=db)
                if extraction_list:
                    pico_extraction_cache[analysis_type] = extraction_list
                else:
                    pico_extraction_cache[analysis_type] = []
            else:
                pico_extraction_cache[analysis_type] = []

            if expanded_query != query:
                logger.info(f"问题已扩展（{analysis_type}）")
                logger.info(f"原始问题: {query}")
                logger.info(f"扩展后问题（完整）: {expanded_query}")
            else:
                logger.debug(f"使用原始问题（{analysis_type}），未进行扩展")

        # 收集所有检索任务
        # 为每个 {search_type}_{analysis_type} 创建一个独立的检索任务
        # 这些任务将在并发模式下并行执行，实现真正的并发检索
        retrieval_tasks = []
        for search_type in search_types:
            search_config = search_type_configs.get(search_type)
            for analysis_type in analysis_types:
                collection_name = f"{search_type}_{analysis_type}"
                if collection_name not in available_collections:
                    logger.debug(f"跳过不存在的集合: {collection_name}")
                    continue

                expanded_query = expanded_query_cache.get(analysis_type, query)

                # 确定需要检索的数量
                if adjust_retrieve_count_by_search_type and search_config:
                    if search_type == "guideline":
                        retrieve_count = max(10, top_k_sentences)
                    elif search_type in ["research", "summary"]:
                        retrieve_count = max(
                            search_config.get("expand_count", 20),
                            search_config.get("check_count", 20),
                            top_k_sentences
                        )
                    else:
                        retrieve_count = top_k_sentences
                else:
                    retrieve_count = top_k_sentences

                task = {
                    'search_type': search_type,
                    'analysis_type': analysis_type,
                    'collection_name': collection_name,
                    'search_config': search_config,
                    'query': query,
                    'expanded_query': expanded_query,
                    'where': where,
                    'retrieve_count': retrieve_count,
                    'result_filter_threshold': result_filter_threshold or self.config.score_threshold,
                    'sparse_retrieval_method': sparse_retrieval_method,
                    'retrieval_strategy': retrieval_strategy,
                    'pi_similarity_threshold': pi_similarity_threshold,
                    'other_similarity_threshold': other_similarity_threshold,
                    'use_matched_count_logic': use_matched_count_logic,
                    'rct_config': rct_config,
                    'disable_rerank': bool(disable_rerank),
                    'rerank_parallel': bool(rerank_parallel),
                }
                retrieval_tasks.append(task)

        # 阶段1：执行 {search_type}_{analysis_type} 检索任务（并发/串行逻辑拆分）
        # 约束：当 enable_parallel_retrieval=False 时，不触发任何线程池/semaphore 等并发管理逻辑
        if self.config.enable_parallel_retrieval and len(retrieval_tasks) > 1:
            collection_results = self._retrieve_docs_stage1_parallel(retrieval_tasks)
        else:
            if not self.config.enable_parallel_retrieval:
                logger.info("并行检索已禁用，使用串行检索")
            else:
                logger.info(f"任务数较少({len(retrieval_tasks)})，使用串行检索")
            collection_results = self._retrieve_docs_stage1_serial(retrieval_tasks, db)

        # 阶段1完成：所有 {search_type}_{analysis_type} 集合的检索已完成
        # 现在统一汇总进行过滤（文献级结果过滤逻辑只执行一次）
        
        # 统一批量查询所有结果的publication_types（避免线程安全问题，批量查询提高效率）
        if db and collection_results:
            try:
                from app.models.rag_data import ArticlesMetadata

                # 收集所有唯一的 DOI
                all_unique_dois = set()
                for result_data in collection_results.values():
                    results = result_data.get('results', [])
                    for result in results:
                        doi = result.get('doi', '')
                        if doi:
                            all_unique_dois.add(doi)

                if all_unique_dois:
                    # 批量查询所有DOI的publication_types
                    articles = db.query(ArticlesMetadata).filter(
                        ArticlesMetadata.doi.in_(list(all_unique_dois))
                    ).all()

                    # 构建 DOI 到 publication_types 的映射
                    doi_to_publication_types = {}
                    for article in articles:
                        doi = article.doi
                        if doi:
                            pub_types = article.publication_types
                            if pub_types:
                                if isinstance(pub_types, list):
                                    doi_to_publication_types[doi] = pub_types
                                elif isinstance(pub_types, str):
                                    try:
                                        doi_to_publication_types[doi] = json.loads(pub_types) if pub_types else []
                                    except:
                                        doi_to_publication_types[doi] = []
                                else:
                                    doi_to_publication_types[doi] = []
                            else:
                                doi_to_publication_types[doi] = []

                    # 将查询到的 publication_types 添加到所有结果中
                    for result_data in collection_results.values():
                        results = result_data.get('results', [])
                        original_retrieved_results = result_data.get('original_retrieved_results', [])

                        for result in results:
                            doi = result.get('doi', '')
                            if doi in doi_to_publication_types:
                                result['publication_types'] = doi_to_publication_types[doi]
                            elif not result.get('publication_types'):
                                # 如果数据库中没有，且结果中也没有，则尝试从 metadata 中提取
                                publication_types_raw = result.get('metadata', {}).get('publication_types')
                                if publication_types_raw:
                                    if isinstance(publication_types_raw, str):
                                        try:
                                            result['publication_types'] = json.loads(publication_types_raw)
                                        except:
                                            result['publication_types'] = []
                                    else:
                                        result['publication_types'] = publication_types_raw
                                else:
                                    result['publication_types'] = []

                        # 同样更新original_retrieved_results
                        for result in original_retrieved_results:
                            doi = result.get('doi', '')
                            if doi in doi_to_publication_types:
                                result['publication_types'] = doi_to_publication_types[doi]
                            elif not result.get('publication_types'):
                                publication_types_raw = result.get('metadata', {}).get('publication_types')
                                if publication_types_raw:
                                    if isinstance(publication_types_raw, str):
                                        try:
                                            result['publication_types'] = json.loads(publication_types_raw)
                                        except:
                                            result['publication_types'] = []
                                    else:
                                        result['publication_types'] = publication_types_raw
                                else:
                                    result['publication_types'] = []

                    logger.info(f"统一批量查询到 {len(doi_to_publication_types)} 个文档的 publication_types")
            except Exception as e:
                logger.warning(f"统一批量查询 publication_types 失败: {e}")

        # 处理所有collection的结果（筛选、RCT判断、排序等）
        for collection_name, result_data in collection_results.items():
            task = result_data['task']
            results = result_data['results']
            original_retrieved_results = result_data.get('original_retrieved_results', results.copy())
            search_type = task['search_type']
            analysis_type = task['analysis_type']
            search_config = task['search_config']
            use_matched_count_logic = task['use_matched_count_logic']
            rct_config = task['rct_config']

            try:
                # 保存原始检索结果（在筛选之前，用于后续补充非RCT文献）
                # 注意：此时results已经包含了publication_types信息
                if not original_retrieved_results:
                    original_retrieved_results = [r.copy() for r in results]

                # 根据 search_type 的规则筛选结果（如果提供了 search_config）
                if apply_search_type_result_rules:
                    if search_config and search_type == "guideline":
                        # guideline: 只取最多3个，且需要score>0.8
                        filtered_results = [
                            r for r in results
                            if r.get('score', 0.0) > search_config.get("min_score", 0.8)
                        ][:search_config.get("max_count", 3)]
                        results = filtered_results
                        logger.info(f"{collection_name}: guideline筛选后保留 {len(results)} 个结果（score>0.8）")

                    elif search_config and search_type == "research":
                        # research: 根据配置动态决定数量
                        check_count = search_config.get("check_count", 35)
                        expand_count = search_config.get("expand_count", 40)
                        expand_threshold = search_config.get("expand_threshold", 0.6)
                        default_count = search_config.get("default_count", 30)
                        fallback_count = search_config.get("fallback_count", 20)
                        fallback_threshold = search_config.get("fallback_threshold", 0.5)
                        # 检查后N个的数量（用于fallback判断）
                        check_fallback_count = default_count - fallback_count  # 例如：30 - 20 = 10，检查后10个

                        if len(results) >= check_count:
                            # 检查后check_count个的最低分数
                            last_check_scores = [r.get('score', 0.0) for r in results[-check_count:]]
                            min_last_check = min(last_check_scores) if last_check_scores else 0.0
                            if min_last_check > expand_threshold:
                                # 如果check_count个最低的score都>expand_threshold，取expand_count个
                                results = results[:expand_count]
                                logger.info(f"{collection_name}: research扩展取 {len(results)} 个（最低{check_count}个score都>{expand_threshold}）")
                            else:
                                # 检查后check_fallback_count个的分数
                                if len(results) >= default_count:
                                    last_fallback_scores = [r.get('score', 0.0) for r in results[default_count-check_fallback_count:default_count]]
                                    min_last_fallback = min(last_fallback_scores) if last_fallback_scores else 0.0
                                    if min_last_fallback < fallback_threshold:
                                        # 如果后check_fallback_count个score<fallback_threshold，取fallback_count个
                                        results = results[:fallback_count]
                                        logger.info(f"{collection_name}: research回退取 {len(results)} 个（后{check_fallback_count}个score<{fallback_threshold}）")
                                    else:
                                        # 取default_count个
                                        results = results[:default_count]
                                        logger.info(f"{collection_name}: research默认取 {len(results)} 个")
                                else:
                                    # 结果不足default_count个，全部保留
                                    logger.info(f"{collection_name}: research结果不足{default_count}个，保留全部 {len(results)} 个")
                        else:
                            # 结果不足check_count个，按默认逻辑处理
                            if len(results) >= default_count:
                                last_fallback_scores = [r.get('score', 0.0) for r in results[default_count-check_fallback_count:default_count]]
                                min_last_fallback = min(last_fallback_scores) if last_fallback_scores else 0.0
                                if min_last_fallback < fallback_threshold:
                                    results = results[:fallback_count]
                                    logger.info(f"{collection_name}: research回退取 {len(results)} 个（后{check_fallback_count}个score<{fallback_threshold}）")
                                else:
                                    results = results[:default_count]
                                    logger.info(f"{collection_name}: research默认取 {len(results)} 个")
                            else:
                                logger.info(f"{collection_name}: research结果不足{default_count}个，保留全部 {len(results)} 个")

                    elif search_config and search_type == "summary":
                        # summary: 根据配置动态决定数量
                        check_count = search_config.get("check_count", 15)
                        expand_count = search_config.get("expand_count", 15)
                        expand_threshold = search_config.get("expand_threshold", 0.6)
                        default_count = search_config.get("default_count", 10)
                        fallback_count = search_config.get("fallback_count", 5)
                        fallback_threshold = search_config.get("fallback_threshold", 0.5)
                        # 检查后N个的数量（用于fallback判断）
                        check_fallback_count = default_count - fallback_count  # 例如：10 - 5 = 5，检查后5个

                        if len(results) >= check_count:
                            # 检查后check_count个的最低分数
                            last_check_scores = [r.get('score', 0.0) for r in results[-check_count:]]
                            min_last_check = min(last_check_scores) if last_check_scores else 0.0
                            if min_last_check > expand_threshold:
                                # 如果check_count个最低的score都>expand_threshold，取expand_count个
                                results = results[:expand_count]
                                logger.info(f"{collection_name}: summary扩展取 {len(results)} 个（最低{check_count}个score都>{expand_threshold}）")
                            else:
                                # 检查后check_fallback_count个的分数
                                if len(results) >= default_count:
                                    last_fallback_scores = [r.get('score', 0.0) for r in results[default_count-check_fallback_count:default_count]]
                                    min_last_fallback = min(last_fallback_scores) if last_fallback_scores else 0.0
                                    if min_last_fallback < fallback_threshold:
                                        # 如果后check_fallback_count个score<fallback_threshold，取fallback_count个
                                        results = results[:fallback_count]
                                        logger.info(f"{collection_name}: summary回退取 {len(results)} 个（后{check_fallback_count}个score<{fallback_threshold}）")
                                    else:
                                        # 取default_count个
                                        results = results[:default_count]
                                        logger.info(f"{collection_name}: summary默认取 {len(results)} 个")
                                else:
                                    # 结果不足default_count个，全部保留
                                    logger.info(f"{collection_name}: summary结果不足{default_count}个，保留全部 {len(results)} 个")
                        else:
                            # 结果不足check_count个，按默认逻辑处理
                            if len(results) >= default_count:
                                last_fallback_scores = [r.get('score', 0.0) for r in results[default_count-check_fallback_count:default_count]]
                                min_last_fallback = min(last_fallback_scores) if last_fallback_scores else 0.0
                                if min_last_fallback < fallback_threshold:
                                    results = results[:fallback_count]
                                    logger.info(f"{collection_name}: summary回退取 {len(results)} 个（后{check_fallback_count}个score<{fallback_threshold}）")
                                else:
                                    results = results[:default_count]
                                    logger.info(f"{collection_name}: summary默认取 {len(results)} 个")
                            else:
                                logger.info(f"{collection_name}: summary结果不足{default_count}个，保留全部 {len(results)} 个")

                # RCT判断和matched_count调整（仅适用于research类型，且仅多路召回策略）
                if apply_rct_postprocess and use_matched_count_logic and search_type == "research":
                    rct_results = []
                    non_rct_results = []

                    for result in results:
                        # 获取已有的 matched_count（多路召回策略可能已经计算过）
                        # 如果没有，默认为1
                        base_matched_count = result.get('matched_count', 1)

                        # 检查是否是 RCT
                        is_rct = False
                        score = result.get('score', 0.0)

                        # 获取 publication_types（可能是字符串或列表）
                        publication_types_raw = result.get('publication_types') or result.get('metadata', {}).get('publication_types')
                        if publication_types_raw:
                            if isinstance(publication_types_raw, str):
                                try:
                                    publication_types = json.loads(publication_types_raw)
                                except:
                                    publication_types = []
                            else:
                                publication_types = publication_types_raw

                            # 检查是否包含 "Randomized Controlled Trial"
                            if isinstance(publication_types, list):
                                is_rct = "Randomized Controlled Trial" in publication_types
                            elif isinstance(publication_types, str):
                                is_rct = "Randomized Controlled Trial" in publication_types

                        # RCT判断和matched_count调整（使用配置字典中的规则）
                        matched_count = base_matched_count
                        should_multiply = False
                        matched_condition = None

                        # 先设置is_rct标记（如果包含"Randomized Controlled Trial"就是RCT）
                        result['is_rct'] = is_rct

                        if is_rct:
                            # 遍历RCT配置中的条件，检查是否满足matched_count调整条件
                            for condition in rct_config["conditions"]:
                                if (score > condition["score_threshold"] and
                                    base_matched_count == condition["matched_count"]):
                                    matched_count = base_matched_count * condition["multiply_factor"]
                                    should_multiply = True
                                    matched_condition = condition
                                    logger.info(
                                        f"{collection_name}: RCT matched_count调整 - "
                                        f"DOI: {result.get('doi', 'N/A')}, "
                                        f"score: {score:.3f}, "
                                        f"原始matched_count: {base_matched_count} → "
                                        f"调整后matched_count: {matched_count} "
                                        f"(条件: score>{condition['score_threshold']} 且 matched_count={condition['matched_count']})"
                                    )
                                    break

                            if should_multiply:
                                # RCT且满足matched_count调整条件，加入RCT结果列表
                                rct_results.append(result)
                            else:
                                # RCT但未满足matched_count调整条件（仍然是RCT，但不翻倍）
                                logger.debug(
                                    f"{collection_name}: RCT但未满足matched_count调整条件 - "
                                    f"DOI: {result.get('doi', 'N/A')}, "
                                    f"score: {score:.3f}, "
                                    f"matched_count: {base_matched_count} "
                                    f"(仍标记为RCT，但不翻倍matched_count)"
                                )
                                # 仍然是RCT，但matched_count不翻倍，加入非RCT结果列表（用于后续限制RCT数量）
                                non_rct_results.append(result)
                        else:
                            # 非RCT
                            non_rct_results.append(result)

                        result['matched_count'] = matched_count

                    # 限制 RCT 不超过配置的上限比例，但分数>=0.8的RCT即使超过上限也保留
                    # 注意：需要统计所有RCT（包括rct_results和non_rct_results中的RCT）
                    # 目标结果数量（筛选后的数量，删除RCT后需要保持这个数量）
                    target_result_count = len(results)
                    all_rct_in_results = [r for r in results if r.get('is_rct', False)]
                    max_rct_count = int(target_result_count * rct_config["max_ratio"])
                    high_score_threshold = rct_config.get("high_score_threshold", 0.8)

                    if len(all_rct_in_results) > max_rct_count:
                        # 如果 RCT 超过上限，需要减少 RCT 数量
                        # 收集所有RCT（包括rct_results和non_rct_results中的）
                        all_rct_list = [r for r in results if r.get('is_rct', False)]

                        # 按分数排序所有RCT
                        all_rct_list.sort(key=lambda x: x.get('score', 0.0), reverse=True)

                        # 分离出超过上限的RCT
                        excess_rct = all_rct_list[max_rct_count:]

                        # 检查超出的RCT中是否有分数>=0.8的，这些应该保留
                        high_score_rct = [rct for rct in excess_rct if rct.get('score', 0.0) >= high_score_threshold]
                        low_score_excess_rct = [rct for rct in excess_rct if rct.get('score', 0.0) < high_score_threshold]

                        # 保留基础上限数量的RCT + 高分RCT（>=0.8）
                        kept_rct = all_rct_list[:max_rct_count] + high_score_rct

                        # 直接移除低分的超出RCT（不保留在结果中）
                        for rct in low_score_excess_rct:
                            logger.info(
                                f"{collection_name}: RCT超出上限且分数<{high_score_threshold}，直接移除 - "
                                f"DOI: {rct.get('doi', 'N/A')}, "
                                f"score: {rct.get('score', 0.0):.3f}, "
                                f"matched_count: {rct.get('matched_count', 2)}"
                            )

                        # 记录高分RCT保留情况
                        if high_score_rct:
                            logger.info(
                                f"{collection_name}: RCT超过上限，但保留 {len(high_score_rct)} 个高分RCT "
                                f"（score>={high_score_threshold}）"
                            )
                            for rct in high_score_rct:
                                logger.info(
                                    f"{collection_name}: 高分RCT保留 - "
                                    f"DOI: {rct.get('doi', 'N/A')}, "
                                    f"score: {rct.get('score', 0.0):.3f}"
                                )

                        # 重新分类：将保留的RCT和移除的RCT分开
                        kept_rct_dois = {r.get('doi') for r in kept_rct}
                        removed_rct_dois = {r.get('doi') for r in low_score_excess_rct}

                        # 重新构建rct_results和non_rct_results
                        new_rct_results = []
                        new_non_rct_results = []

                        for result in results:
                            if result.get('is_rct', False):
                                # 是RCT
                                if result.get('doi') in kept_rct_dois:
                                    # 保留的RCT
                                    new_rct_results.append(result)
                                elif result.get('doi') in removed_rct_dois:
                                    # 被移除的RCT，直接跳过（不加入任何列表）
                                    continue
                                else:
                                    # 不应该出现这种情况，但为了安全起见
                                    new_rct_results.append(result)
                            else:
                                # 非RCT
                                new_non_rct_results.append(result)

                        rct_results = new_rct_results
                        non_rct_results = new_non_rct_results

                        # 如果删除了RCT，需要从原始检索结果中补充非RCT文献，使得总数达到目标数量
                        current_total = len(rct_results) + len(non_rct_results)
                        removed_count = len(low_score_excess_rct)

                        if removed_count > 0 and current_total < target_result_count:
                            # 从原始检索结果中找出非RCT文献来补充
                            # 获取已保留的DOI集合
                            kept_dois = {r.get('doi') for r in rct_results + non_rct_results}

                            # 从原始检索结果中找出非RCT且未保留的文献
                            # 注意：需要先判断RCT状态，因为original_retrieved_results中的文献可能还没有设置is_rct字段
                            available_non_rct = []
                            for r in original_retrieved_results:
                                # 跳过已保留的文献
                                if r.get('doi') in kept_dois:
                                    continue

                                # 判断是否是RCT
                                is_rct = False
                                publication_types_raw = r.get('publication_types') or r.get('metadata', {}).get('publication_types')
                                if publication_types_raw:
                                    if isinstance(publication_types_raw, str):
                                        try:
                                            publication_types = json.loads(publication_types_raw)
                                        except:
                                            publication_types = []
                                    else:
                                        publication_types = publication_types_raw

                                    if isinstance(publication_types, list):
                                        is_rct = "Randomized Controlled Trial" in publication_types
                                    elif isinstance(publication_types, str):
                                        is_rct = "Randomized Controlled Trial" in publication_types

                                # 只保留非RCT文献
                                if not is_rct:
                                    r['is_rct'] = False  # 确保is_rct字段被设置
                                    available_non_rct.append(r)

                            # 按分数排序，优先补充高分非RCT
                            available_non_rct.sort(key=lambda x: x.get('score', 0.0), reverse=True)

                            # 补充到目标数量
                            need_count = target_result_count - current_total
                            supplement_count = min(need_count, len(available_non_rct))

                            if supplement_count > 0:
                                # 补充非RCT文献
                                supplement_non_rct = available_non_rct[:supplement_count]
                                non_rct_results.extend(supplement_non_rct)

                                logger.info(
                                    f"{collection_name}: 补充 {len(supplement_non_rct)} 个非RCT文献 "
                                    f"（从原始检索结果中，需要补充{need_count}个，可用{len(available_non_rct)}个，目标数量: {target_result_count}）"
                                )
                            elif need_count > 0:
                                logger.warning(
                                    f"{collection_name}: 需要补充 {need_count} 个非RCT文献，但原始检索结果中只有 {len(available_non_rct)} 个可用非RCT文献"
                                )

                        # 注意：低分超出RCT已被直接移除，不加入non_rct_results
                        # 这样可以让其他类型的文献纳入保留的检索结果
                        original_total = len(results)
                        final_total = len(rct_results) + len(non_rct_results)
                        logger.info(
                            f"{collection_name}: RCT数量限制，保留 {len(rct_results)} 个RCT "
                            f"（基础上限{max_rct_count}个 + 高分RCT {len(high_score_rct)}个），"
                            f"直接移除 {len(low_score_excess_rct)} 个低分RCT，"
                            f"非RCT: {len(non_rct_results)} 个，"
                            f"总计: {final_total} 个结果（原{original_total}个，目标{target_result_count}个）"
                        )

                    # 合并结果（RCT在前，非RCT在后，但最终会按matched_count排序）
                    results = rct_results + non_rct_results

                    # RCT调整后需要重新排序（因为matched_count可能被修改）
                    # 按 matched_count 降序，然后按 score 降序
                    results.sort(
                        key=lambda x: (
                            -x.get('matched_count', 1),  # matched_count 降序（最重要）
                            -x.get('score', 0.0)  # 分数降序
                        )
                    )

                    logger.info(
                        f"{collection_name} 知识库: 检索到 {len(results)} 个结果（RCT: {len(rct_results)}, 非RCT: {len(non_rct_results)}）"
                    )

                    # 输出该集合的检索文档详情（DOI和RCT状态）
                    if results:
                        logger.info(f"  [{collection_name}] 检索文档详情:")
                        for idx, result in enumerate(results, 1):
                            doi = result.get('doi', 'N/A')
                            is_rct = result.get('is_rct', False)
                            score = result.get('score', 0.0)
                            matched_count = result.get('matched_count', 1)
                            rct_status = "RCT" if is_rct else "非RCT"
                            logger.info(
                                f"    [{idx:2d}] DOI: {doi:<30} | "
                                f"RCT状态: {rct_status:<6} | "
                                f"Score: {score:.3f} | "
                                f"MatchedCount: {matched_count}"
                            )
                else:
                    # 非research类型或非多路召回策略，或评估模式下禁用 RCT 后处理
                    logger.info(
                        f"{collection_name} 知识库: 检索到 {len(results)} 个结果（不使用 RCT 后处理逻辑）"
                    )

                    # 输出该集合的检索文档详情（DOI和RCT状态）
                    if results:
                        # 先判断RCT状态（如果还没有设置）
                        for result in results:
                            if 'is_rct' not in result or result.get('is_rct') is None:
                                is_rct = False
                                publication_types_raw = result.get('publication_types') or result.get('metadata', {}).get('publication_types')
                                if publication_types_raw:
                                    if isinstance(publication_types_raw, str):
                                        try:
                                            publication_types = json.loads(publication_types_raw)
                                        except:
                                            publication_types = []
                                    else:
                                        publication_types = publication_types_raw

                                    if isinstance(publication_types, list):
                                        is_rct = "Randomized Controlled Trial" in publication_types
                                    elif isinstance(publication_types, str):
                                        is_rct = "Randomized Controlled Trial" in publication_types

                                result['is_rct'] = is_rct

                        # 统计RCT数量
                        rct_count = sum(1 for r in results if r.get('is_rct', False))
                        non_rct_count = len(results) - rct_count
                        logger.info(f"  [{collection_name}] 检索文档详情（RCT: {rct_count}, 非RCT: {non_rct_count}）:")
                        for idx, result in enumerate(results, 1):
                            doi = result.get('doi', 'N/A')
                            is_rct = result.get('is_rct', False)
                            score = result.get('score', 0.0)
                            matched_count = result.get('matched_count', 1)
                            rct_status = "RCT" if is_rct else "非RCT"
                            logger.info(
                                f"    [{idx:2d}] DOI: {doi:<30} | "
                                f"RCT状态: {rct_status:<6} | "
                                f"Score: {score:.3f} | "
                                f"MatchedCount: {matched_count}"
                            )

                # 将处理后的结果添加到all_results
                all_results.extend(results)

            except Exception as e:
                logger.error(f"在 {search_type}_{analysis_type} 知识库中检索失败: {e}")
                import traceback
                logger.debug(traceback.format_exc())
                continue

        # 排序逻辑：所有文献检索完之后，统一排序
        if use_matched_count_logic:
            # 多路召回策略：按 matched_count 降序，然后按 score 降序
            all_results.sort(
                key=lambda x: (
                    -x.get('matched_count', 1),  # matched_count 降序（最重要）
                    -x.get('score', 0.0)  # 分数降序
                )
            )
        else:
            # 非多路召回策略：只按 score 降序
            all_results.sort(key=lambda x: x.get('score', 0.0), reverse=True)

        # 从结果中提取文档抽取结果，添加到 PICO_extraction 字段
        # 注意：字段名虽然叫 PICO_extraction，但实际包含所有 analysis_type 的抽取结果
        # PICO_extraction 应该是列表格式，包含所有抽取结果

        # 先检查是否有缺失_doc_extraction的结果，如果有则批量补充
        missing_extraction_results = []
        missing_extraction_info = []
        for result in all_results:
            doc_extraction = result.get('_doc_extraction')
            if not doc_extraction:
                # 收集缺失抽取结果的信息
                abstract = result.get('paragraph_text', '')
                doi = result.get('doi', '')
                analysis_type = result.get('analysis_type', '')
                if abstract and analysis_type:
                    missing_extraction_results.append(result)
                    missing_extraction_info.append({
                        'abstract': abstract,
                        'doi': doi,
                        'analysis_type': analysis_type,
                        'result': result
                    })

        # 如果有缺失的抽取结果，批量查询
        if missing_extraction_info and self.document_extractor and db:
            # 按analysis_type分组
            by_analysis_type = {}
            for info in missing_extraction_info:
                at = info['analysis_type']
                if at not in by_analysis_type:
                    by_analysis_type[at] = []
                by_analysis_type[at].append(info)

            # 对每个analysis_type批量查询
            for analysis_type, infos in by_analysis_type.items():
                abstracts = [info['abstract'] for info in infos]
                dois = [info['doi'] for info in infos]

                logger.info(f"批量补充缺失的文档抽取结果: {len(abstracts)} 个文档（{analysis_type}）")
                batch_extractions = self.document_extractor.batch_get_extractions_by_abstracts(
                    abstracts=abstracts,
                    analysis_type=analysis_type,
                    dois=dois,
                    db=db
                )

                # 将批量查询结果添加到结果中
                for info in infos:
                    abstract = info['abstract']
                    result = info['result']
                    doc_extractions = batch_extractions.get(abstract)
                    if doc_extractions:
                        result['_doc_extraction'] = doc_extractions if isinstance(doc_extractions, list) else [doc_extractions]
                    else:
                        result['_doc_extraction'] = []

        # 提取文档抽取结果到PICO_extraction字段
        for result in all_results:
            # 从结果中提取已保存的文档抽取结果
            doc_extraction = result.get('_doc_extraction')
            if doc_extraction:
                # 确保是列表格式
                if isinstance(doc_extraction, list):
                    result['PICO_extraction'] = doc_extraction
                else:
                    # 如果不是列表，转换为列表
                    result['PICO_extraction'] = [doc_extraction] if doc_extraction else []
            else:
                result['PICO_extraction'] = []
            # 清理临时字段
            result.pop('_doc_extraction', None)

        logger.info(f"检索完成，共找到 {len(all_results)} 个相关证据")

        # 全局排序完成后，输出每个检索文档的DOI和RCT情况（过滤掉虚拟结果）
        actual_results_for_log = [r for r in all_results if not r.get('_is_metadata_only')]
        if actual_results_for_log:
            logger.info("=" * 80)
            logger.info("检索文档详情（DOI和RCT状态，已全局排序）:")
            logger.info("-" * 80)
            for idx, result in enumerate(actual_results_for_log, 1):
                doi = result.get('doi', 'N/A')
                is_rct = result.get('is_rct', False)
                score = result.get('score', 0.0)
                matched_count = result.get('matched_count', 1)
                analysis_type = result.get('analysis_type', 'N/A')
                rct_status = "RCT" if is_rct else "非RCT"
                logger.info(
                    f"  [{idx:2d}] DOI: {doi:<30} | "
                    f"RCT状态: {rct_status:<6} | "
                    f"Score: {score:.3f} | "
                    f"MatchedCount: {matched_count} | "
                    f"AnalysisType: {analysis_type}"
                )
            logger.info("-" * 80)
            logger.info(f"总计: {len(actual_results_for_log)} 个文档")
            # 统计RCT数量
            rct_count = sum(1 for r in actual_results_for_log if r.get('is_rct', False))
            non_rct_count = len(actual_results_for_log) - rct_count
            logger.info(f"RCT: {rct_count} 个 | 非RCT: {non_rct_count} 个")
            logger.info("=" * 80)

        # 将查询信息和抽取结果添加到返回结果的元数据中
        # 注意：这里我们通过特殊字段传递这些信息，接口层会提取它们
        retrieval_metadata = {
            '_query': query,
            '_expanded_queries': expanded_query_cache,
            '_pico_extractions': pico_extraction_cache
        }

        # 将元数据添加到第一个结果中（如果结果不为空）
        # 接口层会提取这些信息并添加到响应中
        if all_results:
            # 过滤掉虚拟结果（如果有）
            all_results = [r for r in all_results if not r.get('_is_metadata_only')]
            if all_results:
                all_results[0]['_retrieval_metadata'] = retrieval_metadata
            else:
                # 如果过滤后没有结果，创建一个虚拟结果来传递元数据
                all_results.append({
                    '_retrieval_metadata': retrieval_metadata,
                    '_is_metadata_only': True  # 标记这是仅用于传递元数据的虚拟结果
                })
        else:
            # 如果没有结果，创建一个虚拟结果来传递元数据
            all_results.append({
                '_retrieval_metadata': retrieval_metadata,
                '_is_metadata_only': True  # 标记这是仅用于传递元数据的虚拟结果
            })

        return all_results

    def retrieve_evidence_docs_evaluate(
        self,
        query: str,
        analysis_types: Optional[List[str]] = None,
        search_types: Optional[List[str]] = None,
        where: Optional[Dict[str, Any]] = None,
        evidence_type: Optional[str] = None,  # 已废弃，使用 search_types 替代
        retrieval_strategy: str = "multi_path",
        pi_similarity_threshold: float = 0.5,
        other_similarity_threshold: float = 0.6,
        top_k_sentences: int = 200,
        result_filter_threshold: Optional[float] = None,
        sparse_retrieval_method: Optional[str] = None,
        db: Optional[Session] = None,
        disable_rerank: bool = False,
        rerank_parallel: bool = False,
    ) -> List[Dict[str, Any]]:
        """
        评估用：返回“给定参数下”的全部文献级检索结果。

        与 retrieve_evidence_docs 的区别：
        - 不根据 search_type 配置调整 retrieve_count（直接使用 top_k_sentences）
        - 不应用 search_type 规则筛选（guideline/research/summary 的数量与阈值规则）
        - 不应用 RCT 后处理（限制比例、补充非RCT等），避免结果被启发式逻辑裁剪
        """
        return self.retrieve_evidence_docs(
            query=query,
            analysis_types=analysis_types,
            search_types=search_types,
            where=where,
            evidence_type=evidence_type,
            retrieval_strategy=retrieval_strategy,
            pi_similarity_threshold=pi_similarity_threshold,
            other_similarity_threshold=other_similarity_threshold,
            top_k_sentences=top_k_sentences,
            result_filter_threshold=result_filter_threshold,
            sparse_retrieval_method=sparse_retrieval_method,
            db=db,
            disable_rerank=disable_rerank,
            rerank_parallel=rerank_parallel,
            adjust_retrieve_count_by_search_type=False,
            apply_search_type_result_rules=False,
            apply_rct_postprocess=False,
        )

    def _get_retrieval_strategy(self, strategy_name: str):
        """
        获取检索策略实例（延迟创建，单例模式）

        Args:
            strategy_name: 策略名称（'direct', 'multi_path', 'enhanced_strict_multi_path', 'strict_multi_path'）

        Returns:
            检索策略实例
        """
        if strategy_name not in self._retrieval_strategies:
            strategy_class = STRATEGY_MAP.get(strategy_name)
            if not strategy_class:
                logger.warning(f"未知的检索策略: {strategy_name}，使用直接检索策略")
                strategy_class = DirectRetrievalStrategy

            self._retrieval_strategies[strategy_name] = strategy_class(
                retriever=self.retriever,
                query_expander=self.query_expander,
                document_extractor=self.document_extractor,
                reranker=getattr(self, "reranker", None),
            )

        return self._retrieval_strategies[strategy_name]

    def _build_one_reranker_for_pool(self):
        """构建一个与 self.reranker 同配置的实例，用于 rerank_parallel 池。与主 reranker 一致，遵循唯一切换 RERANKER_MODE（config.rerank_backend_mode）：api 则 API，否则本地。"""
        backend_mode = str(getattr(self.config, "rerank_backend_mode", "local") or "local").lower()
        if backend_mode == "api":
            try:
                from app.services.RAG_services.RAG_Model.reranking.api_reranker_router import ApiRerankerRouter
                return ApiRerankerRouter(
                    config_path=self.config.rerank_api_config_path,
                    rerank_top_k=int(getattr(self.config, "rerank_top_k", 0) or 0) or None,
                )
            except Exception as e:
                logger.warning(f"构建池内 API reranker 失败: {e}", exc_info=True)
                return None
        try:
            from app.services.RAG_services.RAG_Model.reranking import build_reranker
            from app.services.RAG_services.RAG_Model.reranking.bge_reranker_layerwise import BGERerankerLayerWise
        except Exception:
            return None
        if not self.config.reranker_type or str(self.config.reranker_type).lower() == "none":
            return None
        rtype = str(self.config.reranker_type).lower()
        try:
            if rtype == "bge_m3":
                r = build_reranker(
                    "bge-reranker-v2-m3",
                    model_name_or_path=self.config.reranker_model_name_or_path or None,
                    use_fp16=self.config.rerank_use_fp16,
                    rerank_top_k=int(getattr(self.config, "rerank_top_k", 0) or 0) or None,
                    use_device=self.config.use_device,
                )
            elif rtype == "bge_layerwise":
                mode = str(self.config.rerank_mode or "base").lower()
                r = build_reranker(
                    "bge-reranker-v2-minicpm-layerwise",
                    model_name_or_path=self.config.reranker_model_name_or_path or None,
                    use_fp16=self.config.rerank_use_fp16,
                    use_bf16=self.config.rerank_use_bf16,
                    cutoff_layers=self.config.directness_layers if mode == "directness" else [28],
                    rerank_top_k=int(getattr(self.config, "rerank_top_k", 0) or 0) or None,
                    use_device=self.config.use_device,
                )
                if BGERerankerLayerWise is not None and isinstance(r, BGERerankerLayerWise):
                    if mode == "directness":
                        r.scoring_mode = "directness"
                        r.directness_alpha = float(self.config.directness_alpha)
                        r.directness_tau = float(self.config.directness_tau)
                        r.directness_layers = list(self.config.directness_layers or [20, 28, 40])
                    else:
                        r.scoring_mode = "base"
                        r.base_layer = 28
            else:
                return None
            return r
        except Exception as e:
            logger.warning(f"构建池内 reranker 失败: {e}", exc_info=True)
            return None

    def _get_reranker_from_pool(self):
        """从池中取一个 reranker（懒初始化池）。rerank_parallel 时由工作线程调用。"""
        pool_size = max(1, min(int(getattr(self.config, "rerank_parallel_pool_size", 3)), 8))
        if self._reranker_pool is None:
            with self._pool_lock:
                if self._reranker_pool is None:
                    q = queue.Queue(maxsize=pool_size)
                    for _ in range(pool_size):
                        r = self._build_one_reranker_for_pool()
                        if r is not None:
                            q.put(r)
                    self._reranker_pool = q
                    logger.info(f"Reranker 池已初始化，size={q.qsize()}")
        try:
            return self._reranker_pool.get(timeout=120)
        except queue.Empty:
            logger.warning("Reranker 池获取超时，回退到共享 reranker（串行）")
            return None

    def _return_reranker_to_pool(self, reranker_instance: Any) -> None:
        """将 reranker 归还池。"""
        if self._reranker_pool is not None and reranker_instance is not None:
            try:
                self._reranker_pool.put(reranker_instance)
            except Exception as e:
                logger.warning(f"归还 Reranker 到池失败: {e}")

    def get_available_collections(self) -> List[str]:
        """获取所有可用的向量库集合"""
        return self.vector_store.get_all_collections()

    def expand_query_for_analysis_type(
        self,
        query: str,
        analysis_type: str,
        db: Optional[Session] = None
    ) -> str:
        """
        为指定的analysis_type扩展问题

        Args:
            query: 原始问题
            analysis_type: 分析类型（"PICO", "PI-Co", "PCC"）
            db: 数据库会话（可选），如果提供则优先使用数据库存储抽取结果

        Returns:
            扩展后的问题，如果失败或未启用扩展则返回原始问题
        """
        if not self.enable_query_expansion or not self.query_expander:
            return query

        # 调用问题扩展器（直接传入 db 参数，确保线程安全）
        return self.query_expander.expand_query_for_analysis_type(query, analysis_type, db=db)

    def get_extraction_for_analysis_type(
        self,
        query: str,
        analysis_type: str,
        db: Optional[Session] = None
    ) -> List[Dict[str, str]]:
        """
        获取指定analysis_type的抽取结果（P、I、C等）

        委托给 QueryExpander 实现，返回列表格式以保持一致性

        Args:
            query: 原始问题
            analysis_type: 分析类型（"PICO", "PI-Co", "PCC"）
            db: 数据库会话（可选），如果提供则优先使用数据库存储抽取结果

        Returns:
            抽取结果列表，每个元素是一个字典（包含P、I、C、O等字段）
            如果未启用扩展或抽取失败，返回空列表 []
        """
        if not self.enable_query_expansion or not self.query_expander:
            return []

        # 委托给 QueryExpander 实现
        return self.query_expander.get_extraction_for_analysis_type(query, analysis_type, db=db)

    def _is_english_query(self, query: str) -> bool:
        """
        简单判断查询问题是否主要是英文

        判断逻辑：
        1. 如果包含中文字符（\u4e00-\u9fff），则不是英文
        2. 如果包含日文、韩文等非拉丁字符，则不是英文
        3. 如果主要是英文字母、数字、标点符号，则认为是英文

        Args:
            query: 查询问题文本

        Returns:
            True 如果是英文，False 如果不是
        """
        if not query or not query.strip():
            return True  # 空字符串认为是英文

        # 检查是否包含中文字符
        if re.search(r'[\u4e00-\u9fff]', query):
            return False

        # 检查是否包含其他常见非拉丁字符（日文、韩文、阿拉伯文等）
        # 日文：\u3040-\u309F（平假名）、\u30A0-\u30FF（片假名）、\u4E00-\u9FAF（汉字）
        # 韩文：\uAC00-\uD7AF
        # 阿拉伯文：\u0600-\u06FF
        if re.search(r'[\u3040-\u309F\u30A0-\u30FF\uAC00-\uD7AF\u0600-\u06FF]', query):
            return False

        # 如果文本主要由英文字母、数字、常见标点符号和空格组成，则认为是英文
        # 允许的字符：英文字母、数字、常见标点符号、空格
        english_pattern = r'^[a-zA-Z0-9\s\.,;:!?\'"()\[\]{}\-–—/\\+=*&%$#@~`|<>]+$'
        if re.match(english_pattern, query):
            return True

        # 如果文本中英文字符占比超过70%，也认为是英文
        # 统计英文字母数量
        english_chars = len(re.findall(r'[a-zA-Z]', query))
        total_chars = len(re.findall(r'[^\s]', query))  # 非空白字符总数

        if total_chars == 0:
            return True

        english_ratio = english_chars / total_chars
        return english_ratio >= 0.7

    def translate_query_to_english(
        self,
        query: str,
        db: Optional[Session] = None,
        model_name: Optional[str] = None
    ) -> str:
        """
        将查询问题翻译为英文（确保用于检索的医学问题是英文）

        基于当前的 prompt 逻辑构建，使用 LLM 进行翻译

        Args:
            query: 原始查询问题（可能是中文或其他语言）
            db: 数据库会话（可选，用于缓存翻译结果）
            model_name: LLM模型名称（默认使用环境变量 LLM_MODEL_NAME）

        Returns:
            翻译后的英文查询问题
        """
        if not query or not query.strip():
            return query

        # 检查是否已经是英文（简单判断：如果包含中文字符，则需要翻译）
        has_chinese = bool(re.search(r'[\u4e00-\u9fff]', query))

        if not has_chinese:
            # 如果没有中文字符，假设已经是英文，直接返回
            logger.debug(f"查询问题不包含中文字符，假设已是英文: {query}")
            return query

        # 如果有 query_expander，使用它的 LLM client
        llm_client = None
        if self.query_expander and hasattr(self.query_expander, 'llm_client'):
            llm_client = self.query_expander.llm_client
            logger.debug("使用 query_expander 的 LLM client 进行翻译")
        else:
            # 创建独立的 LLM client
            try:
                from app.utils.llm_config import create_llm_client_from_settings, resolve_llm_model_name

                resolved_model_name = resolve_llm_model_name(model_name)
                llm_client = create_llm_client_from_settings(model_name=resolved_model_name)
                logger.debug(f"创建独立的 LLM client 进行翻译，使用模型: {resolved_model_name}")
            except Exception as e:
                logger.error(f"创建 LLM client 失败: {e}，返回原始查询")
                return query

        if not llm_client:
            logger.warning("无法创建 LLM client，返回原始查询")
            return query

        # 构建翻译 prompt
        translation_prompt = (
            "You are an expert medical translator specializing in translating clinical questions "
            "from Chinese to English. Your task is to translate medical/clinical questions accurately "
            "while preserving the medical terminology and clinical context.\n\n"
            "Guidelines:\n"
            "1. Translate the question accurately, preserving all medical terms and clinical concepts\n"
            "2. Use standard English medical terminology\n"
            "3. Maintain the question structure and intent\n"
            "4. If the question is already in English, return it as-is\n"
            "5. Output only the translated question, without any explanations or additional text\n\n"
            f"**Original Question:**\n{query}\n\n"
            "**Translated Question (English only):**"
        )

        try:
            logger.info(f"开始翻译查询问题: {query[:100]}...")
            response = llm_client.simple_chat(
                message=translation_prompt,
                temperature=0.3,
                max_tokens=512
            )

            # 清理结果
            translated_query = response.strip().strip('"').strip("'")

            # 如果翻译结果为空或与原文相同，返回原文
            if not translated_query or translated_query == query:
                logger.warning(f"翻译结果为空或与原文相同，返回原文")
                return query

            logger.info(f"翻译完成: {translated_query[:100]}...")
            return translated_query

        except Exception as e:
            logger.error(f"翻译查询问题时出错: {e}，返回原始查询")
            return query

    def retrieve_complete_evidence(
        self,
        query: str,
        analysis_types: Optional[List[str]] = None,
        search_types: Optional[List[str]] = None,
        evidence_type: Optional[str] = None,  # 已废弃，使用 search_types 替代
        retrieval_strategy: str = "direct",
        pi_similarity_threshold: float = 0.5,
        other_similarity_threshold: float = 0.6,
        doc_top_k_sentences: int = 200,
        doc_result_filter_threshold: Optional[float] = None,
        chunk_top_k_sentences: int = 20,
        chunk_result_filter_threshold: float = 0.6,
        sparse_retrieval_method: Optional[str] = None,
        chunk_sparse_retrieval_method: Optional[str] = None,
        db: Optional[Session] = None,
        evaluate_guideline: bool = True,
        disable_rerank: bool = False,
        rerank_parallel: bool = False,
    ) -> List[Dict[str, Any]]:
        """
        完整检索流程：文档检索 + 证据检索

        根据查询问题和检索参数，先检索相关文档，然后为每个文档检索对应的具体证据区块
        返回每个文档及其对应的证据区块列表（已过滤空证据区块的文档）

        Args:
            query: 查询问题
            analysis_types: 要检索的 analysis_type 列表，None 表示检索所有类型
            evidence_type: 证据类型（"doc" 或 "evidence"），用于确定检索的向量库，默认为 "doc"
            retrieval_strategy: 检索策略名称（默认 "direct"）
            pi_similarity_threshold: P+I合并匹配的相似度阈值（用于增强严格拆解多路召回，默认0.5）
            other_similarity_threshold: 其他字段的相似度阈值（用于增强严格拆解多路召回，默认0.6）
            doc_top_k_sentences: 文档检索时从向量库检索的候选区块数量（默认200）
            doc_result_filter_threshold: 文档检索后结果过滤的阈值（可选），如果为None则使用配置中的默认值
            chunk_top_k_sentences: 每个文献从向量库检索的候选区块数量（默认20）
            chunk_result_filter_threshold: 证据区块检索后结果过滤的阈值（默认0.6）
            sparse_retrieval_method: 稀疏检索方法（"bm25" 或 "splade"），如果为 None 则使用配置中的默认值。此参数会同时应用于文档检索和证据区块检索
            db: 数据库会话（可选），如果提供则优先使用数据库存储抽取结果
            evaluate_guideline: 是否启用指南评估（从问题缓存中补充缺失的DOIs），默认为True。当为True时，会在文档检索后检查问题是否在缓存中，如果是则补充缺失的DOIs

        Returns:
            文档列表，每个文档包含：
            - 文档信息（doi, analysis_type, doc_title, doc_name, doc_type, score, paragraph_text等）
            - PICO_extraction: 文档抽取结果
            - evidence_chunks: 该文档对应的证据区块列表
        """
        if analysis_types is None:
            analysis_types = ["PICO", "PI-Co", "PCC"]

        logger.info(f"开始完整检索流程，查询: {query}")

        # 简单判断是否是英文（避免不必要的翻译调用）
        # 如果文本中主要包含英文字符，且不包含中文字符，则认为是英文
        is_english = self._is_english_query(query)

        if not is_english:
            # 翻译查询问题为英文（确保用于检索的问题是英文）
            trans_query = self.translate_query_to_english(query, db=db)
            logger.info(f"翻译后的查询: {query}")
        else:
            logger.info(f"查询已是英文，跳过翻译: {query}")
            trans_query = query

        # 处理 search_types（替代 evidence_type）
        if search_types is None:
            if evidence_type:
                # 向后兼容：使用 evidence_type
                logger.warning("使用已废弃的 evidence_type 参数，建议使用 search_types")
                search_types = [evidence_type]
            else:
                # 默认使用 "doc"
                search_types = ["doc"]

        # 第一步：检索证据文献
        doc_results = self.retrieve_evidence_docs(
            query=trans_query,
            analysis_types=analysis_types,
            search_types=search_types,
            retrieval_strategy=retrieval_strategy,
            pi_similarity_threshold=pi_similarity_threshold,
            other_similarity_threshold=other_similarity_threshold,
            top_k_sentences=doc_top_k_sentences,
            result_filter_threshold=doc_result_filter_threshold,
            sparse_retrieval_method=sparse_retrieval_method,
            disable_rerank=disable_rerank,
            rerank_parallel=rerank_parallel,
            db=db,
        )

        logger.info(f"检索到 {len(doc_results)} 个相关文档")

        # 第一步后：如果启用指南评估，补充缺失的DOIs
        # 优先从 guideline_querys 向量库匹配；未命中再回退到本地 JSON 缓存
        if evaluate_guideline and db and self.question_cache_handler:
            try:
                match_detail = self.question_cache_handler.match_guideline_query_from_vector(
                    query=query,
                    vector_store=self.vector_store,
                    db=db,
                )
                matched_dois = (match_detail or {}).get("normalized_dois")
                if matched_dois:
                    logger.info(
                        f"通过 guideline_querys 向量匹配获取到 {len(matched_dois)} 个DOIs，开始补充..."
                    )
                    doc_results = self.question_cache_handler.retrieve_and_merge_cached_dois(
                        question=query,
                        doc_results=doc_results,
                        retriever=self.retriever,
                        db=db,
                        result_filter_threshold=doc_result_filter_threshold,
                        sparse_retrieval_method=sparse_retrieval_method,
                        override_cached_dois=matched_dois,
                    )
                    logger.info(f"补充DOIs后，共有 {len(doc_results)} 个相关文档")
                elif self.question_cache_handler.is_cached_question(query):
                    logger.info(f"向量匹配未命中，回退到缓存匹配，开始补充缺失的DOIs...")
                    doc_results = self.question_cache_handler.retrieve_and_merge_cached_dois(
                        question=query,
                        doc_results=doc_results,
                        retriever=self.retriever,
                        db=db,
                        result_filter_threshold=doc_result_filter_threshold,
                        sparse_retrieval_method=sparse_retrieval_method,
                    )
                    logger.info(f"补充DOIs后，共有 {len(doc_results)} 个相关文档")
            except Exception as e:
                logger.error(f"补充缓存DOIs失败: {e}", exc_info=True)

        # 提取查询元数据（从第一个结果中）
        query_metadata = query
        expanded_queries_metadata = {}
        pico_extractions_metadata = {}

        # 查找并提取元数据
        for result in doc_results:
            if '_retrieval_metadata' in result:
                metadata = result.get('_retrieval_metadata', {})
                query_metadata = metadata.get('_query', query)
                expanded_queries_metadata = metadata.get('_expanded_queries', {})
                pico_extractions_metadata = metadata.get('_pico_extractions', {})
                break

        # 如果没有文档，直接返回空列表
        if not doc_results:
            return []

        # 过滤掉虚拟结果（如果有）
        actual_doc_results = [r for r in doc_results if not r.get('_is_metadata_only')]

        if not actual_doc_results:
            return []

        # 注意：publication_types 已经在 retrieve_evidence_docs 中批量查询并添加到结果中了
        # 这里不需要再次查询，直接使用结果中的 publication_types 即可

        # 第二步：为每个文档检索对应的证据区块
        # 转换为doc_results格式（用于retrieve_evidence_chunks）

        doc_results_for_chunks = [
            {
                'doi': result.get('doi', ''),
                'analysis_type': result.get('analysis_type', ''),
                'doc_title': result.get('doc_title', '')
            }
            for result in actual_doc_results
        ]

        logger.info(f"开始检索 {len(doc_results_for_chunks)} 个文档的证据区块")
        evidence_chunks_by_doi = self.retrieve_evidence_chunks(
            doc_results=doc_results_for_chunks,
            query=query,
            db=db,
            top_k_sentences=chunk_top_k_sentences,
            result_filter_threshold=chunk_result_filter_threshold,
            sparse_retrieval_method=chunk_sparse_retrieval_method or sparse_retrieval_method
        )

        # 对每个文档的证据区块进行截断，确保不超过配置的最大数量
        evidence_chunk_nums = self.config.evidence_chunk_nums
        total_before_truncate = sum(len(chunks) for chunks in evidence_chunks_by_doi.values())
        truncated_count = 0

        for doi, chunks in evidence_chunks_by_doi.items():
            if len(chunks) > evidence_chunk_nums:
                # 证据区块已经按分数排序（在 retrieve_evidence_chunks 中），直接取前 N 个
                original_count = len(chunks)
                evidence_chunks_by_doi[doi] = chunks[:evidence_chunk_nums]
                truncated_count += (original_count - evidence_chunk_nums)
                logger.debug(
                    f"DOI {doi}: 证据区块数量从 {original_count} 截断到 {evidence_chunk_nums}"
                )

        total_after_truncate = sum(len(chunks) for chunks in evidence_chunks_by_doi.values())
        if truncated_count > 0:
            logger.info(
                f"证据区块截断完成: 截断前总数 {total_before_truncate}，"
                f"截断后总数 {total_after_truncate}，"
                f"共截断 {truncated_count} 个区块（每个文档最多保留 {evidence_chunk_nums} 个）"
            )

        # 第三步：合并文档和证据区块
        documents_with_evidence = []

        # 使用过滤后的实际结果
        for doc_result in actual_doc_results:
            doi = doc_result.get('doi', '')
            evidence_chunks = evidence_chunks_by_doi.get(doi, [])

            # 如果evidence_chunks为空，跳过该文档（删除）
            if not evidence_chunks or len(evidence_chunks) == 0:
                logger.debug(f"文档 {doi} 没有证据区块，已跳过")
                continue

            # 提取 publication_types（已经在 retrieve_evidence_docs 中查询并添加到结果中）
            publication_types = doc_result.get('publication_types')
            if publication_types is None:
                # 如果结果中没有，尝试从 metadata 中提取（向后兼容）
                publication_types_raw = doc_result.get('metadata', {}).get('publication_types')
                if publication_types_raw:
                    if isinstance(publication_types_raw, str):
                        try:
                            publication_types = json.loads(publication_types_raw)
                        except:
                            publication_types = []
                    else:
                        publication_types = publication_types_raw
                else:
                    publication_types = []

            # 构建完整的文档信息（包含证据区块）
            document_data = {
                'doi': doi,
                'analysis_type': doc_result.get('analysis_type', ''),
                'doc_title': doc_result.get('doc_title', ''),
                'doc_name': doc_result.get('doc_name'),
                'doc_type': doc_result.get('doc_type'),
                'score': doc_result.get('score', 0.0),
                'paragraph_text': doc_result.get('paragraph_text', ''),
                'multi_path_priority': doc_result.get('multi_path_priority'),
                'matched_paths': doc_result.get('matched_paths'),
                'extraction_similarity': doc_result.get('extraction_similarity'),
                'PICO_extraction': doc_result.get('PICO_extraction'),  # 文档抽取结果
                'publication_types': publication_types,  # 发表类型列表
                'evidence_chunks': evidence_chunks  # 证据区块列表
            }

            documents_with_evidence.append(document_data)

        # 第四步：排序 - 按分数降序排序
        documents_with_evidence.sort(key=lambda doc: -doc.get('score', 0.0))

        # 将查询元数据添加到返回结果的元数据中
        if documents_with_evidence:
            documents_with_evidence[0]['_retrieval_metadata'] = {
                '_query': query_metadata,
                '_expanded_queries': expanded_queries_metadata,
                '_pico_extractions': pico_extractions_metadata
            }

        # 统计信息
        total_evidence_chunks = sum(len(doc.get('evidence_chunks', [])) for doc in documents_with_evidence)
        logger.info(
            f"完整检索完成：{len(documents_with_evidence)} 个文档（已过滤空证据区块），共 {total_evidence_chunks} 个证据区块"
        )

        return documents_with_evidence

    def retrieve_complete_evidence_evaluate(
        self,
        query: str,
        analysis_types: Optional[List[str]] = None,
        search_types: Optional[List[str]] = None,
        evidence_type: Optional[str] = None,  # 已废弃，使用 search_types 替代
        retrieval_strategy: str = "direct",
        pi_similarity_threshold: float = 0.5,
        other_similarity_threshold: float = 0.6,
        doc_top_k_sentences: int = 200,
        doc_result_filter_threshold: Optional[float] = None,
        chunk_top_k_sentences: int = 20,
        chunk_result_filter_threshold: float = 0.6,
        sparse_retrieval_method: Optional[str] = None,
        chunk_sparse_retrieval_method: Optional[str] = None,
        db: Optional[Session] = None,
        evaluate_guideline: bool = True,
        disable_rerank: bool = False,
        rerank_parallel: bool = False,
    ) -> List[Dict[str, Any]]:
        """
        评估用完整检索：文档检索 + 证据检索（返回给定参数下的全部结果，不额外裁剪）。

        与 retrieve_complete_evidence 的区别：
        - 文档检索阶段使用 retrieve_evidence_docs_evaluate（跳过 search_type 规则筛选 / RCT 后处理 / search_type top_k 调整）
        - 不过滤“无证据区块”的文档（evidence_chunks 允许为空列表）
        """
        if analysis_types is None:
            analysis_types = ["PICO", "PI-Co", "PCC"]

        logger.info(f"开始完整检索流程（EVALUATE），查询: {query}")

        # 简单判断是否是英文（避免不必要的翻译调用）
        is_english = self._is_english_query(query)
        if not is_english:
            trans_query = self.translate_query_to_english(query, db=db)
            logger.info(f"翻译后的查询: {query}")
        else:
            logger.info(f"查询已是英文，跳过翻译: {query}")
            trans_query = query

        # 处理 search_types（替代 evidence_type）
        if search_types is None:
            if evidence_type:
                logger.warning("使用已废弃的 evidence_type 参数，建议使用 search_types")
                search_types = [evidence_type]
            else:
                search_types = ["doc"]

        # 第一步：检索证据文献（评估模式：不做启发式裁剪）
        doc_results = self.retrieve_evidence_docs_evaluate(
            query=trans_query,
            analysis_types=analysis_types,
            search_types=search_types,
            retrieval_strategy=retrieval_strategy,
            pi_similarity_threshold=pi_similarity_threshold,
            other_similarity_threshold=other_similarity_threshold,
            top_k_sentences=doc_top_k_sentences,
            result_filter_threshold=doc_result_filter_threshold,
            sparse_retrieval_method=sparse_retrieval_method,
            db=db,
            disable_rerank=disable_rerank,
            rerank_parallel=rerank_parallel,
        )

        logger.info(f"检索到 {len(doc_results)} 个相关文档（EVALUATE）")

        # 第一步后：如果启用指南评估，补充缺失的DOIs（保持与主流程一致）
        # 优先从 guideline_querys 向量库匹配；未命中再回退到本地 JSON 缓存
        if evaluate_guideline and db and self.question_cache_handler:
            try:
                match_detail = self.question_cache_handler.match_guideline_query_from_vector(
                    query=query,
                    vector_store=self.vector_store,
                    db=db,
                )
                matched_dois = (match_detail or {}).get("normalized_dois")
                if matched_dois:
                    logger.info(
                        f"通过 guideline_querys 向量匹配获取到 {len(matched_dois)} 个DOIs（EVALUATE），开始补充..."
                    )
                    doc_results = self.question_cache_handler.retrieve_and_merge_cached_dois(
                        question=query,
                        doc_results=doc_results,
                        retriever=self.retriever,
                        db=db,
                        result_filter_threshold=doc_result_filter_threshold,
                        sparse_retrieval_method=sparse_retrieval_method,
                        override_cached_dois=matched_dois,
                    )
                    logger.info(f"补充DOIs后，共有 {len(doc_results)} 个相关文档（EVALUATE）")
                elif self.question_cache_handler.is_cached_question(query):
                    logger.info(f"向量匹配未命中，回退到缓存匹配（EVALUATE），开始补充缺失的DOIs...")
                    doc_results = self.question_cache_handler.retrieve_and_merge_cached_dois(
                        question=query,
                        doc_results=doc_results,
                        retriever=self.retriever,
                        db=db,
                        result_filter_threshold=doc_result_filter_threshold,
                        sparse_retrieval_method=sparse_retrieval_method,
                    )
                    logger.info(f"补充DOIs后，共有 {len(doc_results)} 个相关文档（EVALUATE）")
            except Exception as e:
                logger.error(f"补充缓存DOIs失败（EVALUATE）: {e}", exc_info=True)

        # 提取查询元数据
        query_metadata = query
        expanded_queries_metadata = {}
        pico_extractions_metadata = {}

        for result in doc_results:
            if '_retrieval_metadata' in result:
                metadata = result.get('_retrieval_metadata', {})
                query_metadata = metadata.get('_query', query)
                expanded_queries_metadata = metadata.get('_expanded_queries', {})
                pico_extractions_metadata = metadata.get('_pico_extractions', {})
                break

        if not doc_results:
            return []

        # 过滤掉虚拟结果（如果有）
        actual_doc_results = [r for r in doc_results if not r.get('_is_metadata_only')]
        if not actual_doc_results:
            return []

        # 第二步：为每个文档检索对应的证据区块
        doc_results_for_chunks = [
            {
                'doi': result.get('doi', ''),
                'analysis_type': result.get('analysis_type', ''),
                'doc_title': result.get('doc_title', ''),
            }
            for result in actual_doc_results
        ]

        logger.info(f"开始检索 {len(doc_results_for_chunks)} 个文档的证据区块（EVALUATE）")
        evidence_chunks_by_doi = self.retrieve_evidence_chunks(
            doc_results=doc_results_for_chunks,
            query=query,
            top_k_sentences=chunk_top_k_sentences,
            result_filter_threshold=chunk_result_filter_threshold,
            sparse_retrieval_method=chunk_sparse_retrieval_method or sparse_retrieval_method,
        )

        documents_with_evidence: List[Dict[str, Any]] = []
        for doc_result in actual_doc_results:
            doi = doc_result.get('doi', '')
            evidence_chunks = evidence_chunks_by_doi.get(doi, [])

            # 提取 publication_types（已经在 retrieve_evidence_docs 中查询并添加到结果中）
            publication_types = doc_result.get('publication_types')
            if publication_types is None:
                publication_types_raw = doc_result.get('metadata', {}).get('publication_types')
                if publication_types_raw:
                    if isinstance(publication_types_raw, str):
                        try:
                            publication_types = json.loads(publication_types_raw)
                        except Exception:
                            publication_types = []
                    else:
                        publication_types = publication_types_raw
                else:
                    publication_types = []

            document_data = {
                'doi': doi,
                'analysis_type': doc_result.get('analysis_type', ''),
                'doc_title': doc_result.get('doc_title', ''),
                'doc_name': doc_result.get('doc_name'),
                'doc_type': doc_result.get('doc_type'),
                'score': doc_result.get('score', 0.0),
                'paragraph_text': doc_result.get('paragraph_text', ''),
                'multi_path_priority': doc_result.get('multi_path_priority'),
                'matched_paths': doc_result.get('matched_paths'),
                'extraction_similarity': doc_result.get('extraction_similarity'),
                'PICO_extraction': doc_result.get('PICO_extraction'),
                'publication_types': publication_types,
                'evidence_chunks': evidence_chunks,
            }
            documents_with_evidence.append(document_data)

        # 排序 - 按分数降序排序
        documents_with_evidence.sort(key=lambda doc: -doc.get('score', 0.0))

        # 将查询元数据添加到返回结果
        if documents_with_evidence:
            documents_with_evidence[0]['_retrieval_metadata'] = {
                '_query': query_metadata,
                '_expanded_queries': expanded_queries_metadata,
                '_pico_extractions': pico_extractions_metadata,
            }

        total_evidence_chunks = sum(len(doc.get('evidence_chunks', [])) for doc in documents_with_evidence)
        logger.info(
            f"完整检索完成（EVALUATE）：{len(documents_with_evidence)} 个文档，共 {total_evidence_chunks} 个证据区块"
        )
        return documents_with_evidence

    def get_query_expansion_history(self) -> Dict[str, Dict[str, Any]]:
        """
        获取问题扩展历史记录（从持久化缓存读取）

        注意：已移除内存缓存，历史记录现在从持久化缓存（ExtractionCache）读取

        Returns:
            问题扩展历史字典（从持久化缓存构建）
        """
        if self.query_expander:
            history = self.query_expander.get_expansion_history()
            logger.info(f"获取到 {len(history)} 条问题扩展历史记录（从持久化缓存）")
            return history
        logger.warning("问题扩展器未初始化，无法获取扩展历史")
        return {}


# --- 使用示例（保留用于测试） ---

if __name__ == "__main__":
    # 配置日志（输出到文件和控制台）
    from app.services.RAG_services.RAG_Model.logging_config import setup_rag_logging
    setup_rag_logging(
        log_dir="./logs",
        log_file="evidence_retriever.log",
        level=logging.INFO
    )

    # 初始化检索器
    modelscope_model_path = os.path.expanduser("~/.cache/modelscope/hub/BAAI/bge-m3")

    # 使用相对路径配置
    base_dir = os.path.dirname(__file__)
    llm_model_config_path = os.path.join(
        base_dir, '..', '..', '..', 'services', 'model_config.json'
    )
    prompts_json_path = os.path.join(
        base_dir, '..', '..', 'utils', 'prompts', 'paradigm_prompts.json'
    )

    retriever = EvidenceRetriever(
        chroma_db_path="./chroma_db",
        embedding_model_name="BAAI/bge-m3",
        use_device="cpu",
        score_threshold=0.4,
        local_model_path=modelscope_model_path if os.path.exists(modelscope_model_path) else None,
        llm_model_config_path=llm_model_config_path if os.path.exists(llm_model_config_path) else None,
        llm_model_name="qwen3-max",
        enable_query_expansion=True,
        enable_document_extraction=True,
        prompts_json_path=prompts_json_path if os.path.exists(prompts_json_path) else None
    )

    # 示例：检索证据
    query = "What is the blood pressure control target for hypertensive patients with atrial fibrillation?"
    results = retriever.retrieve_evidence_docs(
        query,
        retrieval_strategy='enhanced_strict_multi_path'
    )

    print(f"\n检索到 {len(results)} 个相关证据")
