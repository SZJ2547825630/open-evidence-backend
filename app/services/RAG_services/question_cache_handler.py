"""
问题缓存处理类

从本地JSON缓存加载问题及其对应的DOIs列表，用于补充检索结果
"""
import json
import os
import logging
from typing import List, Dict, Any, Optional, Set
from pathlib import Path
from sqlalchemy.orm import Session
from sqlalchemy import and_

from app.core.config import settings
from app.models.rag_data import ArticlesMetadata, AnalysisType
from app.models.guideline_question import GuidelineQuestion, GuidelineSubQuestion
from app.utils.doi import normalize_doi, normalize_dois

logger = logging.getLogger(__name__)


class QuestionCacheHandler:
    """问题缓存处理器"""
    
    def __init__(self, cache_file_path: Optional[str] = None):
        """
        初始化问题缓存处理器
        
        Args:
            cache_file_path: 缓存JSON文件路径，如果为None则使用默认路径
        """
        if cache_file_path is None:
            # 默认路径：项目根目录下的 cache/question_cache.json
            project_root = Path(__file__).parent.parent.parent.parent
            cache_file_path = project_root / "tests/test_retrieval/中国高血压临床实践指南_问题_DOI.json"
        
        self.cache_file_path = Path(cache_file_path)
        self._cache_data: Optional[List[Dict[str, Any]]] = None
        self._load_cache()
    
    def _load_cache(self):
        """从本地JSON文件加载缓存数据"""
        if not self.cache_file_path.exists():
            logger.warning(f"问题缓存文件不存在: {self.cache_file_path}")
            self._cache_data = []
            return
        
        try:
            with open(self.cache_file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # 支持单个对象或对象数组
            if isinstance(data, dict):
                self._cache_data = [data]
            elif isinstance(data, list):
                self._cache_data = data
            else:
                logger.error(f"缓存文件格式错误，期望dict或list，实际是: {type(data)}")
                self._cache_data = []
            
            logger.info(f"成功加载问题缓存，共 {len(self._cache_data)} 条记录")
        except Exception as e:
            logger.error(f"加载问题缓存失败: {e}")
            self._cache_data = []
    
    def is_cached_question(self, question: str) -> bool:
        """
        判断当前问题是否是本地缓存的问题
        
        Args:
            question: 查询问题
            
        Returns:
            如果问题在缓存中返回True，否则返回False
        """
        if not self._cache_data:
            return False
        
        # 去除首尾空白字符进行比较
        question_normalized = question.strip()
        
        for cache_item in self._cache_data:
            cached_question = cache_item.get('question', '').strip()
            if cached_question == question_normalized:
                return True
        
        return False
    
    def get_cached_dois(self, question: str) -> Optional[List[str]]:
        """
        获取缓存问题对应的DOIs列表
        
        Args:
            question: 查询问题
            
        Returns:
            DOIs列表，如果问题不在缓存中则返回None
        """
        if not self._cache_data:
            return None
        
        question_normalized = question.strip()
        
        for cache_item in self._cache_data:
            cached_question = cache_item.get('question', '').strip()
            if cached_question == question_normalized:
                dois = cache_item.get('dois', [])
                if isinstance(dois, list):
                    return normalize_dois(dois)
                return None
        
        return None
    
    def get_missing_dois(
        self,
        question: str,
        doc_results: List[Dict[str, Any]]
    ) -> List[str]:
        """
        获取缓存问题对应的DOIs列表中，在doc_results中不存在的DOIs
        
        Args:
            question: 查询问题
            doc_results: 已有的检索结果列表
            
        Returns:
            不存在的DOIs列表
        """
        cached_dois = self.get_cached_dois(question)
        if not cached_dois:
            return []
        
        # 提取doc_results中已有的DOIs
        existing_dois: Set[str] = set()
        for result in doc_results:
            doi = normalize_doi(result.get('doi', ''))
            if doi:
                existing_dois.add(doi)
        
        # 找出不存在的DOIs
        missing_dois = [doi for doi in cached_dois if doi and doi not in existing_dois]
        
        logger.info(
            f"缓存问题 '{question[:50]}...' 共有 {len(cached_dois)} 个DOIs，"
            f"已有 {len(existing_dois)} 个，缺失 {len(missing_dois)} 个"
        )
        
        return missing_dois
    
    def match_guideline_query_from_vector(
        self,
        query: str,
        vector_store: Any,
        db: Session,
        score_threshold: Optional[float] = None,
        top_k: Optional[int] = None,
        source_types: Optional[List[str]] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        从 guideline_querys 向量库中检索最匹配的问题，返回匹配详情和标准化 DOI 列表。

        流程：
        1. 在 guideline_querys 集合中做 top_k 相似度检索，按 score_threshold 过滤
        2. 仅保留得分最高的一条
        3. 根据 metadata.source_type 判断是 question 还是 sub_question
        4. 从 MySQL 获取对应 GuidelineQuestion 的 normalized_dois

        Returns:
            匹配详情字典（包含 source_type / score / 命中文本 / guideline_question_id /
            guideline_sub_question_id / normalized_dois）；如果未匹配或无 DOI 则返回 None
        """
        collection_name = "guideline_querys"
        try:
            threshold = (
                score_threshold
                if score_threshold is not None
                else settings.GUIDELINE_QUERY_MATCH_THRESHOLD
            )
            k = top_k if top_k is not None else settings.GUIDELINE_QUERY_MATCH_TOP_K

            results = vector_store.similarity_search_with_score(
                doc_type=collection_name,
                query=query,
                k=k,
                score_threshold=threshold,
            )

            if source_types:
                source_type_set = {s.strip() for s in source_types if s and s.strip()}
                if source_type_set:
                    results = [
                        (doc, score)
                        for doc, score in results
                        if (doc.metadata or {}).get("source_type") in source_type_set
                    ]

            if not results:
                logger.info(
                    f"guideline_querys 向量匹配未命中（threshold={threshold}, query={query[:60]}）"
                )
                return None

            best_doc, best_score = max(results, key=lambda x: x[1])
            metadata = best_doc.metadata or {}
            source_type = metadata.get("source_type")

            logger.info(
                f"guideline_querys 向量匹配命中: score={best_score:.4f}, "
                f"source_type={source_type}, text={best_doc.page_content[:60]}"
            )

            dois_json: Optional[str] = None
            guideline_question_id: Optional[int] = None
            guideline_sub_question_id: Optional[int] = None

            if source_type == "question":
                gq_id = metadata.get("guideline_question_id")
                if gq_id is not None:
                    guideline_question_id = int(gq_id)
                    row = db.query(GuidelineQuestion.normalized_dois).filter(
                        GuidelineQuestion.id == guideline_question_id
                    ).first()
                    if row:
                        dois_json = row[0]

            elif source_type == "sub_question":
                gsq_id = metadata.get("guideline_sub_question_id")
                if gsq_id is not None:
                    guideline_sub_question_id = int(gsq_id)
                    parent_question_id = metadata.get("parent_question_id")
                    if parent_question_id is not None:
                        guideline_question_id = int(parent_question_id)
                        row = db.query(GuidelineQuestion.normalized_dois).filter(
                            GuidelineQuestion.id == guideline_question_id
                        ).first()
                        if row:
                            dois_json = row[0]
                    else:
                        row = (
                            db.query(GuidelineQuestion.id, GuidelineQuestion.normalized_dois)
                            .join(
                                GuidelineSubQuestion,
                                GuidelineSubQuestion.question_id == GuidelineQuestion.id,
                            )
                            .filter(GuidelineSubQuestion.id == guideline_sub_question_id)
                            .first()
                        )
                        if row:
                            guideline_question_id = int(row[0])
                            dois_json = row[1]

            if dois_json:
                parsed = json.loads(dois_json)
                if isinstance(parsed, list) and parsed:
                    normalized = normalize_dois(parsed)
                    logger.info(
                        f"guideline_querys 匹配成功，获取到 {len(normalized)} 个标准化DOIs"
                    )
                    return {
                        "source_type": source_type,
                        "score": best_score,
                        "matched_question_text": best_doc.page_content,
                        "guideline_question_id": guideline_question_id,
                        "guideline_sub_question_id": guideline_sub_question_id,
                        "normalized_dois": normalized,
                    }

            logger.warning(
                f"guideline_querys 匹配命中但未获取到有效DOIs: source_type={source_type}"
            )
            return None

        except Exception as e:
            logger.error(f"guideline_querys 向量匹配失败: {e}", exc_info=True)
            return None

    def retrieve_and_merge_cached_dois(
        self,
        question: str,
        doc_results: List[Dict[str, Any]],
        retriever: Any,  # HybridRetriever (包含 vector_store)
        db: Session,
        result_filter_threshold: Optional[float] = None,
        sparse_retrieval_method: Optional[str] = None,
        override_cached_dois: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """
        使用缓存DOIs批量查询向量库并合并到doc_results中
        
        流程：
        1. 获取缓存问题对应的DOIs列表
        2. 找出在doc_results中不存在的DOIs
        3. 使用这些DOIs查询articles_metadata表，获取analysis_type和doc_type
        4. 根据doc_type解析search_type（summary/research/guideline）
        5. 构建集合名（{search_type}_{analysis_type}）
        6. 按集合分组，批量查询向量库
        7. 合并结果到doc_results
        
        Args:
            question: 查询问题
            doc_results: 已有的检索结果列表
            retriever: 向量库检索器（HybridRetriever）
            db: 数据库会话
            result_filter_threshold: 结果过滤阈值
            sparse_retrieval_method: 稀疏检索方法
            override_cached_dois: 外部提供的标准化 DOI 列表（来自向量匹配等），
                                  如果提供则跳过内部缓存查询直接使用
            
        Returns:
            更新后的doc_results列表
        """
        # 1. 获取缺失的DOIs
        if override_cached_dois is not None:
            all_dois = normalize_dois(override_cached_dois)
            existing_dois_set: Set[str] = {
                normalize_doi(r.get('doi', '')) for r in doc_results if r.get('doi')
            }
            missing_dois = [d for d in all_dois if d and d not in existing_dois_set]
            if not missing_dois:
                logger.info("没有缺失的DOIs（override），无需补充检索")
                return doc_results
            logger.info(
                f"使用 override DOIs: 共 {len(all_dois)} 个，缺失 {len(missing_dois)} 个"
            )
        else:
            missing_dois = self.get_missing_dois(question, doc_results)
            if not missing_dois:
                logger.info("没有缺失的DOIs，无需补充检索")
                return doc_results
        
        logger.info(f"开始为 {len(missing_dois)} 个缺失的DOIs进行批量检索...")

        normalized_missing_dois = normalize_dois(missing_dois)
        
        # 2. 批量查询articles_metadata表
        articles = db.query(ArticlesMetadata).filter(
            ArticlesMetadata.doi.in_(normalized_missing_dois)
        ).all()
        
        if not articles:
            logger.warning(f"在articles_metadata表中未找到任何缺失的DOIs")
            return doc_results
        
        logger.info(f"在articles_metadata表中找到 {len(articles)} 条记录")
        
        # 3. 构建DOI到元数据的映射，并按集合分组
        # 集合名格式：{search_type}_{analysis_type}
        collection_groups: Dict[str, List[str]] = {}  # collection_name -> [dois]
        doi_to_article: Dict[str, ArticlesMetadata] = {}  # doi -> article
        doi_to_analysis_type: Dict[str, str] = {}  # doi -> analysis_type_str
        
        for article in articles:
            doi = normalize_doi(article.doi)
            if not doi:
                continue
            
            analysis_type = article.analysis_type
            if not analysis_type:
                continue
            
            # 将AnalysisType枚举转换为字符串
            analysis_type_str = analysis_type.value if isinstance(analysis_type, AnalysisType) else str(analysis_type)
            
            # 保存DOI到article和analysis_type的映射
            doi_to_article[doi] = article
            doi_to_analysis_type[doi] = analysis_type_str
            
            # 根据doc_type解析search_type
            doc_type = article.doc_type or ""
            if doc_type == "Summary of evidence":
                search_type = "summary"
            elif doc_type == "Reliable guideline":
                search_type = "guideline"
            elif doc_type == "Reliable research":
                search_type = "research"
            else:
                # 默认使用research
                logger.debug(f"未知的doc_type: {doc_type}，默认使用research")
                search_type = "research"
            
            # 构建集合名
            collection_name = f"{search_type}_{analysis_type_str}"
            
            if collection_name not in collection_groups:
                collection_groups[collection_name] = []
            collection_groups[collection_name].append(doi)
        
        logger.info(f"按集合分组完成，共 {len(collection_groups)} 个集合")
        
        # 4. 对每个集合进行批量查询（使用 ChromaDB 的 $in 操作符，直接根据 DOI 查询）
        additional_results = []
        
        for collection_name, dois in collection_groups.items():
            dois = normalize_dois(dois)
            logger.info(f"查询集合 {collection_name}，共 {len(dois)} 个DOIs")
            
            try:
                # 使用 ChromaDB 的 $in 操作符批量查询所有 DOI
                if len(dois) == 1:
                    where_filter = {"doi": dois[0]}
                else:
                    where_filter = {"doi": {"$in": dois}}
                
                # 直接使用 vector_store 的 get_by_where 方法，不需要 query 向量
                vector_store = retriever.vector_store
                results = vector_store.get_by_where(
                    doc_type=collection_name,
                    where=where_filter,
                    include_documents=True,
                    include_metadatas=True,
                    include_embeddings=False
                )
                
                logger.info(f"集合 {collection_name} 查询到 {len(results)} 个区块")
                
                # 将结果转换为统一格式，并按 DOI 分组（每个 DOI 只取一个区块）
                # 优先选择 paragraph_index=0, chunk_index=0 的区块（通常是摘要）
                doi_to_result: Dict[str, Dict[str, Any]] = {}
                
                for item in results:
                    metadata = item.get("metadata", {})
                    document = item.get("document", "")
                    doi = normalize_doi(metadata.get("doi", ""))
                    
                    if not doi or doi not in dois:
                        continue
                    
                    # 如果该 DOI 还没有结果，或者当前结果更优先（paragraph_index=0, chunk_index=0）
                    if doi not in doi_to_result:
                        doi_to_result[doi] = {
                            'doi': doi,
                            'analysis_type': doi_to_analysis_type.get(doi, ""),
                            'paragraph_text': document,
                            'score': 1.0,  # 直接查询的结果，设置默认分数为 1.0
                            'doc_title': '',
                            'doc_name': metadata.get('doc_name'),
                            'doc_type': metadata.get('doc_type'),
                            'paragraph_index': metadata.get('paragraph_index'),
                            'chunk_index': metadata.get('chunk_index')
                        }
                    else:
                        # 如果已有结果，优先选择 paragraph_index=0, chunk_index=0 的区块
                        current_result = doi_to_result[doi]
                        current_p_idx = current_result.get('paragraph_index', 999)
                        current_c_idx = current_result.get('chunk_index', 999)
                        new_p_idx = metadata.get('paragraph_index', 999)
                        new_c_idx = metadata.get('chunk_index', 999)
                        
                        if (new_p_idx < current_p_idx) or (new_p_idx == current_p_idx and new_c_idx < current_c_idx):
                            doi_to_result[doi] = {
                                'doi': doi,
                                'analysis_type': doi_to_analysis_type.get(doi, ""),
                                'paragraph_text': document,
                                'score': 1.0,
                                'doc_title': '',
                                'doc_name': metadata.get('doc_name'),
                                'doc_type': metadata.get('doc_type'),
                                'paragraph_index': new_p_idx,
                                'chunk_index': new_c_idx
                            }
                
                # 从 articles_metadata 中补充其他信息
                for doi, result in doi_to_result.items():
                    article = doi_to_article.get(doi)
                    if article:
                        result['doc_title'] = article.title or ""
                        if not result.get('doc_name'):
                            result['doc_name'] = article.doc_name
                        if not result.get('doc_type'):
                            result['doc_type'] = article.doc_type
                    
                    additional_results.append(result)
                    logger.debug(f"为DOI {doi} 找到结果")
                
            except Exception as e:
                logger.error(f"查询集合 {collection_name} 失败: {e}", exc_info=True)
                continue
        
        logger.info(f"批量检索完成，新增 {len(additional_results)} 个结果")
        
        # 5. 合并结果到doc_results
        # 去重：如果additional_results中有与doc_results相同的DOI，则跳过
        existing_dois = {normalize_doi(r.get('doi', '')) for r in doc_results if r.get('doi')}
        
        merged_results = list(doc_results)  # 复制原有结果
        
        for result in additional_results:
            doi = normalize_doi(result.get('doi', ''))
            result['doi'] = doi
            if doi and doi not in existing_dois:
                merged_results.append(result)
                existing_dois.add(doi)
        
        logger.info(
            f"合并完成：原有 {len(doc_results)} 个结果，"
            f"新增 {len(additional_results)} 个结果，"
            f"最终 {len(merged_results)} 个结果"
        )
        
        return merged_results

