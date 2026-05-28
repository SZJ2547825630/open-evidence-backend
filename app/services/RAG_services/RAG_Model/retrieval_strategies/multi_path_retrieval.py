"""
多路召回检索策略

使用扩展后问题召回 + 基于抽取结果的多路召回
"""
from typing import List, Dict, Any, Optional
from sqlalchemy.orm import Session
import logging
from concurrent.futures import as_completed
import hashlib

from .base_strategy import RetrievalStrategy
from ..concurrency import shared_executor

logger = logging.getLogger(__name__)


class MultiPathRetrievalStrategy(RetrievalStrategy):
    """
    多路召回检索策略
    
    流程：
    1. 使用扩展后的问题进行主召回，得到候选区块
    2. 获取问题的抽取结果（P、I、C等）
    3. 使用各个字段分别进行多路召回
    4. 对候选区块进行过滤和排序（P路必须存在，其他路匹配数量排序）
    """
    
    def retrieve(
        self,
        query: str,
        expanded_query: str,
        analysis_type: str,
        collection_name: str,
        where: Optional[Dict[str, Any]] = None,
        db: Optional[Session] = None,
        **kwargs
    ) -> List[Dict[str, Any]]:
        """
        执行多路召回检索
        
        Args:
            query: 原始问题（用于获取问题抽取结果，不用于向量检索）
            expanded_query: 扩展后的问题（用于向量检索）
            analysis_type: 分析类型（"PICO", "PI-Co", "PCC"）
            collection_name: 向量库名称
            where: 元数据过滤条件
            db: 数据库会话
            **kwargs: 其他参数
            
        Returns:
            排序后的检索结果列表
        """
        logger.info(f"开始多路召回（{analysis_type}）...")
        
        # 获取参数
        # top_k_sentences = kwargs.get('top_k_sentences', 200)
        result_filter_threshold = kwargs.get('result_filter_threshold', None)
        sparse_retrieval_method = kwargs.get('sparse_retrieval_method', None)
        disable_rerank = bool(kwargs.get("disable_rerank", False))
        
        # 1. 使用直接检索策略进行主召回，得到候选区块（同时获取文档抽取结果）
        from .direct_retrieval import DirectRetrievalStrategy
        direct_strategy = DirectRetrievalStrategy(
            retriever=self.retriever,
            query_expander=self.query_expander,
            document_extractor=self.document_extractor,
            reranker=getattr(self, "reranker", None),
        )
        
        # 主召回阶段不做 rerank，后续在候选池合并后统一进行一次 rerank
        local_kwargs = dict(kwargs)
        local_kwargs["disable_rerank"] = True
        candidate_results = direct_strategy.retrieve(
            query=query,
            expanded_query=expanded_query,
            analysis_type=analysis_type,
            collection_name=collection_name,
            where=where,
            db=db,
            **local_kwargs
        )
        
        logger.info(f"主召回（扩展后问题）得到 {len(candidate_results)} 个候选区块")
        
        # 2. 获取抽取结果（P、I、C等）
        extraction_list = self.get_extraction_for_analysis_type(query, analysis_type, db=db)
        logger.info(f"获取{analysis_type}抽取结果  ：{extraction_list}")
        if not extraction_list or len(extraction_list) == 0:
            logger.warning(f"无法获取 {analysis_type} 的抽取结果，回退到直接召回")
            return candidate_results
        
        # 使用第一个抽取结果（保持向后兼容）
        extraction = extraction_list[0]
        logger.info(f"获取到抽取结果: {extraction}")
        
        # 3. 根据analysis_type确定要使用的抽取字段
        if analysis_type == "PICO":
            path_fields = ["P", "I", "C"]
        elif analysis_type == "PI-Co":
            path_fields = ["P", "I", "Co"]
        elif analysis_type == "PCC":
            path_fields = ["P", "Concept", "Context"]
        else:
            logger.warning(f"未知的analysis_type: {analysis_type}，回退到直接召回")
            return candidate_results
        
        # 4. 使用各个字段分别进行多路召回（串行版本，用于向后兼容）
        path_results = self._retrieve_paths_serial(
            extraction=extraction,
            path_fields=path_fields,
            collection_name=collection_name,
            where=where,
            result_filter_threshold=result_filter_threshold,
            sparse_retrieval_method=sparse_retrieval_method
        )
        
        # 5. 构建DOI到结果的映射，用于快速查找（统一从 result 或 metadata 取 DOI，保证 make_key 一致）
        def get_result_doi(result: Dict[str, Any]) -> str:
            """获取结果的 DOI（优先顶层 doi，否则 metadata.doi）"""
            return (result.get('doi') or result.get('metadata', {}).get('doi') or '').strip()
        
        # P路召回结果的DOI集合（用于过滤）
        p_path_dois = set()
        if "P" in path_results:
            for result in path_results["P"]:
                doi = get_result_doi(result)
                if doi:
                    p_path_dois.add(doi)
        
        # 其他路召回结果的DOI集合（用于排序）
        # 使用DOI作为键，因为用户要求的是"DOI相同的"文本
        other_path_results_by_doi = {}
        for field in path_fields:
            if field == "P":
                continue
            for result in path_results.get(field, []):
                doi = get_result_doi(result)
                if doi:
                    if doi not in other_path_results_by_doi:
                        other_path_results_by_doi[doi] = set()
                    other_path_results_by_doi[doi].add(field)
        
        return self._filter_and_rank_results(
            candidate_results=candidate_results,
            path_results=path_results,
            path_fields=path_fields,
            query=query,
            disable_rerank=disable_rerank,
        )
    
    def retrieve_parallel(
        self,
        query: str,
        expanded_query: str,
        analysis_type: str,
        collection_name: str,
        where: Optional[Dict[str, Any]] = None,
        db: Optional[Session] = None,
        **kwargs
    ) -> List[Dict[str, Any]]:
        """
        并发版本的多路召回检索（用于并发检索场景）
        
        与 retrieve 方法的主要区别：
        1. 多路召回（P/I/C/Co）并行执行
        2. 数据库访问独立，使用批量查询
        
        Args:
            query: 原始问题（用于获取问题抽取结果，不用于向量检索）
            expanded_query: 扩展后的问题（用于向量检索）
            analysis_type: 分析类型（"PICO", "PI-Co", "PCC"）
            collection_name: 向量库名称
            where: 元数据过滤条件
            db: 数据库会话（可选，如果为None会创建独立的会话）
            **kwargs: 其他参数
            
        Returns:
            排序后的检索结果列表
        """
        # 重要保护：当全局并发开关关闭时，任何“并发版本”调用都必须降级为串行，
        # 避免在串行模式下仍触发线程池/semaphore（例如被误调用或未来代码调整导致绕过外层判断）。
        use_parallel = bool(getattr(getattr(self.retriever, "config", None), "enable_parallel_retrieval", False))
        if not use_parallel:
            logger.info("并行检索已禁用，multi_path 将使用串行多路召回（忽略 retrieve_parallel 调用）")
            return self.retrieve(
                query=query,
                expanded_query=expanded_query,
                analysis_type=analysis_type,
                collection_name=collection_name,
                where=where,
                db=db,
                **kwargs
            )

        logger.info(f"开始并发多路召回（{analysis_type}）...")
        
        # 获取参数
        result_filter_threshold = kwargs.get('result_filter_threshold', None)
        sparse_retrieval_method = kwargs.get('sparse_retrieval_method', None)
        disable_rerank = bool(kwargs.get("disable_rerank", False))
        
        # 1. 使用直接检索策略进行主召回，得到候选区块
        from .direct_retrieval import DirectRetrievalStrategy
        direct_strategy = DirectRetrievalStrategy(
            retriever=self.retriever,
            query_expander=self.query_expander,
            document_extractor=self.document_extractor,
            reranker=getattr(self, "reranker", None),
        )
        
        # 主召回阶段不做 rerank，后续在候选池合并后统一进行一次 rerank
        local_kwargs = dict(kwargs)
        local_kwargs["disable_rerank"] = True
        candidate_results = direct_strategy.retrieve(
            query=query,
            expanded_query=expanded_query,
            analysis_type=analysis_type,
            collection_name=collection_name,
            where=where,
            db=db,
            **local_kwargs
        )
        
        logger.info(f"主召回（扩展后问题）得到 {len(candidate_results)} 个候选区块")
        
        # 2. 获取抽取结果（P、I、C等）
        extraction_list = self.get_extraction_for_analysis_type(query, analysis_type, db=db)
        logger.info(f"获取{analysis_type}抽取结果  ：{extraction_list}")
        if not extraction_list or len(extraction_list) == 0:
            logger.warning(f"无法获取 {analysis_type} 的抽取结果，回退到直接召回")
            return candidate_results
        
        # 使用第一个抽取结果（保持向后兼容）
        extraction = extraction_list[0]
        logger.info(f"获取到抽取结果: {extraction}")
        
        # 3. 根据analysis_type确定要使用的抽取字段
        if analysis_type == "PICO":
            path_fields = ["P", "I", "C"]
        elif analysis_type == "PI-Co":
            path_fields = ["P", "I", "Co"]
        elif analysis_type == "PCC":
            path_fields = ["P", "Concept", "Context"]
        else:
            logger.warning(f"未知的analysis_type: {analysis_type}，回退到直接召回")
            return candidate_results
        
        # 4. 并发执行多路召回（P/I/C/Co并行）
        path_results = self._retrieve_paths_parallel(
            extraction=extraction,
            path_fields=path_fields,
            collection_name=collection_name,
            where=where,
            result_filter_threshold=result_filter_threshold,
            sparse_retrieval_method=sparse_retrieval_method
        )
        
        # 5-7. 构建DOI映射、过滤和排序（与串行版本相同）
        return self._filter_and_rank_results(
            candidate_results=candidate_results,
            path_results=path_results,
            path_fields=path_fields,
            query=query,
            disable_rerank=disable_rerank,
        )
    
    def _retrieve_paths_serial(
        self,
        extraction: Dict[str, Any],
        path_fields: List[str],
        collection_name: str,
        where: Optional[Dict[str, Any]],
        result_filter_threshold: Optional[float],
        sparse_retrieval_method: Optional[str]
    ) -> Dict[str, List[Dict[str, Any]]]:
        """
        串行执行多路召回（向后兼容）
        """
        path_results = {}
        for field in path_fields:
            field_value = extraction.get(field)
            if not field_value or not field_value.strip():
                logger.debug(f"字段 {field} 为空，跳过该路召回")
                path_results[field] = []
                continue
            
            logger.info(f"使用 {field} 进行召回: {field_value[:100]}...")
            try:
                field_results = self.retriever.retrieve(
                    query=field_value,
                    doc_types=[collection_name],
                    top_k_sentences=150,
                    where=where,
                    result_filter_threshold=result_filter_threshold,
                    sparse_retrieval_method=sparse_retrieval_method
                )
                path_results[field] = field_results
                logger.info(f"{field} 路召回得到 {len(field_results)} 个结果")
            except Exception as e:
                logger.error(f"{field} 路召回失败: {e}")
                path_results[field] = []
        return path_results
    
    def _retrieve_paths_parallel(
        self,
        extraction: Dict[str, Any],
        path_fields: List[str],
        collection_name: str,
        where: Optional[Dict[str, Any]],
        result_filter_threshold: Optional[float],
        sparse_retrieval_method: Optional[str]
    ) -> Dict[str, List[Dict[str, Any]]]:
        """
        并发执行多路召回（P/I/C/Co并行）
        
        所有字段的检索并行执行，提高效率
        """
        # 重要保护：串行模式下禁止触发线程池/semaphore
        use_parallel = bool(getattr(getattr(self.retriever, "config", None), "enable_parallel_retrieval", False))
        if not use_parallel:
            return self._retrieve_paths_serial(
                extraction=extraction,
                path_fields=path_fields,
                collection_name=collection_name,
                where=where,
                result_filter_threshold=result_filter_threshold,
                sparse_retrieval_method=sparse_retrieval_method
            )

        path_results = {}
        
        # 准备检索任务
        retrieval_tasks = []
        for field in path_fields:
            field_value = extraction.get(field)
            if not field_value or not field_value.strip():
                logger.debug(f"字段 {field} 为空，跳过该路召回")
                path_results[field] = []
                continue
            
            retrieval_tasks.append({
                'field': field,
                'field_value': field_value
            })
        
        if not retrieval_tasks:
            return path_results
        
        # 并发执行多路召回
        logger.info(f"并发执行 {len(retrieval_tasks)} 路召回: {[t['field'] for t in retrieval_tasks]}")
        
        def retrieve_single_path(task: Dict[str, Any]) -> tuple:
            """单个字段的检索任务"""
            field = task['field']
            field_value = task['field_value']
            
            try:
                logger.info(f"使用 {field} 进行召回: {field_value[:100]}...")
                field_results = self.retriever.retrieve(
                    query=field_value,
                    doc_types=[collection_name],
                    top_k_sentences=150,
                    where=where,
                    result_filter_threshold=result_filter_threshold,
                    sparse_retrieval_method=sparse_retrieval_method
                )
                logger.info(f"{field} 路召回得到 {len(field_results)} 个结果")
                return (field, field_results)
            except Exception as e:
                logger.error(f"{field} 路召回失败: {e}")
                return (field, [])
        
        # 使用共享线程池并发执行，避免创建嵌套线程池
        max_workers = self.retriever.config.max_retrieval_workers

        future_to_task = {
            shared_executor.submit(
                retrieve_single_path,
                task,
                max_workers=max_workers
            ): task
            for task in retrieval_tasks
        }

        for future in as_completed(future_to_task):
            field, field_results = future.result()
            path_results[field] = field_results
        
        return path_results
    
    def _filter_and_rank_results(
        self,
        candidate_results: List[Dict[str, Any]],
        path_results: Dict[str, List[Dict[str, Any]]],
        path_fields: List[str],
        query: Optional[str] = None,
        disable_rerank: bool = False,
    ) -> List[Dict[str, Any]]:
        """
        过滤和排序结果（公共方法，串行和并发版本共用）
        """
        text_hash_cache: Dict[str, str] = {}
        def make_key(item: Dict[str, Any]) -> str:
            doi = (item.get('doi') or item.get('metadata', {}).get('doi') or '').strip()
            if doi:
                return doi
            paragraph_text = item.get('paragraph_text', '') or ''
            text_hash = item.get('paragraph_text_hash')
            if not text_hash:
                if paragraph_text in text_hash_cache:
                    text_hash = text_hash_cache[paragraph_text]
                else:
                    text_hash = hashlib.md5(paragraph_text.encode('utf-8')).hexdigest() if paragraph_text else ''
                    text_hash_cache[paragraph_text] = text_hash
                # 回填到 item，避免后续重复计算
                if text_hash:
                    item['paragraph_text_hash'] = text_hash
            return text_hash

        # 5. 构建DOI到结果的映射，用于快速查找（统一从 result 或 metadata 取 DOI，保证 make_key 一致）
        def get_result_doi(result: Dict[str, Any]) -> str:
            """获取结果的 DOI（优先顶层 doi，否则 metadata.doi）"""
            return (result.get('doi') or result.get('metadata', {}).get('doi') or '').strip()
        
        # P路召回结果的DOI集合（用于过滤）
        p_path_dois = set()
        if "P" in path_results:
            for result in path_results["P"]:
                doi = get_result_doi(result)
                if doi:
                    p_path_dois.add(doi)
        
        # 其他路召回结果的DOI集合（用于排序）
        other_path_results_by_doi = {}
        for field in path_fields:
            if field == "P":
                continue
            for result in path_results.get(field, []):
                doi = get_result_doi(result)
                if doi:
                    if doi not in other_path_results_by_doi:
                        other_path_results_by_doi[doi] = set()
                    other_path_results_by_doi[doi].add(field)
        
        # 6. 构建候选池（主召回 + 多路召回 union 去重）
        union_by_key: Dict[str, Dict[str, Any]] = {}
        in_main = set()
        for item in candidate_results:
            k = make_key(item)
            if k:
                existing = union_by_key.get(k)
                if existing is None:
                    union_by_key[k] = item
                else:
                    score_new = float(item.get("retrieval_score", item.get("score", 0.0)) or 0.0)
                    score_old = float(existing.get("retrieval_score", existing.get("score", 0.0)) or 0.0)
                    if score_new > score_old:
                        union_by_key[k] = item
            in_main.add(k)
        for field, items in path_results.items():
            for item in items:
                k = make_key(item)
                if not k:
                    continue
                existing = union_by_key.get(k)
                if existing is None:
                    union_by_key[k] = item
                else:
                    score_new = float(item.get("retrieval_score", item.get("score", 0.0)) or 0.0)
                    score_old = float(existing.get("retrieval_score", existing.get("score", 0.0)) or 0.0)
                    if score_new > score_old:
                        union_by_key[k] = item

        # 7. 计算多路一致性特征并进行结构过滤（P 路必需）
        filtered = []
        for k, candidate in union_by_key.items():
            candidate_doi = get_result_doi(candidate)
            if not candidate_doi or candidate_doi not in p_path_dois:
                continue
            matched_paths = other_path_results_by_doi.get(candidate_doi, set())
            matched_count = len(matched_paths)
            if matched_count >= 2:
                priority = 2
            elif matched_count == 1:
                priority = 1
            else:
                priority = 0
            candidate['multi_path_priority'] = priority
            candidate['matched_paths'] = list(matched_paths)
            candidate['matched_count'] = matched_count
            filtered.append(candidate)

        # 兜底：对“仅命中 P 路”的候选保留少量（避免抽取误差导致错杀）
        fallback_keep = 8
        if filtered:
            p_only = [r for r in filtered if r.get('matched_count', 0) == 0]
            if p_only:
                p_only_sorted = sorted(
                    p_only,
                    key=lambda x: float(x.get('retrieval_score', x.get('score', 0.0)) or 0.0),
                    reverse=True,
                )
                keep_set = set(make_key(r) for r in p_only_sorted[:fallback_keep])
                filtered = [r for r in filtered if r.get('matched_count', 0) > 0 or make_key(r) in keep_set]

        logger.info(
            f"多路召回过滤后(结构过滤): {len(filtered)} 个结果 "
            f"(两路相同: {sum(1 for r in filtered if r.get('multi_path_priority') == 2)}, "
            f"一路相同: {sum(1 for r in filtered if r.get('multi_path_priority') == 1)}, "
            f"零路相同: {sum(1 for r in filtered if r.get('multi_path_priority') == 0)})"
        )

        # 8. 统一 rerank（使用原始 query，不使用 expanded_query）
        if getattr(self, "reranker", None) is not None and not disable_rerank and filtered and query:
            pairs = [(query, (r.get("paragraph_text") or "")) for r in filtered]
            scores = self.reranker.compute_scores(pairs, normalize=True)
            for r, s in zip(filtered, scores):
                r["rerank_score"] = float(s)
                r["score"] = float(s)

            # rerank 阈值过滤
            rerank_threshold = 0.5
            before_count = len(filtered)
            filtered = [
                r for r in filtered
                if float(r.get("rerank_score", float("-inf"))) >= rerank_threshold
            ]
            if len(filtered) != before_count:
                logger.info(
                    f"rerank过滤：阈值={rerank_threshold} {before_count}->{len(filtered)}"
                )

            # epsilon-lexicographic 排序
            epsilon = 0.05
            def bucket(x: Dict[str, Any]) -> int:
                score = float(x.get("rerank_score", float("-inf")))
                if epsilon <= 0:
                    return 0
                if score == float("-inf"):
                    return -10**9
                return int(score / epsilon)

            filtered.sort(
                key=lambda x: (
                    -bucket(x),
                    -int(x.get("multi_path_priority", 0)),
                    -int(x.get("matched_count", 0)),
                    -float(x.get("rerank_score", float("-inf"))),
                    -float(x.get("retrieval_score", x.get("score", 0.0)) or 0.0),
                )
            )
            return filtered

        # 未启用 rerank：保留原有排序（按多路一致性 + 初检分数）
        filtered.sort(
            key=lambda x: (
                -int(x.get('multi_path_priority', 0)),
                -float(x.get('matched_count', 0)),
                -float(x.get('score', 0.0)),
            )
        )
        return filtered
        
        # logger.info(
        #     f"多路召回过滤后: {len(filtered_and_ranked_results)} 个结果 "
        #     f"(两路相同: {sum(1 for r in filtered_and_ranked_results if r.get('multi_path_priority') == 2)}, "
        #     f"一路相同: {sum(1 for r in filtered_and_ranked_results if r.get('multi_path_priority') == 1)}, "
        #     f"零路相同: {sum(1 for r in filtered_and_ranked_results if r.get('multi_path_priority') == 0)})"
        # )
        #
        # # 7. 排序：先按优先级（两路相同 > 一路相同 > 零路相同），再按分数
        # filtered_and_ranked_results.sort(
        #     key=lambda x: (-x.get('multi_path_priority', 0), -x.get('score', 0.0))
        # )
        #
        # return filtered_and_ranked_results

