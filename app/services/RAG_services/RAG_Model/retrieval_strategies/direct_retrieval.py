"""
直接检索策略

最简单的检索方式：直接使用扩展后的问题进行向量检索
"""
from typing import List, Dict, Any, Optional
from sqlalchemy.orm import Session
import logging
import time

from .base_strategy import RetrievalStrategy
from app.services.RAG_services.RAG_Model.reranking.bge_reranker_layerwise import BGERerankerLayerWise

logger = logging.getLogger(__name__)


class DirectRetrievalStrategy(RetrievalStrategy):
    """
    直接检索策略

    使用扩展后的问题直接进行向量检索，不做额外的多路召回处理
    同时批量获取文档的抽取结果，保存在结果中供后续使用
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
        执行直接检索

        Args:
            query: 原始查询问题（未使用，保留以保持接口一致性）
            expanded_query: 扩展后的查询问题（用于向量检索）
            analysis_type: 分析类型（用于文档抽取）
            collection_name: 向量库名称
            where: 元数据过滤条件
            db: 数据库会话（用于文档抽取）
            **kwargs: 其他参数（如 top_k_sentences, result_filter_threshold）

        Returns:
            检索结果列表，每个结果包含抽取结果信息（如果可用）
        """
        top_k_sentences = kwargs.get('top_k_sentences', 100)
        result_filter_threshold = kwargs.get('result_filter_threshold', None)
        sparse_retrieval_method = kwargs.get('sparse_retrieval_method', None)

        logger.info(f"使用直接检索策略，查询返回{top_k_sentences}个数据: {expanded_query[:100]}...")

        results = self.retriever.retrieve(
            query=expanded_query,
            doc_types=[collection_name],
            top_k_sentences=top_k_sentences,
            where=where,
            result_filter_threshold=result_filter_threshold,
            sparse_retrieval_method=sparse_retrieval_method
        )

        logger.info(f"直接检索得到 {len(results)} 个结果")
        # rerank（可选）：策略层只负责构造 pairs 并排序；top_k 截断与 batch 已内置在 reranker 内部
        disable_rerank = bool(kwargs.get("disable_rerank", False))
        reranker_to_use = kwargs.get("reranker_override") or getattr(self, "reranker", None)
        if reranker_to_use is not None and not disable_rerank and results:
            try:
                # 保留原始分数（便于 debug/回退/二级排序）
                for r in results:
                    if "retrieval_score" not in r:
                        r["retrieval_score"] = r.get("score", 0.0)

                # reranker 的 top_k 截断依赖输入顺序：要求 pairs 按初检分数从高到低排列
                results.sort(key=lambda x: float(x.get("retrieval_score", 0.0) or 0.0), reverse=True)

                pairs = [(query, (r.get("paragraph_text") or "")) for r in results]
                # 多集合并行检索时，多个线程共用同一 reranker 实例，其内部 _infer_lock 会串行化推理，
                # 因此墙钟时间 ≈ 各集合 rerank 时间之和。传 top_k 可只对前 N 条打分以降低单次耗时。
                # reranker_override 时使用池内实例，实现真正并行 rerank。
                rerank_top_k = kwargs.get("rerank_top_k")
                scores = reranker_to_use.compute_scores(
                    pairs,
                    normalize=True,
                    top_k=rerank_top_k,
                )

                for r, s in zip(results, scores):
                    r["rerank_score"] = float(s)
                    # 最终分数使用 rerank 分数
                    r["score"] = float(s)

                # rerank 阶段的分数过滤：低于阈值视为无效证据（仅在 rerank 生效时执行）
                rerank_threshold = 0.5
                before_count = len(results)
                results = [
                    r for r in results
                    if float(r.get("rerank_score", float("-inf"))) >= rerank_threshold
                ]
                if len(results) != before_count:
                    logger.info(
                        f"rerank过滤：阈值={rerank_threshold} {before_count}->{len(results)}"
                    )

                results.sort(
                    key=lambda x: (
                        float(x.get("rerank_score", float("-inf"))),
                        float(x.get("retrieval_score", 0.0) or 0.0),
                    ),
                    reverse=True,
                )
                logger.info(
                    f"rerank完成：候选={len(results)} "
                    f"top_k={getattr(reranker_to_use, 'rerank_top_k', None)} "
                    f"mode={kwargs.get('rerank_mode', None)}"
                )
            except Exception as e:
                logger.warning(f"rerank失败，回退到原始排序: {e} for ", exc_info=True)

        #
        # 批量获取文档抽取结果（如果文档抽取器可用）
        if self.document_extractor and results:
            # 收集所有候选区块的信息
            t_doc_cache0 = time.perf_counter()
            candidate_info = []
            for result in results:
                doi = result.get('doi', '')
                doc_abstract = result.get('paragraph_text', '')

                if doi and doc_abstract:
                    candidate_info.append({
                        'doi': doi,
                        'abstract': doc_abstract,
                        'result': result
                    })

            if candidate_info:
                # 优先按 DOI 批量命中缓存（避免把超长 paragraph_text 当查询条件传给 MySQL）
                # 去重 DOI（保序）
                unique_dois = []
                seen = set()
                for info in candidate_info:
                    d = info.get('doi')
                    if d and d not in seen:
                        seen.add(d)
                        unique_dois.append(d)

                cached_by_doi: Dict[str, Optional[List[Dict[str, Any]]]] = {}
                if db is not None and unique_dois:
                    try:
                        t0 = time.perf_counter()
                        cached_by_doi = self.document_extractor.batch_get_extractions_by_dois(
                            dois=unique_dois,
                            analysis_type=analysis_type,
                            db=db
                        )
                        t1 = time.perf_counter()
                        cache_hit_count = sum(1 for v in cached_by_doi.values() if v is not None)
                        logger.info(
                            f"按DOI批量获取文档抽取结果: {cache_hit_count}/{len(unique_dois)} 个命中缓存，耗时 {t1 - t0:.3f}s"
                        )
                    except Exception as e:
                        logger.warning(f"按DOI批量获取文档抽取结果失败，将回退到逐个查询: {e}")
                        cached_by_doi = {d: None for d in unique_dois}
                else:
                    # 无 db 或无 doi：后续会逐个抽取（extract_document 会自行走缓存）
                    cached_by_doi = {d: None for d in unique_dois}

                # 对于 DOI 未命中但有 DOI 信息的候选：尝试按 abstract/hash 批量命中，并把 DOI 回填写入 MySQL
                if db is not None and unique_dois:
                    miss_doi_to_abstract: Dict[str, str] = {}
                    for info in candidate_info:
                        doi = info.get("doi")
                        if not doi:
                            continue
                        if cached_by_doi.get(doi) is not None:
                            continue
                        # 仅取每个 doi 的第一个文本用于回填（保序）
                        if doi not in miss_doi_to_abstract and info.get("abstract"):
                            miss_doi_to_abstract[doi] = info["abstract"]

                    if miss_doi_to_abstract:
                        try:
                            abstracts_miss = list(miss_doi_to_abstract.values())
                            # 仅对未命中部分做按 abstract/hash 的批量查询（数量通常远小于 150）
                            t0 = time.perf_counter()
                            cached_by_abstract = self.document_extractor.batch_get_extractions_by_abstracts(
                                abstracts=abstracts_miss,
                                analysis_type=analysis_type,
                                dois=list(miss_doi_to_abstract.keys()),
                                db=db
                            )
                            t1 = time.perf_counter()

                            # 将按 abstract 命中的结果回填到 cached_by_doi
                            doi_to_abstract_hit: Dict[str, str] = {}
                            for doi, abstract in miss_doi_to_abstract.items():
                                hit = cached_by_abstract.get(abstract)
                                if hit:
                                    cached_by_doi[doi] = hit
                                    doi_to_abstract_hit[doi] = abstract

                            # 将这些命中的记录批量写回 MySQL（回填 doi）
                            if doi_to_abstract_hit:
                                t2 = time.perf_counter()
                                updated_rows = self.document_extractor.backfill_doc_extraction_dois_by_abstracts(
                                    doi_to_abstract=doi_to_abstract_hit,
                                    analysis_type=analysis_type,
                                    db=db
                                )
                                t3 = time.perf_counter()
                                logger.info(f"按abstract命中后回填DOI完成，更新行数: {updated_rows}")
                                logger.info(f"按abstract批量命中耗时 {t1 - t0:.3f}s，回填DOI耗时 {t3 - t2:.3f}s")
                        except Exception as e:
                            logger.warning(f"按abstract回退命中并回填DOI失败（将继续逐个抽取）: {e}")

                # 对于缓存中没有的，进行逐个抽取
                for info in candidate_info:
                    abstract = info['abstract']
                    doi = info['doi']
                    result = info['result']

                    doc_extractions = cached_by_doi.get(doi)

                    if not doc_extractions:
                        # 尝试从结果中获取标题
                        doc_title = result.get('doc_title', '')
                        logger.debug(f"缓存中未找到抽取结果，开始抽取（DOI: {doi}, {analysis_type}）...")
                        try:
                            t0 = time.perf_counter()
                            doc_extractions = self.document_extractor.extract_document(
                                title=doc_title,
                                abstract=abstract,
                                doi=doi,
                                analysis_type=analysis_type,
                                use_cache=True,
                                db=db
                            )
                            t1 = time.perf_counter()
                            if t1 - t0 >= 2.0:
                                logger.info(f"逐个抽取耗时较长: doi={doi}, analysis_type={analysis_type}, cost={t1 - t0:.3f}s")
                        except Exception as e:
                            logger.warning(f"抽取文档失败（DOI: {doi}）: {e}")
                            doc_extractions = None

                    # 将抽取结果保存到结果中（保存整个列表）
                    if doc_extractions and isinstance(doc_extractions, list):
                        # 确保是列表格式，保存整个列表
                        result['_doc_extraction'] = doc_extractions
                    elif doc_extractions:
                        # 如果不是列表，转换为列表
                        result['_doc_extraction'] = [doc_extractions] if doc_extractions else []
                    else:
                        result['_doc_extraction'] = []

            total_doc_cache = time.perf_counter() - t_doc_cache0
            if total_doc_cache >= 2.0:
                logger.info(
                    f"文档抽取缓存/回填总耗时: analysis_type={analysis_type}, candidates={len(candidate_info)}, "
                    f"unique_dois={len(set(i.get('doi') for i in candidate_info if i.get('doi')))}, "
                    f"total={total_doc_cache:.3f}s"
                )

        return results

