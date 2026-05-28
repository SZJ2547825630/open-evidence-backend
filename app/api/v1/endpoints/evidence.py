"""
证据检索相关端点
"""
from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session, selectinload
import json
import os
from pathlib import Path
from typing import Iterator, AsyncIterator, List, Optional, Dict, Any
import asyncio

from app.core.config import settings
from app.db.base import get_db
from app.models.guideline_question import GuidelineQuestion, GuidelineSubQuestion
from app.schemas.rag_data import (
    IndexLiteratureRequest,
    IndexEvidenceChunksRequest,
    IndexResponse,
    GuidelineQuestionsIndexUpdateResponse,
    GuidelineQuestionMatchRequest,
    GuidelineQuestionMatchSubQuestionsResponse,
    IndexTaskResponse,
    TaskStatusResponse,
    RetrieveEvidenceDocsRequest,
    RetrieveEvidenceDocsResponse,
    RetrieveEvidenceChunksRequest,
    RetrieveEvidenceChunksResponse,
    CompleteRetrieveRequest,
    CompleteRetrieveResponse,
    EvidenceDocResult,
    EvidenceChunkResult,
    DocumentWithEvidence,
    EvidenceGradingResponse,
    EvidenceGradingDocument,
    QueryExtractionRequest,
    QueryExtractionResponse,
    AnalysisType
)
from app.services.RAG_services.evidence_retriever_service import get_evidence_retriever
from app.services.RAG_services.RAG_Model.evidence_retriever import EvidenceRetriever
from app.services.evidence_recommend import (
    evidence_summary,
    evidence_recommend,
    evidence_summary_without_grade,
    evidence_recommend_without_grade,
    format_pico_extraction
)
from app.schemas.evidence_recommend import RecommendRequest
from app.services.task_manager import get_task_manager, TaskStatus
from sqlalchemy.orm import Session
import logging

logger = logging.getLogger(__name__)

router = APIRouter()


async def _stream_heartbeat_until_done(
    future: asyncio.Future,
    heartbeat_interval_seconds: float = 15.0
) -> AsyncIterator[str]:
    """
    在阻塞任务执行期间持续发送 SSE 心跳，避免客户端按空闲超时断开连接。
    使用带 data: 的 SSE 数据帧（而非注释帧），以便 Apifox 等客户端和代理
    将之视为“有数据”并重置读超时（否则常被 60s 读超时断开）。
    """
    while not future.done():
        # 必须发 data: 帧，部分客户端/代理只对“有数据”重置 60s 读超时
        yield "data: {\"event\":\"heartbeat\"}\n\n"
        await asyncio.sleep(heartbeat_interval_seconds)


@router.post("/index/literature", response_model=IndexTaskResponse, status_code=status.HTTP_202_ACCEPTED)
def index_literature(
    request: IndexLiteratureRequest,
    # db: Session = Depends(get_db),
    retriever: EvidenceRetriever = Depends(get_evidence_retriever)
):
    """
    索引文献到向量库（异步任务）

    从JSON文件读取文献元数据，验证DOI，同步到数据库，然后索引到向量库。
    任务将在后台执行，立即返回任务ID和状态。

    使用 GET /index/tasks/{task_id} 查询任务状态和结果。
    """
    try:
        # 转换分析类型
        analysis_types = None
        if request.analysis_types:
            analysis_types = [at.value for at in request.analysis_types]

        # 准备任务参数
        task_params = {
            "metadata_json_path": request.metadata_json_path,
            "doc_base_path": request.doc_base_path,
            "evidence_type": request.evidence_type,
            "analysis_types": analysis_types
        }

        # 定义任务执行函数
        def execute_index_literature(params: dict) -> dict:
            """执行索引文献任务"""
            # 创建新的数据库会话（因为原会话可能在线程中不可用）
            from app.db.base import SessionLocal
            task_db = SessionLocal()
            try:
                stats = retriever.index_literature(
                    metadata_json_path=params["metadata_json_path"],
                    doc_base_path=params.get("doc_base_path"),
                    evidence_type=params.get("evidence_type", "doc"),
                    db=task_db,
                    analysis_types=params.get("analysis_types")
                )
                return {"stats": stats}
            finally:
                task_db.close()

        # 提交任务到线程池
        task_manager = get_task_manager()

        # 检查是否已有相同类型的任务在运行
        running_task = task_manager.get_running_task("literature")
        if running_task:
            return IndexTaskResponse(
                task_id=running_task.task_id,
                status=running_task.status.value,
                message=f"已有文献索引任务在运行中（任务ID: {running_task.task_id}，状态: {running_task.status.value}）。请等待当前任务完成后再提交新任务。"
            )

        try:
            task_id = task_manager.submit_task(
                task_type="literature",
                params=task_params,
                task_func=execute_index_literature,
                allow_duplicate=False  # 不允许重复任务
            )
        except ValueError as e:
            # 任务冲突错误
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=str(e)
            )

        return IndexTaskResponse(
            task_id=task_id,
            status="pending",
            message="索引任务已提交，正在后台处理中"
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"提交索引文献任务失败: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"提交索引任务失败: {str(e)}"
        )


@router.post("/index/evidence-chunks", response_model=IndexTaskResponse, status_code=status.HTTP_202_ACCEPTED)
def index_evidence_chunks(
    request: IndexEvidenceChunksRequest,
    # db: Session = Depends(get_db),
    retriever: EvidenceRetriever = Depends(get_evidence_retriever)
):
    """
    索引文档内部区块作为证据（异步任务）

    从JSON文件读取文献元数据，验证DOI，同步到数据库，解析文档并索引证据区块。
    任务将在后台执行，立即返回任务ID和状态。

    使用 GET /index/tasks/{task_id} 查询任务状态和结果。
    """
    try:
        # 转换分析类型
        analysis_types = None
        if request.analysis_types:
            analysis_types = [at.value for at in request.analysis_types]

        # 准备任务参数
        task_params = {
            "metadata_json_path": request.metadata_json_path,
            "doc_base_path": request.doc_base_path,
            "analysis_types": analysis_types
        }

        # 定义任务执行函数
        def execute_index_evidence_chunks(params: dict) -> dict:
            """执行索引证据区块任务"""
            # 创建新的数据库会话（因为原会话可能在线程中不可用）
            from app.db.base import SessionLocal
            task_db = SessionLocal()
            try:
                stats = retriever.index_evidence_chunks(
                    metadata_json_path=params["metadata_json_path"],
                    doc_base_path=params.get("doc_base_path"),
                    db=task_db,
                    analysis_types=params.get("analysis_types")
                )
                return {"stats": stats}
            finally:
                task_db.close()

        # 提交任务到线程池
        task_manager = get_task_manager()

        # 检查是否已有相同类型的任务在运行
        running_task = task_manager.get_running_task("evidence-chunks")
        if running_task:
            return IndexTaskResponse(
                task_id=running_task.task_id,
                status=running_task.status.value,
                message=f"已有证据区块索引任务在运行中（任务ID: {running_task.task_id}，状态: {running_task.status.value}）。请等待当前任务完成后再提交新任务。"
            )

        try:
            task_id = task_manager.submit_task(
                task_type="evidence-chunks",
                params=task_params,
                task_func=execute_index_evidence_chunks,
                allow_duplicate=False  # 不允许重复任务
            )
        except ValueError as e:
            # 任务冲突错误
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=str(e)
            )

        return IndexTaskResponse(
            task_id=task_id,
            status="pending",
            message="索引任务已提交，正在后台处理中"
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"提交索引证据区块任务失败: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"提交索引任务失败: {str(e)}"
        )


@router.post(
    "/index/guideline_questions_update",
    response_model=GuidelineQuestionsIndexUpdateResponse,
    status_code=status.HTTP_200_OK
)
def index_guideline_questions_update(
    db: Session = Depends(get_db),
    retriever: EvidenceRetriever = Depends(get_evidence_retriever)
):
    """
    将 GuidelineQuestion / GuidelineSubQuestion 的问题文本增量写入 guideline_querys 向量库集合。

    处理流程：
    1. 从 MySQL 读取所有问题文本并构造稳定向量ID
    2. 先查询向量库判断哪些 ID 已存在
    3. 仅对缺失文本做批量向量化并写入（使用系统默认 BGE 稠密编码器）
    """
    try:
        collection_name = "guideline_querys"
        batch_size = 256

        # 1) 构建 MySQL 侧的全部候选文本（主问题 + 子问题）
        question_rows = (
            db.query(GuidelineQuestion)
            .options(selectinload(GuidelineQuestion.sub_questions))
            .order_by(GuidelineQuestion.id.asc())
            .all()
        )
        candidate_records: List[Dict[str, Any]] = []
        skipped_empty_text = 0

        for q in question_rows:
            q_text = (q.question or "").strip()
            if q_text:
                candidate_records.append(
                    {
                        "id": f"guideline_question_{q.id}",
                        "text": q_text,
                        "metadata": {
                            "source_table": "guideline_question",
                            "source_type": "question",
                            "guideline_question_id": int(q.id),
                            "guideline_name": q.guideline_name or "",
                            "question_number": q.question_number or "",
                            "parent_question_id": int(q.id),
                            "parent_question_text": q_text,
                        },
                    }
                )
            else:
                skipped_empty_text += 1

            for sq in q.sub_questions:
                sq_text = (sq.sub_question or "").strip()
                if not sq_text:
                    skipped_empty_text += 1
                    continue
                candidate_records.append(
                    {
                        "id": f"guideline_sub_question_{sq.id}",
                        "text": sq_text,
                        "metadata": {
                            "source_table": "guideline_sub_question",
                            "source_type": "sub_question",
                            "guideline_sub_question_id": int(sq.id),
                            "guideline_question_id": int(q.id),
                            "guideline_name": q.guideline_name or "",
                            "question_number": q.question_number or "",
                            "sort_order": int(sq.sort_order or 0),
                            "parent_question_id": int(q.id),
                            "parent_question_text": q_text,
                        },
                    }
                )

        total_mysql_records = len(candidate_records)
        if total_mysql_records == 0:
            return GuidelineQuestionsIndexUpdateResponse(
                collection_name=collection_name,
                total_mysql_records=0,
                already_indexed=0,
                newly_indexed=0,
                skipped_empty_text=skipped_empty_text,
                sample_new_ids=[],
            )

        # 2) 先判断向量库已有数据（按稳定ID进行存在性检查）
        all_ids = [r["id"] for r in candidate_records]
        existing_ids = set()
        for start in range(0, len(all_ids), 1000):
            id_batch = all_ids[start:start + 1000]
            _, found_data = retriever.vector_store.query_by_ids(
                doc_type=collection_name,
                ids=id_batch,
                include_embeddings=False,
                include_metadatas=False
            )
            existing_ids.update(found_data.keys())

        pending_records = [r for r in candidate_records if r["id"] not in existing_ids]
        already_indexed = total_mysql_records - len(pending_records)

        # 3) 仅对缺失记录做批量写入（向量编码由 vector_store 默认 embedding_function 完成）
        if pending_records:
            for start in range(0, len(pending_records), batch_size):
                chunk = pending_records[start:start + batch_size]
                retriever.vector_store.add_texts(
                    doc_type=collection_name,
                    texts=[r["text"] for r in chunk],
                    metadatas=[r["metadata"] for r in chunk],
                    ids=[r["id"] for r in chunk],
                    db=db,
                    collection_type="指南问题索引"
                )

        logger.info(
            f"guideline_questions_update 完成: total={total_mysql_records}, "
            f"already={already_indexed}, newly={len(pending_records)}, "
            f"skipped_empty={skipped_empty_text}"
        )
        return GuidelineQuestionsIndexUpdateResponse(
            collection_name=collection_name,
            total_mysql_records=total_mysql_records,
            already_indexed=already_indexed,
            newly_indexed=len(pending_records),
            skipped_empty_text=skipped_empty_text,
            sample_new_ids=[r["id"] for r in pending_records[:10]],
        )
    except Exception as e:
        logger.error(f"guideline 问题增量索引失败: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"guideline 问题增量索引失败: {str(e)}"
        )


@router.post(
    "/retrieve/guideline_sub_questions",
    response_model=GuidelineQuestionMatchSubQuestionsResponse,
    status_code=status.HTTP_200_OK,
)
def retrieve_guideline_sub_questions(
    request: GuidelineQuestionMatchRequest,
    db: Session = Depends(get_db),
    retriever: EvidenceRetriever = Depends(get_evidence_retriever),
):
    """
    使用 guideline_querys 做 question 级别向量匹配，命中后返回其关联的子问题列表。

    限定：
    - 仅匹配 source_type=question
    - 若未命中，返回空列表
    """
    try:
        handler = getattr(retriever, "question_cache_handler", None)
        if not handler:
            return GuidelineQuestionMatchSubQuestionsResponse(
                matched=False,
                source_type=None,
                matched_question=None,
                score=None,
                guideline_question_id=None,
                sub_questions=[],
            )

        match_detail = handler.match_guideline_query_from_vector(
            query=request.query,
            vector_store=retriever.vector_store,
            db=db,
            source_types=["question"],
        )

        if not match_detail:
            return GuidelineQuestionMatchSubQuestionsResponse(
                matched=False,
                source_type=None,
                matched_question=None,
                score=None,
                guideline_question_id=None,
                sub_questions=[],
            )

        question_id = match_detail.get("guideline_question_id")
        if not question_id:
            return GuidelineQuestionMatchSubQuestionsResponse(
                matched=False,
                source_type=None,
                matched_question=None,
                score=None,
                guideline_question_id=None,
                sub_questions=[],
            )

        # 高效查询：只取子问题文本，按 sort_order 排序返回
        sub_question_rows = (
            db.query(GuidelineSubQuestion.sub_question)
            .filter(GuidelineSubQuestion.question_id == int(question_id))
            .order_by(GuidelineSubQuestion.sort_order.asc(), GuidelineSubQuestion.id.asc())
            .all()
        )
        sub_questions = [row[0] for row in sub_question_rows if row and row[0]]

        return GuidelineQuestionMatchSubQuestionsResponse(
            matched=True,
            source_type=match_detail.get("source_type"),
            matched_question=match_detail.get("matched_question_text"),
            score=match_detail.get("score"),
            guideline_question_id=int(question_id),
            sub_questions=sub_questions,
        )
    except Exception as e:
        logger.error(f"检索 guideline 子问题失败: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"检索 guideline 子问题失败: {str(e)}",
        )


@router.get("/index/tasks/{task_id}", response_model=TaskStatusResponse, status_code=status.HTTP_200_OK)
def get_index_task_status(task_id: str):
    """
    查询索引任务状态

    根据任务ID查询索引任务的执行状态和结果。
    """
    try:
        task_manager = get_task_manager()
        task_status = task_manager.get_task_status(task_id)

        if not task_status:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"任务 {task_id} 不存在"
            )

        return TaskStatusResponse(**task_status)

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"查询任务状态失败: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"查询任务状态失败: {str(e)}"
        )


@router.get("/index/tasks", response_model=List[TaskStatusResponse], status_code=status.HTTP_200_OK)
def list_index_tasks(
    task_type: Optional[str] = None,
    status: Optional[str] = None,
    limit: int = 100
):
    """
    列出索引任务

    查询所有索引任务，支持按任务类型和状态过滤。
    """
    try:
        task_manager = get_task_manager()

        # 转换状态字符串为枚举
        status_enum = None
        if status:
            try:
                status_enum = TaskStatus(status)
            except ValueError:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"无效的任务状态: {status}，可选值: pending, running, completed, failed"
                )

        tasks = task_manager.list_tasks(
            task_type=task_type,
            status=status_enum,
            limit=limit
        )

        return [TaskStatusResponse(**task) for task in tasks]

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"列出任务失败: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"列出任务失败: {str(e)}"
        )


@router.post("/retrieve/docs", response_model=RetrieveEvidenceDocsResponse, status_code=status.HTTP_200_OK)
def retrieve_evidence_docs(
    request: RetrieveEvidenceDocsRequest,
    db: Session = Depends(get_db),
    retriever: EvidenceRetriever = Depends(get_evidence_retriever)
):
    """
    检索证据文献

    根据查询问题检索相关证据文献
    """
    try:

        # 转换分析类型
        analysis_types = None
        if request.analysis_types:
            analysis_types = [at.value for at in request.analysis_types]

        # 转换检索类型（search_types 替代 evidence_type）
        search_types = None
        if request.search_types:
            search_types = [st.value for st in request.search_types]
        elif request.evidence_type:
            # 向后兼容：如果没有提供 search_types，使用 evidence_type
            logger.warning("使用已废弃的 evidence_type 参数，建议使用 search_types")
            search_types = [request.evidence_type]

        # 调用检索方法（传递 db 参数和阈值参数）
        results = retriever.retrieve_evidence_docs(
            query=request.query,
            analysis_types=analysis_types,
            search_types=search_types,
            retrieval_strategy=request.retrieval_strategy,
            pi_similarity_threshold=request.pi_similarity_threshold,
            other_similarity_threshold=request.other_similarity_threshold,
            top_k_sentences=request.top_k_sentences,
            result_filter_threshold=request.result_filter_threshold,
            sparse_retrieval_method=request.sparse_retrieval_method,
            disable_rerank=request.disable_rerank,
            rerank_parallel=request.rerank_parallel,
            db=db,
        )

        # 提取查询元数据（从第一个结果中）
        query_metadata = None
        expanded_queries = None
        pico_extractions = None

        # 查找并提取元数据
        for result in results:
            if '_retrieval_metadata' in result:
                metadata = result.get('_retrieval_metadata', {})
                query_metadata = metadata.get('_query')
                expanded_queries = metadata.get('_expanded_queries', {})
                pico_extractions = metadata.get('_pico_extractions', {})
                break

        # 如果没有找到元数据，使用请求中的query
        if query_metadata is None:
            query_metadata = request.query

        # 转换为响应格式
        evidence_results = []
        for result in results:
            # 跳过仅用于传递元数据的虚拟结果
            if result.get('_is_metadata_only'):
                continue

            # 提取 publication_types（可能是字符串或列表）
            publication_types = None
            publication_types_raw = result.get('publication_types') or result.get('metadata', {}).get('publication_types')
            if publication_types_raw:
                if isinstance(publication_types_raw, str):
                    try:
                        publication_types = json.loads(publication_types_raw)
                    except:
                        publication_types = []
                else:
                    publication_types = publication_types_raw

            evidence_results.append(EvidenceDocResult(
                doi=result.get('doi', ''),
                analysis_type=result.get('analysis_type', ''),
                doc_title=result.get('doc_title', ''),
                score=result.get('score', 0.0),
                paragraph_text=result.get('paragraph_text', ''),
                doc_name=result.get('doc_name'),
                doc_type=result.get('doc_type'),
                multi_path_priority=result.get('multi_path_priority'),
                matched_paths=result.get('matched_paths'),
                extraction_similarity=result.get('extraction_similarity'),
                PICO_extraction=result.get('PICO_extraction'),
                publication_types=publication_types
            ))

        return RetrieveEvidenceDocsResponse(
            results=evidence_results,
            total=len(evidence_results),
            query=query_metadata,
            expanded_queries=expanded_queries,
            pico_extractions=pico_extractions
        )

    except Exception as e:
        logger.error(f"检索证据文献失败: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"检索证据文献失败: {str(e)}"
        )


@router.post("/retrieve/chunks", response_model=RetrieveEvidenceChunksResponse, status_code=status.HTTP_200_OK)
def retrieve_evidence_chunks(
    request: RetrieveEvidenceChunksRequest,
    db: Session = Depends(get_db),
    retriever: EvidenceRetriever = Depends(get_evidence_retriever)
):
    """
    检索文档内的具体证据区块

    在完成文档召回后，根据每个文档的DOI检索对应的具体证据区块
    """
    try:

        # 调用检索方法（从数据库读取）
        evidence_chunks_by_doi = retriever.retrieve_evidence_chunks(
            doc_results=request.doc_results,
            query=request.query,
            db=db,
            top_k_sentences=request.top_k_sentences,
            result_filter_threshold=request.result_filter_threshold,
            sparse_retrieval_method=request.chunk_sparse_retrieval_method or request.sparse_retrieval_method
        )

        # 转换为响应格式
        formatted_chunks = {}
        for doi, chunks in evidence_chunks_by_doi.items():
            formatted_chunks[doi] = [
                EvidenceChunkResult(
                    score=chunk.get('score', 0.0),
                    paragraph_text=chunk.get('paragraph_text', ''),
                    doi=chunk.get('doi', doi),
                    analysis_type=chunk.get('analysis_type', ''),
                    doc_title=chunk.get('doc_title'),
                    doc_name=chunk.get('doc_name'),
                    chunk_index=chunk.get('chunk_index'),
                    paragraph_index=chunk.get('paragraph_index')
                )
                for chunk in chunks
            ]

        return RetrieveEvidenceChunksResponse(
            evidence_chunks_by_doi=formatted_chunks,
            total_dois=len(formatted_chunks)
        )

    except Exception as e:
        logger.error(f"检索证据区块失败: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"检索证据区块失败: {str(e)}"
        )


@router.post("/retrieve/complete", response_model=CompleteRetrieveResponse, status_code=status.HTTP_200_OK)
def retrieve_complete_evidence(
    request: CompleteRetrieveRequest,
    db: Session = Depends(get_db),
    retriever: EvidenceRetriever = Depends(get_evidence_retriever)
):
    """
    完整检索流程：文档检索 + 证据检索

    根据查询问题和检索参数，先检索相关文档，然后为每个文档检索对应的具体证据区块
    返回每个文档及其对应的证据区块列表
    """
    try:
        # 转换分析类型
        analysis_types = None
        if request.analysis_types:
            analysis_types = [at.value for at in request.analysis_types]

        # 转换检索类型（search_types 替代 evidence_type）
        search_types = None
        if request.search_types:
            search_types = [st.value for st in request.search_types]
        elif request.evidence_type:
            # 向后兼容：如果没有提供 search_types，使用 evidence_type
            logger.warning("使用已废弃的 evidence_type 参数，建议使用 search_types")
            search_types = [request.evidence_type]

        # 调用完整检索方法
        documents_data = retriever.retrieve_complete_evidence(
            query=request.query,
            analysis_types=analysis_types,
            search_types=search_types,
            retrieval_strategy=request.retrieval_strategy,
            pi_similarity_threshold=request.pi_similarity_threshold,
            other_similarity_threshold=request.other_similarity_threshold,
            doc_top_k_sentences=request.doc_top_k_sentences,
            doc_result_filter_threshold=request.doc_result_filter_threshold,
            chunk_top_k_sentences=request.chunk_top_k_sentences,
            chunk_result_filter_threshold=request.chunk_result_filter_threshold,
            sparse_retrieval_method=request.sparse_retrieval_method,
            chunk_sparse_retrieval_method=request.chunk_sparse_retrieval_method,
            db=db,
            evaluate_guideline=request.evaluate_guideline,
            disable_rerank=request.disable_rerank,
            rerank_parallel=request.rerank_parallel,
        )

        # 提取查询元数据（从第一个结果中）
        query_metadata = request.query
        expanded_queries_metadata = None
        pico_extractions_metadata = None

        # 查找并提取元数据
        for doc_data in documents_data:
            if '_retrieval_metadata' in doc_data:
                metadata = doc_data.get('_retrieval_metadata', {})
                query_metadata = metadata.get('_query', request.query)
                expanded_queries_metadata = metadata.get('_expanded_queries', {})
                pico_extractions_metadata = metadata.get('_pico_extractions', {})
                break

        # 转换为响应格式
        documents_with_evidence = []
        total_evidence_chunks = 0

        for doc_data in documents_data:
            # 跳过仅用于传递元数据的虚拟结果
            if doc_data.get('_is_metadata_only'):
                continue
            # 转换证据区块
            evidence_chunk_results = [
                EvidenceChunkResult(
                    score=chunk.get('score', 0.0),
                    paragraph_text=chunk.get('paragraph_text', ''),
                    doi=chunk.get('doi', doc_data.get('doi', '')),
                    analysis_type=chunk.get('analysis_type', ''),
                    doc_title=chunk.get('doc_title'),
                    doc_name=chunk.get('doc_name'),
                    chunk_index=chunk.get('chunk_index'),
                    paragraph_index=chunk.get('paragraph_index')
                )
                for chunk in doc_data.get('evidence_chunks', [])
            ]

            total_evidence_chunks += len(evidence_chunk_results)

            # 提取 publication_types（可能是字符串或列表）
            publication_types = None
            publication_types_raw = doc_data.get('publication_types') or doc_data.get('metadata', {}).get('publication_types')
            if publication_types_raw:
                if isinstance(publication_types_raw, str):
                    try:
                        publication_types = json.loads(publication_types_raw)
                    except:
                        publication_types = []
                else:
                    publication_types = publication_types_raw

            # 构建DocumentWithEvidence
            documents_with_evidence.append(DocumentWithEvidence(
                doi=doc_data.get('doi', ''),
                analysis_type=doc_data.get('analysis_type', ''),
                doc_title=doc_data.get('doc_title', ''),
                doc_name=doc_data.get('doc_name'),
                doc_type=doc_data.get('doc_type'),
                score=doc_data.get('score', 0.0),
                paragraph_text=doc_data.get('paragraph_text', ''),
                multi_path_priority=doc_data.get('multi_path_priority'),
                matched_paths=doc_data.get('matched_paths'),
                extraction_similarity=doc_data.get('extraction_similarity'),
                PICO_extraction=doc_data.get('PICO_extraction'),
                publication_types=publication_types,
                evidence_chunks=evidence_chunk_results
            ))

        # 构建响应
        response = CompleteRetrieveResponse(
            documents=documents_with_evidence,
            total_documents=len(documents_with_evidence),
            total_evidence_chunks=total_evidence_chunks,
            query=query_metadata,
            expanded_queries=expanded_queries_metadata,
            pico_extractions=pico_extractions_metadata
        )

        # 如果启用调试模式，保存结果到debug.json（不包含evidence_chunks字段）
        if settings.RAG_DEBUG:
            try:
                # 获取当前文件所在目录
                current_file_path = Path(__file__).parent
                debug_file_path = current_file_path / "debug.json"

                # 构建不包含evidence_chunks的响应数据
                debug_data = response.model_dump()
                for doc in debug_data.get('documents', []):
                    if 'evidence_chunks' in doc:
                        del doc['evidence_chunks']

                # 写入文件（覆盖）
                with open(debug_file_path, 'w', encoding='utf-8') as f:
                    json.dump(debug_data, f, ensure_ascii=False, indent=2)

                logger.info(f"调试模式：已将检索结果保存到 {debug_file_path}")
            except Exception as e:
                logger.warning(f"保存调试文件失败: {e}")

        return response

    except Exception as e:
        logger.error(f"完整检索失败: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"完整检索失败: {str(e)}"
        )


@router.post("/retrieve/complete_evaluate", response_model=CompleteRetrieveResponse, status_code=status.HTTP_200_OK)
def retrieve_complete_evidence_evaluate(
    request: CompleteRetrieveRequest,
    db: Session = Depends(get_db),
    retriever: EvidenceRetriever = Depends(get_evidence_retriever)
):
    """
    测试/评估用完整检索接口：

    - 文档检索阶段跳过 search_type 规则筛选、RCT 后处理、search_type top_k 调整
    - 返回给定参数下的全部结果（documents/evidence_chunks 不额外裁剪）
    """
    try:
        # 转换分析类型
        analysis_types = None
        if request.analysis_types:
            analysis_types = [at.value for at in request.analysis_types]

        # 转换检索类型（search_types 替代 evidence_type）
        search_types = None
        if request.search_types:
            search_types = [st.value for st in request.search_types]
        elif request.evidence_type:
            logger.warning("使用已废弃的 evidence_type 参数，建议使用 search_types")
            search_types = [request.evidence_type]

        documents_data = retriever.retrieve_complete_evidence_evaluate(
            query=request.query,
            analysis_types=analysis_types,
            search_types=search_types,
            retrieval_strategy=request.retrieval_strategy,
            pi_similarity_threshold=request.pi_similarity_threshold,
            other_similarity_threshold=request.other_similarity_threshold,
            doc_top_k_sentences=request.doc_top_k_sentences,
            doc_result_filter_threshold=request.doc_result_filter_threshold,
            chunk_top_k_sentences=request.chunk_top_k_sentences,
            chunk_result_filter_threshold=request.chunk_result_filter_threshold,
            sparse_retrieval_method=request.sparse_retrieval_method,
            chunk_sparse_retrieval_method=request.chunk_sparse_retrieval_method,
            db=db,
            evaluate_guideline=request.evaluate_guideline,
            disable_rerank=request.disable_rerank,
            rerank_parallel=request.rerank_parallel,
        )

        # 提取查询元数据（从第一个结果中）
        query_metadata = request.query
        expanded_queries_metadata = None
        pico_extractions_metadata = None

        for doc_data in documents_data:
            if '_retrieval_metadata' in doc_data:
                metadata = doc_data.get('_retrieval_metadata', {})
                query_metadata = metadata.get('_query', request.query)
                expanded_queries_metadata = metadata.get('_expanded_queries', {})
                pico_extractions_metadata = metadata.get('_pico_extractions', {})
                break

        documents_with_evidence = []
        total_evidence_chunks = 0

        for doc_data in documents_data:
            if doc_data.get('_is_metadata_only'):
                continue

            evidence_chunk_results = [
                EvidenceChunkResult(
                    score=chunk.get('score', 0.0),
                    paragraph_text=chunk.get('paragraph_text', ''),
                    doi=chunk.get('doi', doc_data.get('doi', '')),
                    analysis_type=chunk.get('analysis_type', ''),
                    doc_title=chunk.get('doc_title'),
                    doc_name=chunk.get('doc_name'),
                    chunk_index=chunk.get('chunk_index'),
                    paragraph_index=chunk.get('paragraph_index'),
                )
                for chunk in doc_data.get('evidence_chunks', [])
            ]

            total_evidence_chunks += len(evidence_chunk_results)

            # 提取 publication_types（可能是字符串或列表）
            publication_types = None
            publication_types_raw = doc_data.get('publication_types') or doc_data.get('metadata', {}).get('publication_types')
            if publication_types_raw:
                if isinstance(publication_types_raw, str):
                    try:
                        publication_types = json.loads(publication_types_raw)
                    except Exception:
                        publication_types = []
                else:
                    publication_types = publication_types_raw

            documents_with_evidence.append(DocumentWithEvidence(
                doi=doc_data.get('doi', ''),
                analysis_type=doc_data.get('analysis_type', ''),
                doc_title=doc_data.get('doc_title', ''),
                doc_name=doc_data.get('doc_name'),
                doc_type=doc_data.get('doc_type'),
                score=doc_data.get('score', 0.0),
                paragraph_text=doc_data.get('paragraph_text', ''),
                multi_path_priority=doc_data.get('multi_path_priority'),
                matched_paths=doc_data.get('matched_paths'),
                extraction_similarity=doc_data.get('extraction_similarity'),
                PICO_extraction=doc_data.get('PICO_extraction'),
                publication_types=publication_types,
                evidence_chunks=evidence_chunk_results,
            ))

        return CompleteRetrieveResponse(
            documents=documents_with_evidence,
            total_documents=len(documents_with_evidence),
            total_evidence_chunks=total_evidence_chunks,
            query=query_metadata,
            expanded_queries=expanded_queries_metadata,
            pico_extractions=pico_extractions_metadata,
        )

    except Exception as e:
        logger.error(f"完整检索失败（EVALUATE）: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"完整检索失败（EVALUATE）: {str(e)}"
        )


@router.post("/retrieve/grading", response_model=EvidenceGradingResponse, status_code=status.HTTP_200_OK)
def retrieve_evidence_for_grading(
    request: CompleteRetrieveRequest,
    db: Session = Depends(get_db),
    retriever: EvidenceRetriever = Depends(get_evidence_retriever)
):
    """
    证据分级检索接口

    返回格式用于后续证据分级，包含文档名称、DOI、证据上下文列表和PICO_extraction
    与 /retrieve/complete 使用相同的检索逻辑，只是返回格式不同
    """
    try:
        # 转换分析类型
        analysis_types = None
        if request.analysis_types:
            analysis_types = [at.value for at in request.analysis_types]

        # 转换检索类型（search_types 替代 evidence_type）
        search_types = None
        if request.search_types:
            search_types = [st.value for st in request.search_types]
        elif request.evidence_type:
            # 向后兼容：如果没有提供 search_types，使用 evidence_type
            logger.warning("使用已废弃的 evidence_type 参数，建议使用 search_types")
            search_types = [request.evidence_type]

        # 调用完整检索方法（与 /retrieve/complete 使用相同的逻辑）
        documents_data = retriever.retrieve_complete_evidence(
            query=request.query,
            analysis_types=analysis_types,
            search_types=search_types,
            evidence_type=request.evidence_type,
            retrieval_strategy=request.retrieval_strategy,
            pi_similarity_threshold=request.pi_similarity_threshold,
            other_similarity_threshold=request.other_similarity_threshold,
            doc_top_k_sentences=request.doc_top_k_sentences,
            doc_result_filter_threshold=request.doc_result_filter_threshold,
            chunk_top_k_sentences=request.chunk_top_k_sentences,
            chunk_result_filter_threshold=request.chunk_result_filter_threshold,
            sparse_retrieval_method=request.sparse_retrieval_method,
            chunk_sparse_retrieval_method=request.chunk_sparse_retrieval_method,
            db=db,
            evaluate_guideline=request.evaluate_guideline,
            disable_rerank=request.disable_rerank,
            rerank_parallel=request.rerank_parallel,
        )

        # 可选：按配置截断 documents_data（仅对 /retrieve/grading 生效）
        truncate_num = settings.EVIDENCE_GRADING_DOCUMENTS_TRUNCATE_NUM
        if truncate_num is not None:
            if truncate_num < 0:
                logger.warning(
                    f"EVIDENCE_GRADING_DOCUMENTS_TRUNCATE_NUM={truncate_num} < 0，忽略截断（保持原始数量={len(documents_data)}）"
                )
            else:
                original_len = len(documents_data)
                documents_data = documents_data[:truncate_num]
                logger.info(
                    f"/retrieve/grading documents_data 截断：{original_len} -> {len(documents_data)} (num={truncate_num})"
                )

        # 构建证据分级格式的响应
        grading_documents = []
        #取Top30
        for doc_data in documents_data:
            doi = doc_data.get('doi', '')
            doc_name = doc_data.get('doc_name', '')
            doc_title = doc_data.get('doc_title', '')
            evidence_chunks = doc_data.get('evidence_chunks', [])

            # 提取 PICO_extraction（默认返回 []，避免 null）
            pico_extraction = doc_data.get('PICO_extraction')
            if pico_extraction is None:
                pico_extraction = []

            # 提取 publication_types（可能是字符串或列表；默认返回 []，避免 null）
            publication_types = doc_data.get('publication_types')
            if publication_types is None:
                metadata_val = doc_data.get('metadata') or {}
                if isinstance(metadata_val, str):
                    try:
                        metadata_val = json.loads(metadata_val)
                    except Exception:
                        metadata_val = {}
                elif not isinstance(metadata_val, dict):
                    metadata_val = {}

                publication_types_raw = metadata_val.get('publication_types')
                if publication_types_raw is not None:
                    if isinstance(publication_types_raw, str):
                        try:
                            publication_types = json.loads(publication_types_raw) if publication_types_raw else []
                        except Exception:
                            publication_types = []
                    else:
                        publication_types = publication_types_raw

            if publication_types is None:
                publication_types = []

            # 提取证据上下文（段落文本）
            evidence_context = [
                chunk.get('paragraph_text', '')
                for chunk in evidence_chunks
                if chunk.get('paragraph_text', '').strip()
            ]

            # 如果没有有效的证据上下文，跳过
            if not evidence_context:
                logger.debug(f"文档 {doi} 没有有效的证据上下文，已跳过")
                continue

            # 构建证据分级文档（包含PICO_extraction）
            grading_documents.append(EvidenceGradingDocument(
                doc_name=doc_name,
                doc_title=doc_title,
                **{"Digital Object Identifier": doi},  # 使用别名作为键
                evidence_context=evidence_context,
                PICO_extraction=pico_extraction,
                publication_types=publication_types,
            ))

        # 按文档名称排序（可选）
        # grading_documents.sort(key=lambda doc: doc.doc_name)
        #
        logger.info(f"证据分级检索完成：{len(grading_documents)} 个文档")

        return EvidenceGradingResponse(documents=grading_documents)

    except Exception as e:
        logger.error(f"证据分级检索失败: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"证据分级检索失败: {str(e)}"
        )


@router.post("/extract/query", response_model=QueryExtractionResponse, status_code=status.HTTP_200_OK)
def extract_query(
    request: QueryExtractionRequest,
    db: Session = Depends(get_db),
    retriever: EvidenceRetriever = Depends(get_evidence_retriever)
):
    """
    获取查询问题的抽取结果

    根据查询问题和分析类型，返回PICO/PI-Co/PCC的抽取结果（P、I、C、O等字段）
    直接使用应用启动时初始化的QueryExpander，避免不必要的中间层
    """
    try:
        # 转换分析类型
        analysis_type = request.analysis_type.value

        logger.info(f"开始抽取查询问题，查询: {request.query[:100]}..., 分析类型: {analysis_type}")

        # 直接使用QueryExpander，减少中间层
        # 检查query_expander是否已初始化
        if not retriever.query_expander:
            logger.error("QueryExpander未初始化，无法进行查询抽取")
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="查询抽取服务不可用：QueryExpander未初始化"
            )

        # 直接调用QueryExpander的方法
        extraction_list = retriever.query_expander.get_extraction_for_analysis_type(
            query=request.query,
            analysis_type=analysis_type,
            db=db
        )

        if extraction_list and len(extraction_list) > 0:
            logger.info(f"查询抽取成功，分析类型: {analysis_type}，共 {len(extraction_list)} 个结果")
        else:
            logger.warning(f"查询抽取失败或未找到结果，分析类型: {analysis_type}")

        return QueryExtractionResponse(
            query=request.query,
            analysis_type=analysis_type,
            extraction=extraction_list if extraction_list else None
        )

    except HTTPException:
        # 重新抛出HTTP异常
        raise
    except Exception as e:
        logger.error(f"查询抽取失败: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"查询抽取失败: {str(e)}"
        )


async def _generate_recommend_stream(
    query: str,
    db: Session,
    retriever: EvidenceRetriever,
    model_name: str = settings.LLM_MODEL_NAME
) -> AsyncIterator[str]:
    """
    生成证据推荐流式响应（SSE格式）

    Args:
        query: 查询问题
        db: 数据库会话
        model_name: 模型名称
        retriever: 证据检索器

    Yields:
        SSE格式的流式响应字符串
    """
    # 验证 query 是否有效
    if not query or not query.strip():
        yield f"data: 请输入有效问题\n\n"
        return

    try:
        # 步骤1: 构建 CompleteRetrieveRequest 并调用 retrieve_evidence_for_grading
        yield f"data: <think>开始检索证据...\n\n"
        # NOTE: 让出控制权，确保数据能及时发送
        await asyncio.sleep(0.01)  # 稍微延迟以确保数据发送

        retrieve_request = CompleteRetrieveRequest(query=query)
        # 在线程池中执行阻塞操作，避免阻塞事件循环
        loop = asyncio.get_running_loop()
        grading_future = loop.run_in_executor(
            None,
            lambda: retrieve_evidence_for_grading(
                request=retrieve_request,
                db=db,
                retriever=retriever
            )
        )
        async for heartbeat in _stream_heartbeat_until_done(grading_future):
            yield heartbeat
        grading_response = await grading_future

        documents = grading_response.documents
        yield f"data: 检索完成\n\n"
        await asyncio.sleep(0.01)

        # 将 EvidenceGradingDocument 转换为 evidence_summary 需要的格式
        retrieved_evidence = []
        # 创建doi到文档信息的完整映射，用于后续构建排序后的references
        doi_to_doc_info = {}
        # 初始化references列表，将在输出偏倚评估结果时根据排序后的顺序构建
        references = []
        for doc in documents:
            retrieved_evidence.append({
                'Digital Object Identifier': doc.Digital_Object_Identifier,
                'doc_name': doc.doc_name,
                'doc_title': doc.doc_title,
                'publication_types': doc.publication_types,
                'PICO_extraction': doc.PICO_extraction,
                'evidence_context': doc.evidence_context
            })
            # 保存doi到文档信息的完整映射
            doi_to_doc_info[doc.Digital_Object_Identifier] = {
                'doc_name': doc.doc_name,
                'doc_title': doc.doc_title,
                'publication_types': doc.publication_types,
                'PICO_extraction': doc.PICO_extraction,
                'evidence_context': doc.evidence_context
            }

        # TODO: 步骤2: 获取 question_pico，需要调用数据库
        yield f"data: 提取问题PICO信息...\n\n"
        await asyncio.sleep(0.01)
        try:
            # 调用 extract_query 获取PICO信息，默认使用PICO分析类型
            extraction_request = QueryExtractionRequest(
                query=query,
                analysis_type=AnalysisType.PICO
            )
            loop = asyncio.get_running_loop()
            extraction_future = loop.run_in_executor(
                None,
                lambda: extract_query(
                    request=extraction_request,
                    db=db,
                    retriever=retriever
                )
            )
            async for heartbeat in _stream_heartbeat_until_done(extraction_future):
                yield heartbeat
            extraction_response = await extraction_future

            # 格式化PICO字符串
            question_pico = None
            if extraction_response.extraction and len(extraction_response.extraction) > 0:
                # 使用 _format_pico_extraction 合并多个PICO结果
                formatted_pico = format_pico_extraction(extraction_response.extraction)

                # 构建PICO JSON对象，总是包含P、I、C、O四个字段，不存在则设为null
                pico_json = {}

                # 处理P字段
                if formatted_pico.get('P') and len(formatted_pico['P']) > 0:
                    # 过滤空字符串并去重
                    p_values = [p for p in formatted_pico['P'] if p and p.strip()]
                    pico_json['P'] = p_values if p_values else None
                else:
                    pico_json['P'] = None

                # 处理I字段
                if formatted_pico.get('I') and len(formatted_pico['I']) > 0:
                    i_values = [i for i in formatted_pico['I'] if i and i.strip()]
                    pico_json['I'] = i_values if i_values else None
                else:
                    pico_json['I'] = None

                # 处理C字段
                if formatted_pico.get('C') and len(formatted_pico['C']) > 0:
                    c_values = [c for c in formatted_pico['C'] if c and c.strip()]
                    pico_json['C'] = c_values if c_values else None
                else:
                    pico_json['C'] = None

                # 处理O字段
                if formatted_pico.get('O') and len(formatted_pico['O']) > 0:
                    o_values = [o for o in formatted_pico['O'] if o and o.strip()]
                    pico_json['O'] = o_values if o_values else None
                else:
                    pico_json['O'] = None

                # 将JSON对象转换为字符串，并用标签包裹
                pico_json_str = json.dumps(pico_json, ensure_ascii=False)
                question_pico = f"<pico_json>{pico_json_str}</pico_json>"
                yield f"data: 成功提取PICO信息: \n{question_pico}\n\n"
            else:
                yield f"data: 未找到PICO抽取结果\n\n"
            await asyncio.sleep(0.01)
        except Exception as e:
            logger.warning(f"提取问题PICO信息失败: {e}，将使用None")
            question_pico = None


        # 步骤3: 调用 evidence_summary
        yield f"data: 开始生成证据总结...\n\n"
        await asyncio.sleep(0.01)
        loop = asyncio.get_running_loop()
        summary_future = loop.run_in_executor(
            None,
            lambda: evidence_summary(
                clinical_question=query,
                retrieved_evidence=retrieved_evidence,
                question_pico=question_pico,
                db=db,
                model_name=model_name
            )
        )
        async for heartbeat in _stream_heartbeat_until_done(summary_future):
            yield heartbeat
        summary_result = await summary_future

        # 证据综合阶段明确纳入的论文 DOI 列表；若为空则回退到原有逻辑
        included_paper_ids = summary_result.get('included_paper_ids') or []
        included_paper_id_set = {str(paper_id).strip() for paper_id in included_paper_ids if str(paper_id).strip()}

        # 输出偏倚评估结果
        bias_assessment_results = summary_result.get('bias_assessment_results', [])
        if bias_assessment_results:
            yield f"data: 偏倚评估结果：\n\n"
            await asyncio.sleep(0.01)

            # 按GRADE等级排序（A=0, B=1, C=2, D=3）
            grade_order = {'A': 0, 'B': 1, 'C': 2, 'D': 3}
            sorted_results = sorted(
                bias_assessment_results,
                key=lambda x: grade_order.get(x.get('grade_final_level', 'D'), 999)
            )

            # 若证据综合给出了纳入 DOI，则展示与引用均只保留纳入文献
            display_results = sorted_results
            if included_paper_id_set:
                display_results = [
                    paper_info for paper_info in sorted_results
                    if paper_info.get('paper_id', '') in included_paper_id_set
                ]
                if not display_results:
                    yield f"data: 证据综合后无纳入文献，已清空偏倚评估展示列表\n\n"
                    await asyncio.sleep(0.01)

            # 根据排序后的结果构建references列表，保持相同顺序（paper_id对应doi）
            references = []
            for paper_info in display_results:
                paper_id = paper_info.get('paper_id', '')
                doc_info = doi_to_doc_info.get(paper_id, {})
                if paper_id:  # 只添加有效的paper_id
                    references.append({
                        'doi': paper_id,
                        'doc_name': doc_info.get('doc_name', ''),
                        'doc_title': doc_info.get('doc_title', ''),
                        'publication_types': doc_info.get('publication_types'),
                        'PICO_extraction': doc_info.get('PICO_extraction'),
                        'evidence_context': doc_info.get('evidence_context')
                    })

            for idx, paper_info in enumerate(display_results, 1):
                paper_id = paper_info.get('paper_id', 'N/A')
                doc_info = doi_to_doc_info.get(paper_id, {})
                doc_title = doc_info.get('doc_title', 'N/A')
                study_design = paper_info.get('study_design', 'N/A')
                grade_final_level = paper_info.get('grade_final_level', 'D')
                grade_initial_level = paper_info.get('grade_initial_level', 'N/A')
                overall_risk = paper_info.get('overall_risk')
                overall_risk_evidence = paper_info.get('overall_risk_evidence')

                # 格式化输出，先展示标题，后展示doi
                yield f"data: \n## 论文 {idx}\n\n"
                if doc_title and doc_title != 'N/A':
                    yield f"data: **标题**: {doc_title}\n\n"
                else:
                    yield f"data: **标题**: 库中论文无标题\n\n"
                yield f"data: **DOI**: {paper_id}\n\n"
                yield f"data: **GRADE分级中研究类型**: {study_design}\n\n"
                yield f"data: **GRADE初始等级**: {grade_initial_level}\n\n"
                yield f"data: **GRADE最终等级**: {grade_final_level}\n\n"

                if overall_risk:
                    yield f"data: **整体偏倚风险**: {overall_risk}\n\n"

                if overall_risk_evidence:
                    yield f"data: **偏倚风险评估依据**: {overall_risk_evidence}\n\n"

                # 如果有详细偏倚评估结果
                bias_detail = paper_info.get('bias_detail_result')
                if bias_detail:
                    yield f"data: **详细偏倚评估**:\n\n"
                    for domain, domain_data in bias_detail.items():
                        judgement = domain_data.get('judgement', 'N/A')
                        reasoning = domain_data.get('judgement_reasoning', '')
                        yield f"data: - {domain}: {judgement}\n\n"
                        if reasoning:
                            yield f"data:   依据: {reasoning[:150]}...\n\n"

                await asyncio.sleep(0.01)
        else:
            yield f"data: 未找到偏倚评估结果\n\n"
            await asyncio.sleep(0.01)
            # 如果没有偏倚评估结果，使用原始顺序构建references
            references = []
            for doc in documents:
                if included_paper_id_set and doc.Digital_Object_Identifier not in included_paper_id_set:
                    # 证据综合已排除的论文，不进入最终 references
                    continue
                references.append({
                    'doi': doc.Digital_Object_Identifier,
                    'doc_name': doc.doc_name,
                    'doc_title': doc.doc_title,
                    'publication_types': doc.publication_types,
                    'PICO_extraction': doc.PICO_extraction,
                    'evidence_context': doc.evidence_context
                })

        if not summary_result.get('success'):
            yield f"data: 证据总结失败: {summary_result.get('error_message', '未知错误')}\n\n"
            yield f"data: </think>\n\n"
            return

        yield f"data: 证据总结完成\n\n"
        # 关键发现部分使用中文翻译之后的结果
        yield f"data: 关键发现: {summary_result.get('key_findings_zh', 'N/A')}\n\n"
        yield f"data: </think>\n\n"
        await asyncio.sleep(0.01)

        # 步骤4: 调用 evidence_recommend 并格式化输出
        loop = asyncio.get_running_loop()
        recommendation_future = loop.run_in_executor(
            None,
            lambda: evidence_recommend(
                clinical_question=query,
                evidence_summary_result=summary_result,
                model_name=model_name
            )
        )
        async for heartbeat in _stream_heartbeat_until_done(recommendation_future):
            yield heartbeat
        recommendation_result = await recommendation_future

        if not recommendation_result.get('success'):
            yield f"data: 生成推荐意见失败: {recommendation_result.get('error_message', '未知错误')}\n\n"
            return

        # 格式化最终输出
        recommendation = recommendation_result.get('recommendation', '')
        recommendation_strength = recommendation_result.get('recommendation_strength', '')
        reasoning = recommendation_result.get('reasoning', '')

        # 构建格式化的输出字符串
        output_lines = []
        output_lines.append("=" * 60)
        output_lines.append("证据推荐意见")
        output_lines.append("=" * 60)
        output_lines.append("")
        output_lines.append(f"【推荐强度】")
        output_lines.append(recommendation_strength)
        output_lines.append("")
        output_lines.append(f"【推荐意见】")
        output_lines.append(recommendation)
        output_lines.append("")
        output_lines.append(f"【推荐理由】")
        output_lines.append(reasoning)
        output_lines.append("")
        output_lines.append("=" * 60)

        formatted_output = "\n".join(output_lines)
        # 将输出按行分割，每行作为单独的SSE事件发送
        for line in output_lines:
            yield f"data: {line}\n\n"
            await asyncio.sleep(0.01)

        # 在最后追加参考文献信息
        references_json = json.dumps(references, ensure_ascii=False)
        yield f"data: <reference>{references_json}</reference>\n\n"

    except Exception as e:
        logger.error(f"证据推荐流式输出失败: {e}", exc_info=True)
        yield f"data: 错误: {str(e)}\n\n"


@router.post("/recommend")
async def recommend_evidence(
    request: RecommendRequest,
    db: Session = Depends(get_db),
    retriever: EvidenceRetriever = Depends(get_evidence_retriever)
):
    """
    证据推荐意见制定接口（流式输出）

    根据查询问题，检索证据、生成证据总结，最终生成推荐意见
    """
    # 统一使用环境变量指定的模型名称
    request.model_name = settings.LLM_MODEL_NAME
    return StreamingResponse(
        _generate_recommend_stream(
            query=request.query,
            db=db,
            retriever=retriever,
            model_name=request.model_name
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",  # 禁用nginx缓冲
        }
    )


async def _generate_recommend_without_grade_stream(
    query: str,
    db: Session,
    retriever: EvidenceRetriever,
    model_name: str = settings.LLM_MODEL_NAME
) -> AsyncIterator[str]:
    """
    生成证据推荐流式响应（SSE格式，无需GRADE分级）

    Args:
        query: 查询问题
        db: 数据库会话
        model_name: 模型名称
        retriever: 证据检索器

    Yields:
        SSE格式的流式响应字符串
    """
    # 验证 query 是否有效
    if not query or not query.strip():
        yield f"data: 请输入有效问题\n\n"
        return

    try:
        # 步骤1: 构建 CompleteRetrieveRequest 并调用 retrieve_evidence_for_grading
        yield f"data: <think>开始检索证据...\n\n"
        # NOTE: 让出控制权，确保数据能及时发送
        await asyncio.sleep(0.01)  # 稍微延迟以确保数据发送

        retrieve_request = CompleteRetrieveRequest(query=query)
        # 在线程池中执行阻塞操作，避免阻塞事件循环
        loop = asyncio.get_running_loop()
        grading_future = loop.run_in_executor(
            None,
            lambda: retrieve_evidence_for_grading(
                request=retrieve_request,
                db=db,
                retriever=retriever
            )
        )
        async for heartbeat in _stream_heartbeat_until_done(grading_future):
            yield heartbeat
        grading_response = await grading_future

        documents = grading_response.documents
        yield f"data: 检索完成，共找到 {len(documents)} 篇相关文献\n\n"
        await asyncio.sleep(0.01)

        # 将 EvidenceGradingDocument 转换为 evidence_summary_without_grade 需要的格式
        retrieved_evidence = []
        # 创建references列表
        references = []
        for doc in documents:
            retrieved_evidence.append({
                'Digital Object Identifier': doc.Digital_Object_Identifier,
                'doc_name': doc.doc_name,
                'PICO_extraction': doc.PICO_extraction,
                'evidence_context': doc.evidence_context
            })
            # 构建references列表
            # TODO: 补充上GRADE分级等标签
            references.append({
                'doi': doc.Digital_Object_Identifier,
                'doc_name': doc.doc_name
            })

        # 步骤2: 获取 question_pico
        yield f"data: 提取问题PICO信息...\n\n"
        await asyncio.sleep(0.01)
        try:
            # 调用 extract_query 获取PICO信息，默认使用PICO分析类型
            extraction_request = QueryExtractionRequest(
                query=query,
                analysis_type=AnalysisType.PICO
            )
            loop = asyncio.get_running_loop()
            extraction_future = loop.run_in_executor(
                None,
                lambda: extract_query(
                    request=extraction_request,
                    db=db,
                    retriever=retriever
                )
            )
            async for heartbeat in _stream_heartbeat_until_done(extraction_future):
                yield heartbeat
            extraction_response = await extraction_future

            # 格式化PICO字符串
            question_pico = None
            if extraction_response.extraction and len(extraction_response.extraction) > 0:
                # 使用 format_pico_extraction 合并多个PICO结果
                formatted_pico = format_pico_extraction(extraction_response.extraction)

                # 构建PICO字符串，只包含存在的字段
                pico_parts = []
                if formatted_pico.get('P') and len(formatted_pico['P']) > 0:
                    # 过滤空字符串并去重
                    p_values = [p for p in formatted_pico['P'] if p and p.strip()]
                    if p_values:
                        pico_parts.append(f"P: {', '.join(p_values)}")

                if formatted_pico.get('I') and len(formatted_pico['I']) > 0:
                    i_values = [i for i in formatted_pico['I'] if i and i.strip()]
                    if i_values:
                        pico_parts.append(f"I: {', '.join(i_values)}")

                if formatted_pico.get('C') and len(formatted_pico['C']) > 0:
                    c_values = [c for c in formatted_pico['C'] if c and c.strip()]
                    if c_values:
                        pico_parts.append(f"C: {', '.join(c_values)}")

                if formatted_pico.get('O') and len(formatted_pico['O']) > 0:
                    o_values = [o for o in formatted_pico['O'] if o and o.strip()]
                    if o_values:
                        pico_parts.append(f"O: {', '.join(o_values)}")

                if pico_parts:
                    question_pico = ";\n ".join(pico_parts)
                    yield f"data: 成功提取PICO信息: \n{question_pico}\n\n"
                else:
                    yield f"data: 未找到有效的PICO信息\n\n"
            else:
                yield f"data: 未找到PICO抽取结果\n\n"
            await asyncio.sleep(0.01)
        except Exception as e:
            logger.warning(f"提取问题PICO信息失败: {e}，将使用None")
            question_pico = None

        # 步骤3: 调用 evidence_summary_without_grade
        yield f"data: 开始生成证据总结...\n\n"
        await asyncio.sleep(0.01)
        loop = asyncio.get_running_loop()
        summary_future = loop.run_in_executor(
            None,
            lambda: evidence_summary_without_grade(
                clinical_question=query,
                retrieved_evidence=retrieved_evidence,
                question_pico=question_pico,
                model_name=model_name
            )
        )
        async for heartbeat in _stream_heartbeat_until_done(summary_future):
            yield heartbeat
        summary_result = await summary_future

        if not summary_result.get('success'):
            yield f"data: 证据总结失败: {summary_result.get('error_message', '未知错误')}\n\n"
            yield f"data: </think>\n\n"
            return

        yield f"data: 证据总结完成\n\n"
        yield f"data: 关键发现: {summary_result.get('key_findings', 'N/A')}\n\n"
        yield f"data: </think>\n\n"
        await asyncio.sleep(0.01)

        # 步骤4: 调用 evidence_recommend_without_grade 并格式化输出
        loop = asyncio.get_running_loop()
        recommendation_future = loop.run_in_executor(
            None,
            lambda: evidence_recommend_without_grade(
                clinical_question=query,
                evidence_summary_result=summary_result,
                model_name=model_name
            )
        )
        async for heartbeat in _stream_heartbeat_until_done(recommendation_future):
            yield heartbeat
        recommendation_result = await recommendation_future

        if not recommendation_result.get('success'):
            yield f"data: 生成推荐意见失败: {recommendation_result.get('error_message', '未知错误')}\n\n"
            return

        # 格式化最终输出（不包含推荐强度）
        recommendation = recommendation_result.get('recommendation', '')
        reasoning = recommendation_result.get('reasoning', '')

        # 构建格式化的输出字符串
        output_lines = []
        output_lines.append("=" * 60)
        output_lines.append("证据推荐意见")
        output_lines.append("=" * 60)
        output_lines.append("")
        output_lines.append(f"【推荐意见】")
        output_lines.append(recommendation)
        output_lines.append("")
        output_lines.append(f"【推荐理由】")
        output_lines.append(reasoning)
        output_lines.append("")
        output_lines.append("=" * 60)

        formatted_output = "\n".join(output_lines)
        # 将输出按行分割，每行作为单独的SSE事件发送
        for line in output_lines:
            yield f"data: {line}\n\n"
            await asyncio.sleep(0.01)

        # 在最后追加参考文献信息
        references_json = json.dumps(references, ensure_ascii=False)
        yield f"data: <reference>{references_json}</reference>\n\n"

    except Exception as e:
        logger.error(f"证据推荐流式输出失败（无需GRADE分级）: {e}", exc_info=True)
        yield f"data: 错误: {str(e)}\n\n"


@router.post("/recommend/without-grade")
async def recommend_evidence_without_grade(
    request: RecommendRequest,
    db: Session = Depends(get_db),
    retriever: EvidenceRetriever = Depends(get_evidence_retriever)
):
    """
    证据推荐意见制定接口（流式输出，无需GRADE分级）

    根据查询问题，检索证据、生成证据总结，最终生成推荐意见
    不包含GRADE分级和偏倚评估结果，直接基于检索到的证据进行推荐
    """
    return StreamingResponse(
        _generate_recommend_without_grade_stream(
            query=request.query,
            db=db,
            retriever=retriever,
            model_name=request.model_name
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",  # 禁用nginx缓冲
        }
    )


