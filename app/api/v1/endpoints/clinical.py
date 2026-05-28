"""
临床版API端点 (app/api/v1/endpoints/clinical.py)

仅提供recommend接口，输出格式与循证版 /api/v1/evidence/recommend 完全一致，确保前端兼容
"""

import asyncio
import json
import logging
import time
from collections import OrderedDict
from typing import AsyncIterator, Dict, List, Any, Optional

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.core.config import settings
from app.db.base import get_db

logger = logging.getLogger(__name__)

router = APIRouter()

RECOMMEND_TOP_K = 20
class ClinicalRecommendRequest(BaseModel):
    """临床推荐请求（与循证版RecommendRequest对齐）"""
    query: str = Field(..., description="临床问题")
    model_name: str = Field(default_factory=lambda: settings.LLM_MODEL_NAME, description="模型名称")


# 全局检索器实例（延迟初始化）
_clinical_retriever = None
_retriever_initialized = False


def get_clinical_retriever():
    """获取临床检索器实例（单例模式）"""
    global _clinical_retriever, _retriever_initialized
    
    if _retriever_initialized:
        return _clinical_retriever
    
    try:
        from app.services.RAG_services.RAG_Model.clinical_retriever import ClinicalRetriever
        from app.services.RAG_services.RAG_Model.retriever import HybridRetriever
        from app.services.RAG_services.RAG_Model.config import RAGConfig
        from app.services.RAG_services.evidence_retriever_service import get_evidence_retriever
        from dataclasses import replace
        
        # 复用现有的evidence_retriever获取vector_store和reranker
        evidence_retriever = get_evidence_retriever()
        
        # 为临床版创建自定义config：降低score_threshold以提高召回率
        # 这不会影响循证版，因为我们创建了新的config和retriever实例
        clinical_config = replace(
            evidence_retriever.config,
            score_threshold=0.0  # 不使用阈值过滤，依赖top_k截断
        )
        
        # 使用自定义config创建新的retriever实例
        clinical_retriever_instance = HybridRetriever(
            vector_store=evidence_retriever.vector_store,
            config=clinical_config
        )
        
        # 获取 reranker（复用 evidence_retriever 已加载的 reranker）
        reranker = getattr(evidence_retriever, 'reranker', None)
        disable_rerank = reranker is None
        
        _clinical_retriever = ClinicalRetriever(
            vector_store=evidence_retriever.vector_store,
            retriever=clinical_retriever_instance,  # 使用自定义的retriever
            config=clinical_config,
            reranker=reranker,  # 传递 reranker
            disable_rerank=disable_rerank
        )
        _retriever_initialized = True
        logger.info(
            f"临床检索器初始化成功（score_threshold=0.0, "
            f"reranker={'已启用' if reranker else '未配置'}）"
        )
        return _clinical_retriever
    except Exception as e:
        logger.error(f"临床检索器初始化失败: {e}")
        _retriever_initialized = True  # 标记已尝试，避免重复尝试
        return None


async def _generate_clinical_recommend_stream(
    query: str,
    db: Session,
    model_name: str = settings.LLM_MODEL_NAME
) -> AsyncIterator[str]:
    """
    生成临床推荐流式响应（SSE格式）
    
    输出格式与循证版 _generate_recommend_stream 完全一致
    """
    t_total_start = time.perf_counter()
    
    # 验证 query 是否有效
    if not query or not query.strip():
        yield "data: 请输入有效问题\n\n"
        return
    
    try:
        # ============ 步骤1: 检索Recommendation ============
        yield "data: <think>开始检索证据...\n\n"
        await asyncio.sleep(0.01)
        
        # 获取检索器
        retriever = get_clinical_retriever()
        if not retriever:
            yield "data: 临床检索器未初始化，无法进行检索\n\n"
            yield "data: </think>\n\n"
            return
        
        # 提取患者特征
        t_feature_start = time.perf_counter()
        from app.services.RAG_services.RAG_Model.clinical_retriever import (
            extract_patient_features,
            format_patient_features_for_sse,
        )
        patient_features = extract_patient_features(query)
        t_feature = time.perf_counter() - t_feature_start
        logger.info(f"[API耗时] 患者特征提取: {t_feature:.3f}s")
        
        # 输出患者特征（如有）
        patient_features_str = format_patient_features_for_sse(patient_features)
        if patient_features_str:
            yield f"data: 识别到 {patient_features_str}\n\n"
            await asyncio.sleep(0.01)
        
        # 执行检索（仅返回结果列表）
        t_retrieval_start = time.perf_counter()
        loop = asyncio.get_event_loop()
        retrieval_results = await loop.run_in_executor(
            None,
            lambda: retriever.retrieve(
                query=query,
                patient_info=patient_features,
                top_k=RECOMMEND_TOP_K,
                db=db,
            )
        )
        t_retrieval = time.perf_counter() - t_retrieval_start
        logger.info(f"[API耗时] 检索流程: {t_retrieval:.3f}s (results={len(retrieval_results)})")
        
        yield f"data: 检索完成，共找到 {len(retrieval_results)} 条相关推荐意见\n\n"
        await asyncio.sleep(0.01)

        # 将检索结果转换为字典格式（后续证据综合会用）
        retrieved_recommendations = retriever.to_dict_list(retrieval_results)

        # ============ 构建references列表 ============
        # reference结构:
        # [{
        #   "doi": "...",
        #   "doc_name": "...",
        #   "doc_title": "...",
        #   "publication_types": [...],
        #   "evidence_context": [...]
        # }]
        from app.models.clinical_data import GuidelineMetadata

        # 1) 批量查指南元数据（仅对能转成int的guideline_id）
        guideline_ids_int: List[int] = []
        for r in retrieval_results:
            gid_raw = getattr(r, "guideline_id", None)
            if gid_raw is None:
                continue
            try:
                gid_str = str(gid_raw).strip()
                if gid_str:
                    guideline_ids_int.append(int(gid_str))
            except Exception:
                # guideline_id 可能不是int，忽略即可，后面用title兜底
                continue

        meta_map: Dict[str, Any] = {}
        if guideline_ids_int:
            meta_rows = (
                db.query(GuidelineMetadata)
                .filter(GuidelineMetadata.id.in_(list(set(guideline_ids_int))))
                .all()
            )
            meta_map = {str(m.id): m for m in meta_rows}

        # 2) 聚合reference：优先guideline_id，其次guideline_title，最后unknown_{idx}
        ref_map: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()

        for idx, r in enumerate(retrieval_results):
            gid_raw = getattr(r, "guideline_id", None)
            gid = str(gid_raw).strip() if gid_raw is not None else ""
            title = (getattr(r, "guideline_title", None) or "").strip()

            # 聚合key：确保不为空
            key = gid or title or f"unknown_{idx}"

            if key not in ref_map:
                meta = meta_map.get(gid) if gid else None

                # doc_name 优先真实文件名/路径；没有就用title兜底；再没有就unknown
                doc_name = ""
                if meta and getattr(meta, "doc_name", None):
                    doc_name = meta.doc_name
                elif title:
                    doc_name = title
                else:
                    doc_name = f"unknown_doc_{idx}"

                doc_title = ""
                if meta and getattr(meta, "title", None):
                    doc_title = meta.title
                elif title:
                    doc_title = title
                else:
                    doc_title = f"unknown_title_{idx}"

                # doi：必须非空，且稳定唯一
                if gid:
                    doi = f"guideline:{gid}"
                elif title:
                    doi = f"guideline_title:{title}"
                else:
                    doi = f"guideline:unknown_{idx}"

                ref_map[key] = {
                    "doi": doi,
                    "doc_name": doc_name,
                    "doc_title": doc_title,
                    "publication_types": ["Guideline"],
                    "evidence_context": []
                }

            # evidence_context：拼装可展示的证据段落（最多5条/指南，防止过大）
            if len(ref_map[key]["evidence_context"]) >= 5:
                continue

            parts: List[str] = []

            hp = getattr(r, "heading_path", None)
            if hp:
                if isinstance(hp, (list, tuple)):
                    hp_str = " > ".join([str(x) for x in hp if x is not None])
                else:
                    hp_str = str(hp)
                if hp_str.strip():
                    parts.append(f"【章节】{hp_str.strip()}")

            topic = getattr(r, "topic", None)
            if topic:
                parts.append(f"【主题】{topic}")

            strength = getattr(r, "strength", None)
            evidence_level = getattr(r, "evidence_level", None)
            if strength or evidence_level:
                parts.append(f"【推荐等级】{(strength or '').strip()} {(evidence_level or '').strip()}".strip())

            # 新增：推荐场景
            scenario = getattr(r, "scenario", None)
            if scenario:
                parts.append(f"【推荐场景】{scenario}")

            rec_text = getattr(r, "rec_text", None)
            if rec_text:
                parts.append(f"【具体建议】{rec_text}")

            supporting = getattr(r, "supporting_context", None)
            if supporting:
                # 截断过长的上下文
                if len(supporting) > 300:
                    supporting = supporting[:300] + "..."
                parts.append(f"【依据说明】{supporting}")

            match_reason = getattr(r, "match_reason", None)
            if match_reason:
                parts.append(f"【匹配原因】{match_reason}")

            if parts:
                ref_map[key]["evidence_context"].append("\n".join(parts))

        # 最终references：与循证版一致的list
        references = list(ref_map.values())

        # 兜底：如果检索结果非空但references仍为空（极端情况），至少返回一条unknown，避免前端空引用
        if retrieval_results and not references:
            references = [{
                "doi": "guideline:unknown",
                "doc_name": "unknown",
                "doc_title": "unknown",
                "publication_types": ["Guideline"],
                "evidence_context": []
            }]
        
        # ============ 步骤2: 提取患者特征（不使用PICO模块） ============
        yield "data: 提取问题信息...\n\n"
        await asyncio.sleep(0.01)
        
        question_info = format_patient_features_for_sse(patient_features)
        
        if question_info:
            yield f"data: 成功提取信息: \n{question_info}\n\n"
        else:
            yield "data: 未找到结构化问题信息\n\n"
        await asyncio.sleep(0.01)
        
        # ============ 步骤3: 证据综合 + 推荐生成（合并版，单次 LLM） ============
        yield "data: 开始分析证据并生成推荐...\n\n"
        await asyncio.sleep(0.01)
        
        t_merged_start = time.perf_counter()
        from app.services.clinical_recommend import clinical_evidence_recommend_merged
        
        merged_result = await loop.run_in_executor(
            None,
            lambda: clinical_evidence_recommend_merged(
                clinical_question=query,
                retrieved_recommendations=retrieved_recommendations,
                question_info=question_info,
                model_name=model_name
            )
        )
        t_merged = time.perf_counter() - t_merged_start
        logger.info(f"[API耗时] 合并版证据综合+推荐: {t_merged:.3f}s (model={model_name})")
        
        if not merged_result.get('success'):
            yield f"data: 生成推荐失败: {merged_result.get('error_message', '未知错误')}\n\n"
            yield "data: </think>\n\n"
            return
        
        yield "data: 分析完成\n\n"
        key_findings = merged_result.get('key_findings', '')
        if key_findings:
            yield f"data: 关键发现: {key_findings}\n\n"
        yield "data: </think>\n\n"
        await asyncio.sleep(0.01)
        
        # ============ 格式化输出（丁香医生风格：直接输出诊疗建议） ============
        recommendation = merged_result.get('recommendation', '')
        
        # 按行发送推荐内容
        for line in recommendation.split('\n'):
            yield f"data: {line}\n\n"
            await asyncio.sleep(0.01)
        
        # ============ 参考文献（与循证版格式一致） ============
        references_json = json.dumps(references, ensure_ascii=False)
        yield f"data: <reference>{references_json}</reference>\n\n"
        
        # 总时长统计
        t_total = time.perf_counter() - t_total_start
        logger.info(f"[API耗时] 临床推荐总耗时: {t_total:.3f}s")
    
    except Exception as e:
        logger.error(f"临床推荐流式输出失败: {e}", exc_info=True)
        yield f"data: 错误: {str(e)}\n\n"


@router.post("/recommend")
async def clinical_recommend_endpoint(
    request: ClinicalRecommendRequest,
    db: Session = Depends(get_db)
):
    """
    临床推荐意见接口（流式输出）
    
    **输出格式与循证版 /api/v1/evidence/recommend 完全一致**
    
    根据临床问题，检索指南推荐意见、综合分析，最终生成推荐意见
    
    Args:
        query: 临床问题（如"65岁高血压合并糖尿病患者，血压控制目标是多少？"）
        model_name: 模型名称（默认 qwen3-max）
    
    Returns:
        SSE流式响应：
        - <think>...</think>: 思考过程
        - 诊疗建议（丁香医生风格：分条推荐 + 推荐等级/证据等级 + 来源指南）
        - <reference>...</reference>: 参考文献
    """
    return StreamingResponse(
        _generate_clinical_recommend_stream(
            query=request.query,
            db=db,
            model_name=request.model_name
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",  # 禁用nginx缓冲
        }
    )


@router.get("/health")
async def clinical_health_check():
    """临床版健康检查"""
    retriever = get_clinical_retriever()
    return {
        "status": "healthy" if retriever else "degraded",
        "retriever_initialized": retriever is not None,
        "collection_name": "recommendation_Guideline"
    }


# ============================================================
# 新增：/retrieve 接口 - 单独调用检索，不调用大模型
# ============================================================

class ClinicalRetrieveRequest(BaseModel):
    """临床检索请求（用于检索效果实验）"""
    query: str = Field(..., description="临床问题")
    top_k: int = Field(default=30, ge=1, le=100, description="返回结果数量")
    topic_filter: Optional[List[str]] = Field(default=None, description="话题过滤（筛查/诊断/用药等）")
    score_threshold: float = Field(default=0.0, ge=0.0, le=1.0, description="相似度阈值，0表示仅按条数截断")


class RetrievalResultItem(BaseModel):
    """单条检索结果"""
    rec_id: str
    scenario: str                     # 推荐场景
    rec_text: str                     # 具体推荐
    topic: str                        # 话题分类
    guideline_title: str              # 来源指南
    guideline_id: str
    score: float                      # 原始检索分数（向量相似度）
    final_score: float                # 重排序后分数
    strength: Optional[str] = None              # 推荐强度
    evidence_level: Optional[str] = None        # 证据等级
    applicability: Optional[Dict[str, Any]] = None  # 适用条件
    supporting_context: Optional[str] = None    # 依据说明
    heading_path: Optional[str] = None          # 章节路径
    match_reason: Optional[str] = None          # 匹配原因
    # 实验相关字段
    rank: Optional[int] = None                  # 排名（从1开始）


class ClinicalRetrieveResponse(BaseModel):
    """临床检索响应"""
    success: bool
    query: str
    rewritten_query: Optional[str] = None
    patient_features: Optional[Dict[str, Any]] = None
    total_results: int
    results: List[RetrievalResultItem]
    error_message: Optional[str] = None


@router.post("/retrieve", response_model=ClinicalRetrieveResponse)
async def clinical_retrieve_endpoint(
    request: ClinicalRetrieveRequest,
    db: Session = Depends(get_db)
):
    """
    临床检索接口（不调用大模型）。
    流程：查询理解 -> 查询改写 -> 混合检索 -> BGE Reranker -> 截断返回。
    支持 score_threshold（相似度阈值，0 表示仅按条数截断）。
    """
    try:
        # 获取检索器
        retriever = get_clinical_retriever()
        if not retriever:
            return ClinicalRetrieveResponse(
                success=False,
                query=request.query,
                total_results=0,
                results=[],
                error_message="临床检索器未初始化"
            )
        
        # 提取患者特征
        from app.services.RAG_services.RAG_Model.clinical_retriever import extract_patient_features
        patient_features = extract_patient_features(request.query)
        
        # 获取改写后的查询（用于调试）
        rewritten_query = retriever.query_rewriter.rewrite(request.query, patient_features)
        
        # 执行检索
        loop = asyncio.get_event_loop()
        retrieval_results = await loop.run_in_executor(
            None,
            lambda: retriever.retrieve(
                query=request.query,
                patient_info=patient_features,
                topic_filter=request.topic_filter,
                top_k=request.top_k,
                db=db,
                score_threshold=request.score_threshold,
            )
        )
        
        result_items = []
        for rank, r in enumerate(retrieval_results, start=1):
            result_items.append(RetrievalResultItem(
                rec_id=r.rec_id,
                scenario=r.scenario,
                rec_text=r.rec_text,
                topic=r.topic,
                guideline_title=r.guideline_title,
                guideline_id=r.guideline_id,
                score=r.score,
                final_score=r.final_score,
                strength=r.strength,
                evidence_level=r.evidence_level,
                applicability=r.applicability,
                supporting_context=r.supporting_context,
                heading_path=r.heading_path,
                match_reason=r.match_reason,
                rank=rank
            ))
        
        return ClinicalRetrieveResponse(
            success=True,
            query=request.query,
            rewritten_query=rewritten_query,
            patient_features=patient_features,
            total_results=len(result_items),
            results=result_items,
        )
        
    except Exception as e:
        logger.error(f"临床检索失败: {e}", exc_info=True)
        return ClinicalRetrieveResponse(
            success=False,
            query=request.query,
            total_results=0,
            results=[],
            error_message=str(e),
        )