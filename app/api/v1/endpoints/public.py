"""
大众版API端点 (app/api/v1/endpoints/public.py)

面向普通患者和健康追求者的健康建议接口
基于 LangGraph 多智能体工作流（意图识别 → 安全路由 → 知识检索 → 生成 → 审判 → 回答）

旧版单步推荐接口已注释保留在文件底部，如需恢复可取消注释。
"""

import asyncio
import json
import logging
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


class PublicRecommendRequest(BaseModel):
    """大众版健康建议请求"""
    query: str = Field(..., description="用户问题（如：血压高应该怎么吃？）")
    user_id: Optional[str] = Field(default=None, description="用户标识（可选，用于用户画像和个性化推荐）")
    model_name: str = Field(default_factory=lambda: settings.LLM_MODEL_NAME, description="模型名称（保留字段）")


# ============================================================================
# LangGraph 多智能体工作流（新版）
# ============================================================================

_agent_workflow = None
_agent_workflow_initialized = False


def _get_agent_workflow():
    """获取或构建 LangGraph 工作流实例（懒加载单例）"""
    global _agent_workflow, _agent_workflow_initialized

    if _agent_workflow_initialized:
        return _agent_workflow

    try:
        from app.services.public_agent.src.graph import build_graph
        _agent_workflow = build_graph()
        _agent_workflow_initialized = True
        logger.info("大众版Agent工作流初始化成功")
        return _agent_workflow
    except Exception as e:
        logger.error(f"大众版Agent工作流初始化失败: {e}", exc_info=True)
        _agent_workflow_initialized = True
        return None


def _build_agent_references(raw_results: list, db: Session) -> list:
    """
    从 Agent RAG 原始检索结果构建 references 列表
    格式与临床版一致，包含 evidence_context
    """
    from app.models.clinical_data import GuidelineMetadata

    guideline_ids_int: List[int] = []
    for r in raw_results:
        gid = r.get("guideline_id")
        if gid:
            try:
                guideline_ids_int.append(int(str(gid).strip()))
            except Exception:
                continue

    meta_map: Dict[str, Any] = {}
    if guideline_ids_int:
        try:
            meta_rows = (
                db.query(GuidelineMetadata)
                .filter(GuidelineMetadata.id.in_(list(set(guideline_ids_int))))
                .all()
            )
            meta_map = {str(m.id): m for m in meta_rows}
        except Exception as e:
            logger.warning("查询指南元数据失败: %s", e)

    ref_map: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()

    for idx, r in enumerate(raw_results):
        gid = str(r.get("guideline_id", "")).strip()
        title = (r.get("guideline_title") or "").strip()
        key = gid or title or f"unknown_{idx}"

        if key not in ref_map:
            meta = meta_map.get(gid) if gid else None

            doc_name = ""
            if meta and getattr(meta, "doc_name", None):
                doc_name = meta.doc_name
            elif title:
                doc_name = title
            else:
                doc_name = f"健康指南{idx+1}"

            doc_title = ""
            if meta and getattr(meta, "title", None):
                doc_title = meta.title
            elif title:
                doc_title = title
            else:
                doc_title = f"健康指南{idx+1}"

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
                "evidence_context": [],
            }

        if len(ref_map[key]["evidence_context"]) >= 5:
            continue

        parts: List[str] = []
        hp = r.get("heading_path")
        if hp:
            if isinstance(hp, (list, tuple)):
                hp_str = " > ".join(str(x) for x in hp if x is not None)
            else:
                hp_str = str(hp)
            if hp_str.strip():
                parts.append(f"【章节】{hp_str.strip()}")

        if r.get("topic"):
            parts.append(f"【主题】{r['topic']}")

        strength = r.get("strength")
        evidence_level = r.get("evidence_level")
        if strength or evidence_level:
            parts.append(f"【推荐等级】{(strength or '').strip()} {(evidence_level or '').strip()}".strip())

        if r.get("scenario"):
            parts.append(f"【推荐场景】{r['scenario']}")

        if r.get("rec_text"):
            parts.append(f"【具体建议】{r['rec_text']}")

        ctx = r.get("supporting_context")
        if ctx:
            if len(ctx) > 300:
                ctx = ctx[:300] + "..."
            parts.append(f"【依据说明】{ctx}")

        if parts:
            ref_map[key]["evidence_context"].append("\n".join(parts))

    references = list(ref_map.values())

    if raw_results and not references:
        references = [{
            "doi": "guideline:unknown",
            "doc_name": "unknown",
            "doc_title": "unknown",
            "publication_types": ["Guideline"],
            "evidence_context": [],
        }]

    return references


async def _generate_agent_recommend_stream(
    query: str,
    db: Session,
    user_id: Optional[str] = None,
) -> AsyncIterator[str]:
    """
    基于 LangGraph 多智能体工作流生成大众版健康建议（SSE格式）

    工作流程：
    1. 读取用户画像（MongoDB，不可用时跳过）
    2. 意图识别 + 参数提取（deepseek-v3）
    3. 画像提取与更新（静默写回 MongoDB）
    4. 安全路由（A/B/C/D/E/F 分流）
    5. 对应路径的 rewriter → RAG检索 → LLM生成 → 审判官审核 → 回答
    """
    if not query or not query.strip():
        yield "data: 请输入您的健康问题\n\n"
        return

    try:
        yield "data: <think>正在分析您的问题...\n\n"
        await asyncio.sleep(0.01)

        workflow = _get_agent_workflow()
        if not workflow:
            yield "data: 系统暂时无法提供服务，请稍后再试\n\n"
            yield "data: </think>\n\n"
            return

        initial_state = {
            "user_id": user_id,
            "query": query.strip(),
        }

        yield "data: 正在进行智能分析和知识检索...\n\n"
        await asyncio.sleep(0.01)

        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(
            None, lambda: workflow.invoke(initial_state)
        )

        route = (result.get("final_route") or "").strip().upper()
        bp_level = (result.get("bp_level") or "").strip()

        think_summary = f"分析完成（路由: {route}"
        if bp_level and bp_level != "数据未提供":
            think_summary += f", 血压评估: {bp_level}"
        think_summary += "）"
        yield f"data: {think_summary}\n\n"
        yield "data: </think>\n\n"
        await asyncio.sleep(0.01)

        # 获取最终回答
        answer = (result.get("answer") or "").strip()
        if not answer:
            yield "data: 抱歉，暂时无法生成回答，请稍后再试\n\n"
            return

        # 逐行发送回答内容
        for line in answer.split("\n"):
            yield f"data: {line}\n\n"
            await asyncio.sleep(0.01)

        # 构建并发送参考来源
        rag_key = f"rag_{route}_raw_results" if route in ("A", "B", "C", "D", "E") else None
        raw_results = (result.get(rag_key) or []) if rag_key else []

        if raw_results:
            references = _build_agent_references(raw_results, db)
            if references:
                references_json = json.dumps(references, ensure_ascii=False)
                yield f"data: <reference>{references_json}</reference>\n\n"

    except Exception as e:
        logger.error(f"大众版Agent工作流执行失败: {e}", exc_info=True)
        yield "data: 抱歉，系统出现问题，请稍后再试\n\n"


@router.post("/recommend")
async def public_recommend_endpoint(
    request: PublicRecommendRequest,
    db: Session = Depends(get_db)
):
    """
    大众版健康建议接口（多智能体工作流，流式输出）

    基于 LangGraph 多智能体系统，包含意图识别、安全路由、
    知识检索、专业回答、审判官审核等环节。

    Args:
        query: 用户问题（如"血压高应该怎么吃？""我爸60岁，血压150/90"）
        user_id: 用户标识（可选，用于用户画像和个性化推荐）
        model_name: 模型名称（保留字段，Agent工作流内部自动选择模型）

    Returns:
        SSE流式响应：
        - <think>...</think>: 处理状态
        - 健康建议内容（Markdown格式，包含个性化建议）
        - <reference>...</reference>: 参考来源（与临床版格式一致）

    示例问题:
        - "血压高应该怎么吃？"
        - "我爸60岁，血压150/90，需要吃药吗？"
        - "高血压能喝咖啡吗？"
        - "最近头晕，血压160/100，要去医院吗？"
    """
    return StreamingResponse(
        _generate_agent_recommend_stream(
            query=request.query,
            db=db,
            user_id=request.user_id,
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        }
    )


# ============================================================================
# 以下为旧版单步推荐接口代码（已停用）
# 如需恢复，取消注释并注释掉上方的 Agent 工作流代码
# ============================================================================

# _clinical_retriever = None
# _retriever_initialized = False
#
#
# def get_clinical_retriever():
#     """获取临床检索器实例（复用临床版）"""
#     global _clinical_retriever, _retriever_initialized
#
#     if _retriever_initialized:
#         return _clinical_retriever
#
#     try:
#         from app.services.RAG_services.RAG_Model.clinical_retriever import ClinicalRetriever
#         from app.services.RAG_services.evidence_retriever_service import get_evidence_retriever
#
#         evidence_retriever = get_evidence_retriever()
#         reranker = getattr(evidence_retriever, "reranker", None)
#         disable_rerank = reranker is None
#
#         _clinical_retriever = ClinicalRetriever(
#             vector_store=evidence_retriever.vector_store,
#             retriever=evidence_retriever.retriever,
#             config=evidence_retriever.config,
#             reranker=reranker,
#             disable_rerank=disable_rerank,
#         )
#         _retriever_initialized = True
#         logger.info(
#             "大众版检索器初始化成功（复用临床版，rerank=%s）",
#             "已启用" if reranker and not disable_rerank else "未配置",
#         )
#         return _clinical_retriever
#     except Exception as e:
#         logger.error(f"大众版检索器初始化失败: {e}")
#         _retriever_initialized = True
#         return None
#
#
# async def _generate_public_recommend_stream(
#     query: str,
#     db: Session,
#     model_name: str = settings.LLM_MODEL_NAME
# ) -> AsyncIterator[str]:
#     """
#     生成大众版健康建议流式响应（SSE格式）- 旧版单步逻辑
#     """
#     if not query or not query.strip():
#         yield "data: 请输入您的健康问题\n\n"
#         return
#
#     try:
#         yield "data: <think>正在查询相关健康知识...\n\n"
#         await asyncio.sleep(0.01)
#
#         retriever = get_clinical_retriever()
#         if not retriever:
#             yield "data: 系统暂时无法提供服务，请稍后再试\n\n"
#             yield "data: </think>\n\n"
#             return
#
#         from app.services.public_recommend import (
#             extract_user_features,
#             format_user_features_for_prompt
#         )
#         user_features = extract_user_features(query)
#
#         loop = asyncio.get_event_loop()
#         retrieval_results = await loop.run_in_executor(
#             None,
#             lambda: retriever.retrieve(
#                 query=query,
#                 patient_info=user_features,
#                 top_k=30,
#                 db=db,
#                 disable_rerank=False,
#             )
#         )
#
#         yield f"data: 找到 {len(retrieval_results)} 条相关健康指导\n\n"
#         await asyncio.sleep(0.01)
#
#         retrieved_recommendations = retriever.to_dict_list(retrieval_results)
#
#         from app.models.clinical_data import GuidelineMetadata
#
#         guideline_ids_int: List[int] = []
#         for r in retrieval_results:
#             gid_raw = getattr(r, "guideline_id", None)
#             if gid_raw is None:
#                 continue
#             try:
#                 gid_str = str(gid_raw).strip()
#                 if gid_str:
#                     guideline_ids_int.append(int(gid_str))
#             except Exception:
#                 continue
#
#         meta_map: Dict[str, Any] = {}
#         if guideline_ids_int:
#             meta_rows = (
#                 db.query(GuidelineMetadata)
#                 .filter(GuidelineMetadata.id.in_(list(set(guideline_ids_int))))
#                 .all()
#             )
#             meta_map = {str(m.id): m for m in meta_rows}
#
#         ref_map: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
#
#         for idx, r in enumerate(retrieval_results):
#             gid_raw = getattr(r, "guideline_id", None)
#             gid = str(gid_raw).strip() if gid_raw is not None else ""
#             title = (getattr(r, "guideline_title", None) or "").strip()
#             key = gid or title or f"unknown_{idx}"
#
#             if key not in ref_map:
#                 meta = meta_map.get(gid) if gid else None
#                 doc_name = ""
#                 if meta and getattr(meta, "doc_name", None):
#                     doc_name = meta.doc_name
#                 elif title:
#                     doc_name = title
#                 else:
#                     doc_name = f"健康指南{idx+1}"
#                 doc_title = ""
#                 if meta and getattr(meta, "title", None):
#                     doc_title = meta.title
#                 elif title:
#                     doc_title = title
#                 else:
#                     doc_title = f"健康指南{idx+1}"
#                 if gid:
#                     doi = f"guideline:{gid}"
#                 elif title:
#                     doi = f"guideline_title:{title}"
#                 else:
#                     doi = f"guideline:unknown_{idx}"
#
#                 ref_map[key] = {
#                     "doi": doi,
#                     "doc_name": doc_name,
#                     "doc_title": doc_title,
#                     "publication_types": ["Guideline"],
#                     "evidence_context": []
#                 }
#
#             if len(ref_map[key]["evidence_context"]) >= 5:
#                 continue
#
#             parts: List[str] = []
#             hp = getattr(r, "heading_path", None)
#             if hp:
#                 if isinstance(hp, (list, tuple)):
#                     hp_str = " > ".join([str(x) for x in hp if x is not None])
#                 else:
#                     hp_str = str(hp)
#                 if hp_str.strip():
#                     parts.append(f"【章节】{hp_str.strip()}")
#             topic = getattr(r, "topic", None)
#             if topic:
#                 parts.append(f"【主题】{topic}")
#             strength = getattr(r, "strength", None)
#             evidence_level = getattr(r, "evidence_level", None)
#             if strength or evidence_level:
#                 parts.append(f"【推荐等级】{(strength or '').strip()} {(evidence_level or '').strip()}".strip())
#             scenario = getattr(r, "scenario", None)
#             if scenario:
#                 parts.append(f"【推荐场景】{scenario}")
#             rec_text = getattr(r, "rec_text", None)
#             if rec_text:
#                 parts.append(f"【具体建议】{rec_text}")
#             supporting = getattr(r, "supporting_context", None)
#             if supporting:
#                 if len(supporting) > 300:
#                     supporting = supporting[:300] + "..."
#                 parts.append(f"【依据说明】{supporting}")
#             if parts:
#                 ref_map[key]["evidence_context"].append("\n".join(parts))
#
#         references = list(ref_map.values())
#
#         if retrieval_results and not references:
#             references = [{
#                 "doi": "guideline:unknown",
#                 "doc_name": "unknown",
#                 "doc_title": "unknown",
#                 "publication_types": ["Guideline"],
#                 "evidence_context": []
#             }]
#
#         yield "data: 正在生成健康建议...\n\n"
#         yield "data: </think>\n\n"
#         await asyncio.sleep(0.01)
#
#         from app.services.public_recommend import public_recommend
#
#         user_info = format_user_features_for_prompt(user_features)
#
#         recommend_result = await loop.run_in_executor(
#             None,
#             lambda: public_recommend(
#                 user_question=query,
#                 retrieved_recommendations=retrieved_recommendations,
#                 user_info=user_info,
#                 model_name=model_name
#             )
#         )
#
#         if not recommend_result.get('success'):
#             yield f"data: 生成建议失败: {recommend_result.get('error_message', '未知错误')}\n\n"
#             return
#
#         response_type = (recommend_result.get('response_type') or 'standard_advice').strip().lower()
#         output_lines = []
#
#         if response_type == 'emergency_alert':
#             output_lines.append("## 紧急提醒")
#             output_lines.append("")
#             if recommend_result.get('alert_header'):
#                 output_lines.append(recommend_result['alert_header'])
#                 output_lines.append("")
#             if recommend_result.get('action_directive'):
#                 output_lines.append("**请立即行动**")
#                 output_lines.append(recommend_result['action_directive'])
#                 output_lines.append("")
#             if recommend_result.get('reasoning'):
#                 output_lines.append("**原因说明**")
#                 output_lines.append(recommend_result['reasoning'])
#         elif response_type == 'emotional_support':
#             output_lines.append("## 健康建议")
#             output_lines.append("")
#             if recommend_result.get('empathy_statement'):
#                 output_lines.append(recommend_result['empathy_statement'])
#                 output_lines.append("")
#             if recommend_result.get('comforting_perspective'):
#                 output_lines.append(recommend_result['comforting_perspective'])
#                 output_lines.append("")
#             if recommend_result.get('soft_suggestion'):
#                 output_lines.append("**小建议**")
#                 output_lines.append(recommend_result['soft_suggestion'])
#         elif response_type == 'boundary_handling':
#             output_lines.append("## 健康建议")
#             output_lines.append("")
#             if recommend_result.get('direct_response'):
#                 output_lines.append(recommend_result['direct_response'])
#                 output_lines.append("")
#             if recommend_result.get('pivot_topic'):
#                 output_lines.append(recommend_result['pivot_topic'])
#         else:
#             output_lines.append("## 健康建议")
#             output_lines.append("")
#             brief_answer = recommend_result.get('brief_answer', '')
#             health_tips = recommend_result.get('health_tips', '')
#             reminder = recommend_result.get('reminder', '')
#             if brief_answer:
#                 output_lines.append("**核心建议**")
#                 output_lines.append(brief_answer)
#                 output_lines.append("")
#             if health_tips:
#                 output_lines.append("**具体建议**")
#                 output_lines.append(health_tips)
#                 output_lines.append("")
#             if reminder:
#                 output_lines.append("**特别提醒**")
#                 output_lines.append(reminder)
#
#         for line in output_lines:
#             yield f"data: {line}\n\n"
#             await asyncio.sleep(0.01)
#
#         references_json = json.dumps(references, ensure_ascii=False)
#         yield f"data: <reference>{references_json}</reference>\n\n"
#
#     except Exception as e:
#         logger.error(f"大众版健康建议生成失败: {e}", exc_info=True)
#         yield f"data: 抱歉，系统出现问题，请稍后再试\n\n"
#
#
# @router.post("/recommend_old")
# async def public_recommend_endpoint_old(
#     request: PublicRecommendRequest,
#     db: Session = Depends(get_db)
# ):
#     """旧版大众版健康建议接口（单步推荐，流式输出）"""
#     return StreamingResponse(
#         _generate_public_recommend_stream(
#             query=request.query,
#             db=db,
#             model_name=request.model_name
#         ),
#         media_type="text/event-stream",
#         headers={
#             "Cache-Control": "no-cache",
#             "Connection": "keep-alive",
#             "X-Accel-Buffering": "no",
#         }
#     )
