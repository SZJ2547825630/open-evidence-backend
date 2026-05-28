"""
RAG 桥接：直接复用 open-evidence-backend 的 ClinicalRetriever

由于 public_agent 现在位于 open-evidence-backend 项目内部，
直接通过 Python 包导入使用 ClinicalRetriever，无需 sys.path 操作。
调用方式参照 clinical.py 端点的检索逻辑。
"""
import logging
from typing import List

logger = logging.getLogger(__name__)

_CLINICAL_RETRIEVER = None
_RETRIEVER_INITIALIZED = False


def _init_retriever() -> bool:
    """初始化 ClinicalRetriever（懒加载，复用现有检索服务）"""
    global _CLINICAL_RETRIEVER, _RETRIEVER_INITIALIZED

    if _RETRIEVER_INITIALIZED:
        return _CLINICAL_RETRIEVER is not None

    _RETRIEVER_INITIALIZED = True

    try:
        from app.services.RAG_services.RAG_Model.clinical_retriever import ClinicalRetriever
        from app.services.RAG_services.RAG_Model.retriever import HybridRetriever
        from app.services.RAG_services.evidence_retriever_service import get_evidence_retriever
        from dataclasses import replace

        evidence_retriever = get_evidence_retriever()

        clinical_config = replace(
            evidence_retriever.config,
            score_threshold=0.0,
        )
        clinical_retriever_instance = HybridRetriever(
            vector_store=evidence_retriever.vector_store,
            config=clinical_config,
        )
        reranker = getattr(evidence_retriever, "reranker", None)
        disable_rerank = reranker is None

        _CLINICAL_RETRIEVER = ClinicalRetriever(
            vector_store=evidence_retriever.vector_store,
            retriever=clinical_retriever_instance,
            config=clinical_config,
            reranker=reranker,
            disable_rerank=disable_rerank,
        )
        logger.info(
            "大众版Agent检索桥接初始化成功 (rerank=%s)",
            "on" if reranker and not disable_rerank else "off",
        )
        return True
    except Exception as e:
        logger.exception("大众版Agent检索桥接初始化失败: %s", e)
        return False


def clinical_retrieve(
    search_query: str,
    top_k: int = 4,
    score_threshold: float = 0.0,
) -> List[dict]:
    """
    使用 ClinicalRetriever.retrieve() 执行检索（与 clinical.py 端点调用方式一致）

    Args:
        search_query: 改写后的检索词（来自 rewriter A/B/C/D/E）
        top_k: 返回条数
        score_threshold: 相似度阈值，0 表示仅按条数截断

    Returns:
        [{"heading_path", "topic", "scenario", "strength", "evidence_level",
          "rec_text", "supporting_context", ...}, ...]
    """
    if not _init_retriever() or _CLINICAL_RETRIEVER is None:
        return []

    q = (search_query or "").strip()
    if not q:
        return []

    try:
        from app.db.base import SessionLocal

        db = SessionLocal()
        try:
            results = _CLINICAL_RETRIEVER.retrieve(
                query=q,
                patient_info={},
                top_k=top_k,
                db=db,
                score_threshold=score_threshold,
            )
        finally:
            db.close()
    except Exception as e:
        logger.warning("临床检索失败: %s", e)
        return []

    out = []
    for r in results:
        item = {
            "rec_id": getattr(r, "rec_id", ""),
            "scenario": getattr(r, "scenario", ""),
            "rec_text": getattr(r, "rec_text", ""),
            "topic": getattr(r, "topic", ""),
            "guideline_title": getattr(r, "guideline_title", ""),
            "guideline_id": getattr(r, "guideline_id", ""),
            "strength": getattr(r, "strength", None),
            "evidence_level": getattr(r, "evidence_level", None),
            "applicability": getattr(r, "applicability", None) or {},
            "supporting_context": getattr(r, "supporting_context", None),
            "heading_path": getattr(r, "heading_path", None),
            "match_reason": getattr(r, "match_reason", None),
            "score": float(getattr(r, "score", 0) or 0),
            "final_score": float(getattr(r, "final_score", 0) or 0),
        }
        out.append(item)
    return out
