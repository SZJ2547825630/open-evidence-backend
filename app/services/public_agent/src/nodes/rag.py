"""知识检索节点 - 方案 B2：复用 ClinicalRetriever 检索逻辑（ChromaDB + BGE + SPLADE + Reranker）"""
import logging

from app.services.public_agent.src.rag_clinical_bridge import clinical_retrieve

logger = logging.getLogger(__name__)


def _format_retrieval_results(results: list) -> str:
    """将临床检索结果格式化为可注入 Prompt 的上下文字符串"""
    if not results:
        return ""
    parts = []
    for r in results:
        item_parts = []
        if r.get("heading_path"):
            item_parts.append(f"【章节】{r['heading_path']}")
        if r.get("topic"):
            item_parts.append(f"【主题】{r['topic']}")
        if r.get("scenario"):
            item_parts.append(f"【推荐场景】{r['scenario']}")
        strength = r.get("strength")
        evidence_level = r.get("evidence_level")
        if strength or evidence_level:
            item_parts.append(f"【推荐等级】{(strength or '').strip()} {(evidence_level or '').strip()}".strip())
        if r.get("rec_text"):
            item_parts.append(f"【具体建议】{r['rec_text']}")
        if r.get("supporting_context"):
            ctx = r["supporting_context"]
            if len(ctx) > 300:
                ctx = ctx[:300] + "..."
            item_parts.append(f"【依据说明】{ctx}")
        if item_parts:
            parts.append("\n".join(item_parts))
    if not parts:
        return ""
    return "\n\n---\n\n".join(parts)


def _knowledge_retrieve_local(query: str, top_k: int = 4) -> tuple[str, list]:
    """
    使用 ClinicalRetriever 本地检索，返回 (格式化的上下文字符串, 原始结果列表)。
    query 来自 rewriter A/B/C/D/E 输出的检索词。
    """
    results = clinical_retrieve(search_query=query, top_k=top_k, score_threshold=0.0)
    if not results:
        return _fallback_placeholder(query), []
    return _format_retrieval_results(results), results


def _fallback_placeholder(query: str) -> str:
    """检索不可用或无结果时的占位上下文"""
    return f"""【高血压知识库参考】
根据检索词「{query}」未能从临床检索服务获取到结果（或服务不可用），以下为通用参考：
- 血压分级标准：正常<120/80，正常高值120-139/80-89，高血压≥140/90
- 测量规范：静坐5分钟、袖带与心脏齐平、避免咖啡因
- 晨峰现象：早晨起床后血压自然偏高，属生理节律
- 用药原则：遵医嘱、不可擅自停药
- 导诊：心血管内科、高血压专病门诊"""


def knowledge_retrieval_A(state: dict) -> dict:
    """A 类知识检索（ClinicalRetriever 本地检索）"""
    q = (state.get("rewriter_A_text") or "").strip()
    ctx, raw = _knowledge_retrieve_local(q or "血压分级 收缩压 舒张压", top_k=4)
    return {"rag_A_result": ctx, "rag_A_raw_results": raw}


def knowledge_retrieval_B(state: dict) -> dict:
    """B 类知识检索（ClinicalRetriever 本地检索）"""
    q = (state.get("rewriter_B_text") or "").strip()
    ctx, raw = _knowledge_retrieve_local(q or "晨峰 血压波动 测量规范", top_k=4)
    return {"rag_B_result": ctx, "rag_B_raw_results": raw}


def knowledge_retrieval_C(state: dict) -> dict:
    """C 类知识检索（ClinicalRetriever 本地检索）"""
    q = (state.get("rewriter_C_text") or "").strip()
    ctx, raw = _knowledge_retrieve_local(q or "高血压病因 危险因素 并发症", top_k=4)
    return {"rag_C_result": ctx, "rag_C_raw_results": raw}


def knowledge_retrieval_D(state: dict) -> dict:
    """D 类知识检索（ClinicalRetriever 本地检索）"""
    q = (state.get("rewriter_D_text") or "").strip()
    ctx, raw = _knowledge_retrieve_local(q or "低钠饮食 运动 降压药 复查", top_k=4)
    return {"rag_D_result": ctx, "rag_D_raw_results": raw}


def knowledge_retrieval_E(state: dict) -> dict:
    """E 类知识检索（ClinicalRetriever 本地检索）"""
    q = (state.get("rewriter_E_text") or "").strip()
    ctx, raw = _knowledge_retrieve_local(q or "心血管内科 急诊 就诊准备", top_k=4)
    return {"rag_E_result": ctx, "rag_E_raw_results": raw}


def format_evidence_sources(raw_results: list) -> str:
    """
    将 RAG 原始结果格式化为证据来源列表。
    格式：### 证据来源
    - 《书名》（年份）：A/B级，rec_text 摘要
    """
    import re
    if not raw_results:
        return ""
    lines = []
    seen = set()
    for r in raw_results:
        title = (r.get("guideline_title") or "").strip() or "未命名指南"
        year = ""
        m = re.search(r"(\d{4})", title)
        if m:
            year = m.group(1)
        strength = (r.get("strength") or "").strip()
        evidence_level = (r.get("evidence_level") or "").strip()
        grade = " ".join(filter(None, [strength, evidence_level])).strip() or "—"
        rec_text = (r.get("rec_text") or "").strip()
        if len(rec_text) > 100:
            rec_text = rec_text[:100].rstrip() + "…"
        key = (title, rec_text[:80])
        if key in seen:
            continue
        seen.add(key)
        line = f"- 《{title}》（{year or '—'}）：{grade}，{rec_text}" if rec_text else f"- 《{title}》（{year or '—'}）：{grade}"
        lines.append(line)
    if not lines:
        return ""
    return "### 证据来源\n" + "\n".join(lines)
