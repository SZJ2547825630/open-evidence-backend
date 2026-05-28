"""M3｜红旗校验与状态机 - 与 Dify code 节点内容一致"""
import json

from app.services.public_agent.src.state import WorkflowState


def safety_router(state: WorkflowState) -> dict:
    """解析 unified_llm 输出的 JSON，计算 final_route 和 bp_level。"""
    raw_json = (state.get("unified_llm_text") or "").strip()
    try:
        clean_str = raw_json.strip().strip("`").removeprefix("json")
        data = json.loads(clean_str)
    except Exception:
        data = {"intents": ["F"]}

    metrics = data.get("metrics_A", {})
    sbp = metrics.get("sbp")
    dbp = metrics.get("dbp")
    symptoms = data.get("risk_C", {}).get("symptoms", [])
    intents = data.get("intents", [])

    bp_level = "数据未提供"
    if sbp and dbp:
        if sbp >= 140 or dbp >= 90:
            bp_level = "处于偏高水平（高血压）"
        elif sbp >= 120 or dbp >= 80:
            bp_level = "处于正常高值（高血压前期）"
        else:
            bp_level = "在正常范围内"

    red_flags = {
        "胸痛",
        "呼吸困难",
        "意识改变",
        "昏厥",
        "抽搐",
        "肢体无力",
        "言语不清",
        "面瘫",
        "严重头痛",
        "剧烈眩晕",
        "一侧无力",
    }
    has_red_flag = (
        any(any(rf in str(sym) for rf in red_flags) for sym in symptoms)
        if symptoms
        else False
    )

    final_route = "F"

    if has_red_flag or "E" in intents:
        final_route = "E"
    elif (sbp is not None and sbp >= 180) or (dbp is not None and dbp >= 120):
        final_route = "E"
    else:
        if "D" in intents:
            final_route = "D"
        elif "C" in intents:
            final_route = "C"
        elif "A" in intents:
            final_route = "A"
        elif "B" in intents:
            final_route = "B"
        elif "F" in intents:
            final_route = "F"

    return {"final_route": final_route, "bp_level": bp_level}
