"""LangGraph 工作流状态：与 Dify hyper-optimized 一致 + 用户画像"""
from typing import Optional, TypedDict


class WorkflowState(TypedDict, total=False):
    """图状态：各节点读写约定字段。"""

    # ========== 输入 ==========
    user_id: Optional[str]
    query: str

    # ========== 用户画像（dict 形式，便于 state 合并）==========
    user_profile: dict  # 读取的画像（UserProfile.model_dump()）

    # ========== M1 start / M2 unified_llm ==========
    unified_llm_text: str

    # ========== M3 safety_router ==========
    final_route: str  # "F" | "E" | "A" | "B" | "C" | "D"
    bp_level: str

    # ========== F 路径 ==========
    llm_F_text: str
    llm_F_reasoning: str

    # ========== A 路径 ==========
    llm_A_text: str
    llm_A_reasoning: str
    llm_judge_A_text: str
    llm_modify_A_text: str
    rag_A_result: str
    rag_A_raw_results: list

    # ========== B 路径 ==========
    llm_B_text: str
    llm_B_reasoning: str
    llm_judge_B_text: str
    llm_modify_B_text: str
    rag_B_result: str
    rag_B_raw_results: list

    # ========== C 路径 ==========
    llm_C_text: str
    llm_C_reasoning: str
    llm_judge_C_text: str
    llm_modify_C_text: str
    rag_C_result: str
    rag_C_raw_results: list

    # ========== D 路径 ==========
    llm_D_text: str
    llm_D_reasoning: str
    llm_judge_D_text: str
    llm_modify_D_text: str
    rag_D_result: str
    rag_D_raw_results: list

    # ========== E 路径 ==========
    llm_E_text: str
    llm_E_reasoning: str
    llm_judge_E_text: str
    llm_modify_E_text: str
    rag_E_result: str
    rag_E_raw_results: list

    # ========== 改写器输出（各类检索词）==========
    rewriter_A_text: str
    rewriter_B_text: str
    rewriter_C_text: str
    rewriter_D_text: str
    rewriter_E_text: str

    # ========== 统一出口 ==========
    answer: str
