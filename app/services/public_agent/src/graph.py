"""LangGraph 主图：Dify hyper-optimized 工作流 + 用户画像"""
from langgraph.graph import StateGraph, END
from app.services.public_agent.src.state import WorkflowState
from app.services.public_agent.src.nodes.read_profile import read_profile_node
from app.services.public_agent.src.nodes.profile_extract_update import profile_extract_update_node
from app.services.public_agent.src.nodes.unified_llm import unified_llm
from app.services.public_agent.src.nodes.safety_router import safety_router
from app.services.public_agent.src.nodes.llm_f import llm_F
from app.services.public_agent.src.nodes.rewriters import (
    rewriter_A,
    rewriter_B,
    rewriter_C,
    rewriter_D,
    rewriter_E,
)
from app.services.public_agent.src.nodes.rag import (
    knowledge_retrieval_A,
    knowledge_retrieval_B,
    knowledge_retrieval_C,
    knowledge_retrieval_D,
    knowledge_retrieval_E,
)
from app.services.public_agent.src.nodes.llm_main import llm_A, llm_B, llm_C, llm_D, llm_E
from app.services.public_agent.src.nodes.judges import judge_A, judge_B, judge_C, judge_D, judge_E
from app.services.public_agent.src.nodes.llm_modify import modify_A, modify_B, modify_C, modify_D, modify_E
from app.services.public_agent.src.nodes.answer import (
    answer_F,
    answer_A_pass,
    answer_A_modify,
    answer_B_pass,
    answer_B_modify,
    answer_C_pass,
    answer_C_modify,
    answer_D_pass,
    answer_D_modify,
    answer_E_pass,
    answer_E_modify,
)


def _route_pass_A(state: WorkflowState) -> str:
    """审判官 A：pass 或 modify。"""
    t = (state.get("llm_judge_A_text") or "").strip()
    return "pass" if '"pass": true' in t else "modify"


def _route_pass_B(state: WorkflowState) -> str:
    t = (state.get("llm_judge_B_text") or "").strip()
    return "pass" if '"pass": true' in t else "modify"


def _route_pass_C(state: WorkflowState) -> str:
    t = (state.get("llm_judge_C_text") or "").strip()
    return "pass" if '"pass": true' in t else "modify"


def _route_pass_D(state: WorkflowState) -> str:
    t = (state.get("llm_judge_D_text") or "").strip()
    return "pass" if '"pass": true' in t else "modify"


def _route_pass_E(state: WorkflowState) -> str:
    t = (state.get("llm_judge_E_text") or "").strip()
    return "pass" if '"pass": true' in t else "modify"


def build_graph():
    """主图：与 Dify hyper-optimized 工作流一致。"""
    g = StateGraph(WorkflowState)

    # 用户画像：Read Profile -> M2 Extract -> Profile Extract & Update
    g.add_node("read_profile", read_profile_node)
    g.add_node("unified_llm", unified_llm)
    g.add_node("profile_extract_update", profile_extract_update_node)
    g.add_node("safety_router", safety_router)
    g.add_node("llm_F", llm_F)
    g.add_node("answer_F", answer_F)

    # A 路径
    g.add_node("rewriter_A", rewriter_A)
    g.add_node("rag_A", knowledge_retrieval_A)
    g.add_node("llm_A", llm_A)
    g.add_node("judge_A", judge_A)
    g.add_node("answer_A_pass", answer_A_pass)
    g.add_node("modify_A", modify_A)
    g.add_node("answer_A_modify", answer_A_modify)

    # B 路径
    g.add_node("rewriter_B", rewriter_B)
    g.add_node("rag_B", knowledge_retrieval_B)
    g.add_node("llm_B", llm_B)
    g.add_node("judge_B", judge_B)
    g.add_node("answer_B_pass", answer_B_pass)
    g.add_node("modify_B", modify_B)
    g.add_node("answer_B_modify", answer_B_modify)

    # C 路径
    g.add_node("rewriter_C", rewriter_C)
    g.add_node("rag_C", knowledge_retrieval_C)
    g.add_node("llm_C", llm_C)
    g.add_node("judge_C", judge_C)
    g.add_node("answer_C_pass", answer_C_pass)
    g.add_node("modify_C", modify_C)
    g.add_node("answer_C_modify", answer_C_modify)

    # D 路径
    g.add_node("rewriter_D", rewriter_D)
    g.add_node("rag_D", knowledge_retrieval_D)
    g.add_node("llm_D", llm_D)
    g.add_node("judge_D", judge_D)
    g.add_node("answer_D_pass", answer_D_pass)
    g.add_node("modify_D", modify_D)
    g.add_node("answer_D_modify", answer_D_modify)

    # E 路径
    g.add_node("rewriter_E", rewriter_E)
    g.add_node("rag_E", knowledge_retrieval_E)
    g.add_node("llm_E", llm_E)
    g.add_node("judge_E", judge_E)
    g.add_node("answer_E_pass", answer_E_pass)
    g.add_node("modify_E", modify_E)
    g.add_node("answer_E_modify", answer_E_modify)

    def _route_first(state: WorkflowState) -> str:
        """第一层路由：F | E | A | B | D | C"""
        r = (state.get("final_route") or "").strip().upper()
        if r == "F":
            return "F"
        return r if r in ("E", "A", "B", "D", "C") else "C"

    # 入口：Read Profile -> M2 -> Profile Extract & Update -> Safety Router
    g.set_entry_point("read_profile")
    g.add_edge("read_profile", "unified_llm")
    g.add_edge("unified_llm", "profile_extract_update")
    g.add_edge("profile_extract_update", "safety_router")
    g.add_conditional_edges(
        "safety_router",
        _route_first,
        {
            "F": "llm_F",
            "E": "rewriter_E",
            "A": "rewriter_A",
            "B": "rewriter_B",
            "D": "rewriter_D",
            "C": "rewriter_C",
        },
    )

    # F 路径
    g.add_edge("llm_F", "answer_F")
    g.add_edge("answer_F", END)

    # A 路径：rewriter -> rag -> llm -> judge -> pass/modify -> answer -> END
    g.add_edge("rewriter_A", "rag_A")
    g.add_edge("rag_A", "llm_A")
    g.add_edge("llm_A", "judge_A")
    g.add_conditional_edges("judge_A", _route_pass_A, {"pass": "answer_A_pass", "modify": "modify_A"})
    g.add_edge("answer_A_pass", END)
    g.add_edge("modify_A", "answer_A_modify")
    g.add_edge("answer_A_modify", END)

    # B 路径
    g.add_edge("rewriter_B", "rag_B")
    g.add_edge("rag_B", "llm_B")
    g.add_edge("llm_B", "judge_B")
    g.add_conditional_edges("judge_B", _route_pass_B, {"pass": "answer_B_pass", "modify": "modify_B"})
    g.add_edge("answer_B_pass", END)
    g.add_edge("modify_B", "answer_B_modify")
    g.add_edge("answer_B_modify", END)

    # C 路径
    g.add_edge("rewriter_C", "rag_C")
    g.add_edge("rag_C", "llm_C")
    g.add_edge("llm_C", "judge_C")
    g.add_conditional_edges("judge_C", _route_pass_C, {"pass": "answer_C_pass", "modify": "modify_C"})
    g.add_edge("answer_C_pass", END)
    g.add_edge("modify_C", "answer_C_modify")
    g.add_edge("answer_C_modify", END)

    # D 路径
    g.add_edge("rewriter_D", "rag_D")
    g.add_edge("rag_D", "llm_D")
    g.add_edge("llm_D", "judge_D")
    g.add_conditional_edges("judge_D", _route_pass_D, {"pass": "answer_D_pass", "modify": "modify_D"})
    g.add_edge("answer_D_pass", END)
    g.add_edge("modify_D", "answer_D_modify")
    g.add_edge("answer_D_modify", END)

    # E 路径
    g.add_edge("rewriter_E", "rag_E")
    g.add_edge("rag_E", "llm_E")
    g.add_edge("llm_E", "judge_E")
    g.add_conditional_edges("judge_E", _route_pass_E, {"pass": "answer_E_pass", "modify": "modify_E"})
    g.add_edge("answer_E_pass", END)
    g.add_edge("modify_E", "answer_E_modify")
    g.add_edge("answer_E_modify", END)

    return g.compile()