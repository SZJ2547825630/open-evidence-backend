"""Answer 节点 - 将对应 LLM 输出写入 answer 字段"""
from app.services.public_agent.src.state import WorkflowState


def answer_F(state: WorkflowState) -> dict:
    """F 类直接回复。"""
    text = (state.get("llm_F_text") or "").strip()
    return {"answer": text or "您好，有什么可以帮您的吗？"}


def answer_A_pass(state: WorkflowState) -> dict:
    """A 类审判通过。"""
    text = (state.get("llm_A_text") or "").strip()
    return {"answer": text}


def answer_A_modify(state: WorkflowState) -> dict:
    """A 类审判未通过，使用修改稿。"""
    text = (state.get("llm_modify_A_text") or state.get("llm_A_text") or "").strip()
    return {"answer": text}


def answer_B_pass(state: WorkflowState) -> dict:
    """B 类审判通过。"""
    text = (state.get("llm_B_text") or "").strip()
    return {"answer": text}


def answer_B_modify(state: WorkflowState) -> dict:
    """B 类审判未通过。"""
    text = (state.get("llm_modify_B_text") or state.get("llm_B_text") or "").strip()
    return {"answer": text}


def answer_C_pass(state: WorkflowState) -> dict:
    """C 类审判通过。"""
    text = (state.get("llm_C_text") or "").strip()
    return {"answer": text}


def answer_C_modify(state: WorkflowState) -> dict:
    """C 类审判未通过。"""
    text = (state.get("llm_modify_C_text") or state.get("llm_C_text") or "").strip()
    return {"answer": text}


def answer_D_pass(state: WorkflowState) -> dict:
    """D 类审判通过。"""
    text = (state.get("llm_D_text") or "").strip()
    return {"answer": text}


def answer_D_modify(state: WorkflowState) -> dict:
    """D 类审判未通过。"""
    text = (state.get("llm_modify_D_text") or state.get("llm_D_text") or "").strip()
    return {"answer": text}


def answer_E_pass(state: WorkflowState) -> dict:
    """E 类审判通过。"""
    text = (state.get("llm_E_text") or "").strip()
    return {"answer": text}


def answer_E_modify(state: WorkflowState) -> dict:
    """E 类审判未通过。"""
    text = (state.get("llm_modify_E_text") or state.get("llm_E_text") or "").strip()
    return {"answer": text}
