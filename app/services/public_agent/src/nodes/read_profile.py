"""Read Profile 节点：根据 user_id 从 MongoDB 读取画像"""
from app.services.public_agent.src.profile_manager import read_profile
from app.services.public_agent.src.state import WorkflowState


def read_profile_node(state: WorkflowState) -> dict:
    """从 MongoDB 读取用户画像，写入 state。"""
    user_id = (state.get("user_id") or "").strip() or "anonymous"
    profile = read_profile(user_id)
    return {"user_profile": profile.model_dump()}
