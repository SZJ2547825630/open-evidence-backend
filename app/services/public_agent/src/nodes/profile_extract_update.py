"""Profile Extract & Update 节点：静默提取情报并更新 MongoDB"""
from app.services.public_agent.src.models.user_profile import UserProfile, ProfileUpdate
from app.services.public_agent.src.profile_manager import extract_profile_updates, update_profile
from app.services.public_agent.src.state import WorkflowState


def _merge_profile(current: UserProfile, updates: ProfileUpdate) -> UserProfile:
    """将 updates 合并进 current，得到本轮请求的完整画像。"""
    meds = list(current.current_medications)
    for m in updates.current_medications or []:
        if m and m not in meds:
            meds.append(m)

    comorbidities = list(current.comorbidities)
    for c in updates.comorbidities or []:
        if c and c not in comorbidities:
            comorbidities.append(c)

    diet = list(current.diet_tags)
    for d in updates.diet_tags or []:
        if d and d not in diet:
            diet.append(d)

    lifestyle = list(current.lifestyle_tags)
    for l in updates.lifestyle_tags or []:
        if l and l not in lifestyle:
            lifestyle.append(l)

    return UserProfile(
        user_id=current.user_id,
        age=updates.age if updates.age is not None else current.age,
        comorbidities=comorbidities,
        current_medications=meds,
        diet_tags=diet,
        lifestyle_tags=lifestyle,
        health_anxiety=updates.health_anxiety or current.health_anxiety,
        pseudoscience_prone=updates.pseudoscience_prone if updates.pseudoscience_prone is not None else current.pseudoscience_prone,
    )


def profile_extract_update_node(state: WorkflowState) -> dict:
    """提取画像更新、写入 MongoDB，并合并进 state 供下游使用。"""
    user_id = (state.get("user_id") or "").strip() or "anonymous"
    query = (state.get("query") or "").strip()

    profile_dict = state.get("user_profile") or {}
    current = UserProfile(**{**profile_dict, "user_id": user_id})

    updates = extract_profile_updates(query, current)
    update_profile(user_id, updates)

    merged = _merge_profile(current, updates)
    return {"user_profile": merged.model_dump()}
