"""用户画像管理：读取、提取、静默更新（情报分析 + 数据持久化）"""
import json
import logging
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from app.services.public_agent.src.config import MongoDBConfig
from app.services.public_agent.src.llm import get_llm
from app.services.public_agent.src.models.user_profile import UserProfile, ProfileUpdate

logger = logging.getLogger(__name__)

# MongoDB 连接（懒加载）
_mongo_client = None
_mongo_coll = None


def _get_collection():
    global _mongo_client, _mongo_coll
    if _mongo_coll is None:
        try:
            from pymongo import MongoClient
            cfg = MongoDBConfig.from_env()
            _mongo_client = MongoClient(cfg.uri)
            db = _mongo_client[cfg.database]
            _mongo_coll = db[cfg.collection]
            try:
                _mongo_coll.create_index("user_id", unique=True)
            except Exception as idx_err:
                # 索引已存在（如由 setup 脚本预建）时忽略
                if getattr(idx_err, "code", None) not in (85, 86):
                    raise
        except Exception as e:
            logger.warning("MongoDB 未连接，用户画像将使用内存缓存: %s", e)
            _mongo_coll = "__no_db__"  # 标记为无 DB
    return _mongo_coll if _mongo_coll != "__no_db__" else None


def read_profile(user_id: str | None) -> UserProfile:
    """根据 user_id 从 MongoDB 读取画像，无则返回空画像。"""
    if not user_id or not user_id.strip():
        return UserProfile(user_id="anonymous")

    coll = _get_collection()
    if coll is None:
        return UserProfile(user_id=user_id.strip())

    doc = coll.find_one({"user_id": user_id.strip()})
    if doc is None:
        return UserProfile(user_id=user_id.strip())

    return UserProfile(
        user_id=doc.get("user_id", user_id),
        age=doc.get("age"),
        comorbidities=doc.get("comorbidities", []),
        current_medications=doc.get("current_medications", []),
        diet_tags=doc.get("diet_tags", []),
        lifestyle_tags=doc.get("lifestyle_tags", []),
        health_anxiety=doc.get("health_anxiety", "Medium"),
        pseudoscience_prone=doc.get("pseudoscience_prone", False),
    )


PROMPT_EXTRACT_PROFILE = """你是一个医疗情报分析官。请分析用户输入，对比现有画像，提取可补充或更新的画像信息。

现有画像：{current_profile_json}
用户输入：{user_query}

【规则】
1. 只输出需要更新的字段（JSON），未提及的字段不要输出。
2. 数组类字段（comorbidities、current_medications、diet_tags、lifestyle_tags）仅输出本次对话中**新发现**的项。
3. age 为数字；health_anxiety 为 High/Medium/Low；pseudoscience_prone 为 true/false。
4. 若无法提取任何新信息，输出 {{}}。

【示例】
用户说"我最近在吃倍他乐克" → {{"current_medications": ["倍他乐克"]}}
用户说"我有糖尿病" → {{"comorbidities": ["糖尿病"]}}
用户说"我经常熬夜" → {{"lifestyle_tags": ["熬夜"]}}
用户说"我很担心血压" → {{"health_anxiety": "High"}}

输出合法 JSON，不要 ```json 修饰符。"""


def extract_profile_updates(user_query: str, current_profile: UserProfile) -> ProfileUpdate:
    """利用 LLM 从用户输入中提取画像更新。"""
    profile_json = current_profile.model_dump_json(exclude={"user_id"}, exclude_none=True)
    system = PROMPT_EXTRACT_PROFILE.format(
        current_profile_json=profile_json,
        user_query=user_query,
    )
    llm = get_llm(None, model="deepseek-v3", temperature=0, max_tokens=512)
    r = llm.invoke([SystemMessage(content=system), HumanMessage(content=user_query)])
    text = (r.content or "").strip()
    if text:
        text = text.strip().strip("`").removeprefix("json")
    try:
        data = json.loads(text) if text else {}
    except json.JSONDecodeError:
        return ProfileUpdate()

    return ProfileUpdate(
        age=data.get("age"),
        comorbidities=data.get("comorbidities", []),
        current_medications=data.get("current_medications", []),
        diet_tags=data.get("diet_tags", []),
        lifestyle_tags=data.get("lifestyle_tags", []),
        health_anxiety=data.get("health_anxiety"),
        pseudoscience_prone=data.get("pseudoscience_prone"),
    )


def update_profile(user_id: str | None, updates: ProfileUpdate) -> bool:
    """静默更新画像到 MongoDB（$addToSet 确保标签不重复）。"""
    if not user_id or not user_id.strip():
        return False

    coll = _get_collection()
    if coll is None:
        return False

    update_doc: dict[str, Any] = {}
    if updates.age is not None:
        update_doc["age"] = updates.age
    if updates.health_anxiety:
        update_doc["health_anxiety"] = updates.health_anxiety
    if updates.pseudoscience_prone is not None:
        update_doc["pseudoscience_prone"] = updates.pseudoscience_prone

    add_to_set: dict[str, Any] = {}
    for field, val in [
        ("comorbidities", updates.comorbidities),
        ("current_medications", updates.current_medications),
        ("diet_tags", updates.diet_tags),
        ("lifestyle_tags", updates.lifestyle_tags),
    ]:
        if val:
            add_to_set[field] = {"$each": val}

    if not update_doc and not add_to_set:
        return False

    try:
        mongo_update: dict[str, Any] = {"$set": update_doc} if update_doc else {}
        if add_to_set:
            mongo_update["$addToSet"] = add_to_set
        coll.update_one(
            {"user_id": user_id.strip()},
            {**{"$setOnInsert": {"user_id": user_id.strip()}}, **mongo_update},
            upsert=True,
        )
        for tag in updates.comorbidities or []:
            logger.info("检测到新标签：共病 %s，已存入数据库", tag)
        for tag in updates.current_medications or []:
            logger.info("检测到新标签：用药 %s，已存入数据库", tag)
        for tag in updates.diet_tags or []:
            logger.info("检测到新标签：饮食 %s，已存入数据库", tag)
        for tag in updates.lifestyle_tags or []:
            logger.info("检测到新标签：作息 %s，已存入数据库", tag)
        return True
    except Exception as e:
        logger.warning("画像更新失败: %s", e)
        return False


def generate_personalized_context(profile: UserProfile) -> str:
    """根据画像生成可注入 Prompt 的千人千面上下文。"""
    parts = []
    if profile.age:
        parts.append(f"用户是一位约 {profile.age} 岁的患者")
    else:
        parts.append("用户是一位高血压相关咨询者")

    if profile.comorbidities:
        for c in profile.comorbidities:
            if "痛风" in c:
                parts.append("患有痛风，饮食建议严禁推荐高嘌呤食物")
                break
    if profile.health_anxiety == "High":
        parts.append("用户非常焦虑，语气请务必极其温柔")
    elif profile.health_anxiety == "Low":
        parts.append("用户心态较平稳，可适当简洁回复")

    if profile.pseudoscience_prone:
        parts.append("用户易轻信偏方，需温和辟谣并引导科学认知")

    if profile.current_medications:
        parts.append(f"当前用药：{', '.join(profile.current_medications)}，回答时需考虑药物相互作用")

    if not parts:
        return ""
    return "。".join(parts) + "。"
