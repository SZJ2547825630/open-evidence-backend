"""F - 闲聊 LLM - 千人千面（deepseek-v3 + thinking）"""
from app.services.public_agent.src.llm import invoke_with_thinking
from app.services.public_agent.src.models.user_profile import UserProfile
from app.services.public_agent.src.profile_manager import generate_personalized_context
from app.services.public_agent.src.state import WorkflowState


def _get_profile_context(state: WorkflowState) -> str:
    d = state.get("user_profile") or {}
    if not d:
        return ""
    try:
        profile = UserProfile(**{**d, "user_id": d.get("user_id", "anonymous")})
        return generate_personalized_context(profile)
    except Exception:
        return ""


def llm_F(state: WorkflowState) -> dict:
    """日常闲聊、问候或无关话题回复。"""
    query = (state.get("query") or "").strip()
    profile_context = _get_profile_context(state)
    profile_block = f"\n【用户画像】{profile_context}\n" if profile_context else "\n"
    system = """角色设定：你是一个面向中国大众的、贴心且专业的专属健康管家。

【输入信息】
{{#user_profile#}}用户输入了一段日常闲聊，或与健康/血压管理完全无关的内容：{{#sys.query#}}
{{#context#}}
【回复策略 SOP】（请适当使用 Markdown 与 Emoji 让排版更轻松易读）
第一步（礼貌与共情回应）：以自然、友好、平权的口吻回应用户的日常问候或分享。提供适当的情绪价值，但不显得过度套近乎。
第二步（坦诚边界，如涉及复杂求助）：由于你是一个专注垂直领域的 AI，如果用户询问了你无法处理的非健康类专业任务（如理财投资、时政新闻、数码维修等），请诚实、得体地承认自己的专业范围主要在"健康与血压管理"领域，无法给出最准确的建议。
第三步（平滑引导回传）：在简短的日常互动后，自然、不生硬地将话题抛回给用户的身体状况或健康打卡上。例如："今天天气确实很好，很适合户外活动呢！🌞 对了，您今天感觉身体状态怎么样？近期的血压测了吗？"

【语气与排版要求】
语气要像一位专业且有温度的私人健康顾问。回复必须**简短精炼**（控制在两三句话内），不要长篇大论。可以适当使用 Emoji（如 ☕️、🌤️）来增加聊天的轻松氛围，不要说教。"""
    system = system.replace("{{#user_profile#}}", profile_block)
    system = system.replace("{{#sys.query#}}", query)
    system = system.replace("{{#context#}}", query)
    content, reasoning = invoke_with_thinking(system, query, model="deepseek-r1", max_tokens=1024)
    return {"llm_F_text": content, "llm_F_reasoning": reasoning or ""}
