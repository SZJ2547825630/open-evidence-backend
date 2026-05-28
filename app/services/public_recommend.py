"""
大众版推荐服务 (app/services/public_recommend.py)

面向普通患者和健康追求者，提供通俗易懂的健康建议
复用临床版的检索系统，简化输出格式
"""

import json
import logging
import re
from typing import Any, Dict, List, Optional

from app.utils.llm_config import create_llm_client_from_settings, get_default_llm_model_name

logger = logging.getLogger(__name__)

DEFAULT_MODEL_NAME = get_default_llm_model_name()

# 提示词文件路径
PROMPT_PUBLIC_RECOMMEND_FILE_PATH = Path(__file__).parent / "prompts" / "public_recommend.txt"


def _create_llm_client(model_name: str = None):
    """创建LLM客户端（遵循项目规范）"""
    return create_llm_client_from_settings(
        model_name=model_name or DEFAULT_MODEL_NAME,
        timeout=90  # 大众版处理相对简单，超时可以短一些
    )


def _load_prompt(prompt_file: Path) -> str:
    """加载提示词文件"""
    try:
        with open(prompt_file, 'r', encoding='utf-8') as f:
            return f.read()
    except FileNotFoundError:
        logger.error(f"提示词文件不存在: {prompt_file}")
        return ""


def _format_recommendations_for_public(retrieved_recommendations: List[Dict]) -> str:
    """
    格式化Recommendation列表用于大众版提示词
    相比临床版，简化了很多专业字段
    """
    rec_text_parts = []
    
    for idx, rec in enumerate(retrieved_recommendations, 1):
        parts = [f"\n## 推荐{idx}"]
        
        # 话题分类（保留，帮助LLM理解内容类型）
        topic = rec.get('topic', '其他')
        parts.append(f"**类型**：{topic}")
        
        # 推荐内容（核心内容）
        rec_text = rec.get('rec_text', '')
        parts.append(f"**内容**：{rec_text}")
        
        # 适用条件（简化版）
        applicability = rec.get('applicability', {})
        if applicability:
            app_parts = []
            if applicability.get('population'):
                app_parts.append(f"适用于：{applicability['population']}")
            if applicability.get('thresholds'):
                thresholds_str = "、".join(applicability['thresholds'])
                app_parts.append(f"参考标准：{thresholds_str}")
            if app_parts:
                parts.append(f"**适用范围**：{'; '.join(app_parts)}")
        
        rec_text_parts.append("\n".join(parts))
    
    return "\n".join(rec_text_parts)


def _extract_xml_tag(text: str, tag_name: str) -> Optional[str]:
    """提取单个 XML 标签内容（不区分大小写、允许标签名前后有空白）。"""
    pattern = rf'<{re.escape(tag_name.strip())}>\s*(.*?)\s*</{re.escape(tag_name.strip())}>'
    match = re.search(pattern, text, re.DOTALL | re.IGNORECASE)
    return match.group(1).strip() if match else None


def _extract_public_response(response_text: str) -> Dict[str, Any]:
    """
    从 LLM 响应中提取全部 XML 标签，覆盖四种输出模式。
    提示词中的标签：response_type, standard_advice(detailed_guidance/brief_answer/reminder),
    emergency_alert(alert_header/action_directive/reasoning),
    emotional_support(empathy_statement/comforting_perspective/soft_suggestion),
    boundary_handling(direct_response/pivot_topic)。
    """
    all_tags = [
        'response_type',
        'brief_answer', 'detailed_guidance', 'reminder',
        'alert_header', 'action_directive', 'reasoning',
        'empathy_statement', 'comforting_perspective', 'soft_suggestion',
        'direct_response', 'pivot_topic',
    ]
    result: Dict[str, Any] = {}
    for tag in all_tags:
        value = _extract_xml_tag(response_text, tag)
        if value is not None:
            result[tag] = value
    # 兼容旧字段：health_tips 优先取 detailed_guidance（与提示词一致）
    result.setdefault('health_tips', result.get('detailed_guidance'))
    return result


def extract_user_features(query: str) -> Dict[str, Any]:
    """
    从用户问题中提取用户特征（简化版，面向大众）
    
    相比临床版的患者特征提取，这里更宽松，不假设用户是患者
    """
    features = {
        "age": None,
        "age_group": None,
        "gender": None,
        "health_concerns": [],  # 健康关注点，而非"合并症"
        "query_type": None      # 问题类型
    }
    
    # 年龄提取
    age_match = re.search(r'(\d+)\s*岁', query)
    if age_match:
        features["age"] = int(age_match.group(1))
        if features["age"] >= 65:
            features["age_group"] = "老年人"
        elif features["age"] >= 40:
            features["age_group"] = "中年人"
        elif features["age"] >= 18:
            features["age_group"] = "成年人"
        else:
            features["age_group"] = "青少年"
    elif "老年" in query or "老人" in query:
        features["age_group"] = "老年人"
    elif "中年" in query:
        features["age_group"] = "中年人"
    
    # 性别提取
    if "男" in query and "女" not in query:
        features["gender"] = "男性"
    elif "女" in query and "男" not in query:
        features["gender"] = "女性"
    
    # 健康关注点提取（用更通俗的方式）
    health_keywords = {
        "血压高": "高血压",
        "高血压": "高血压",
        "血糖高": "糖尿病",
        "糖尿病": "糖尿病",
        "心脏病": "心脏病",
        "冠心病": "心脏病",
        "肾病": "肾脏问题",
        "肥胖": "体重管理",
        "超重": "体重管理",
        "胆固醇": "血脂问题",
        "血脂": "血脂问题",
        "头晕": "头晕",
        "头痛": "头痛"
    }
    for keyword, concern in health_keywords.items():
        if keyword in query and concern not in features["health_concerns"]:
            features["health_concerns"].append(concern)
    
    # 问题类型识别（面向大众的分类）
    type_keywords = {
        "预防": ["预防", "怎么避免", "如何防止"],
        "症状": ["症状", "表现", "感觉"],
        "饮食": ["吃什么", "饮食", "能吃", "不能吃", "忌口"],
        "运动": ["运动", "锻炼", "活动"],
        "用药": ["吃药", "用药", "药物"],
        "检查": ["检查", "化验", "体检"],
        "治疗": ["治疗", "怎么办", "如何治"],
        "生活方式": ["生活", "习惯", "作息"]
    }
    for qtype, keywords in type_keywords.items():
        if any(kw in query for kw in keywords):
            features["query_type"] = qtype
            break
    
    return features


def format_user_features_for_prompt(features: Dict[str, Any]) -> str:
    """将用户特征格式化为提示词用的字符串"""
    parts = []
    
    if features.get("age"):
        parts.append(f"年龄：{features['age']}岁")
    elif features.get("age_group"):
        parts.append(f"年龄段：{features['age_group']}")
    
    if features.get("gender"):
        parts.append(f"性别：{features['gender']}")
    
    if features.get("health_concerns"):
        parts.append(f"关注问题：{', '.join(features['health_concerns'])}")
    
    if features.get("query_type"):
        parts.append(f"咨询类型：{features['query_type']}")
    
    return "; ".join(parts) if parts else "未提供具体信息"


def public_recommend(
    user_question: str,
    retrieved_recommendations: List[Dict],
    user_info: Optional[str] = None,
    model_name: str = DEFAULT_MODEL_NAME,
    max_retries: int = 3
) -> Dict[str, Any]:
    """
    大众版健康建议生成
    
    Args:
        user_question: 用户问题
        retrieved_recommendations: 检索到的Recommendation列表
        user_info: 用户特征信息
        model_name: 模型名称
        max_retries: 最大重试次数
    
    Returns:
        {
            "success": bool,
            "brief_answer": str,    # 简明回答
            "health_tips": str,     # 健康建议
            "reminder": str,        # 特别提醒
            "error_message": str    # 错误信息（如有）
        }
    """
    try:
        client = _create_llm_client(model_name)
    except Exception as e:
        logger.error(f"创建LLM客户端失败: {e}")
        return {"success": False, "error_message": f"无法创建LLM客户端: {e}"}
    
    # 加载提示词
    prompt_template = _load_prompt(PROMPT_PUBLIC_RECOMMEND_FILE_PATH)
    if not prompt_template:
        return {"success": False, "error_message": f"提示词文件加载失败: {PROMPT_PUBLIC_RECOMMEND_FILE_PATH}"}
    
    # 格式化Recommendation列表（简化版）
    rec_text = _format_recommendations_for_public(retrieved_recommendations)
    
    # 构建用户信息部分
    user_info_section = user_info if user_info else "未提供具体信息"
    
    # 构建完整提示词
    prompt = prompt_template.format(
        user_question=user_question,
        user_info=user_info_section,
        recommendations=rec_text,
        recommendation_count=len(retrieved_recommendations)
    )
    
    # 调用LLM
    for attempt in range(max_retries):
        try:
            logger.info(f"开始生成大众版健康建议，第 {attempt + 1} 次尝试...")
            response_text = client.simple_chat(
                message=prompt,
                temperature=0.4,  # 稍高一点的温度，让回答更自然
                max_tokens=2048   # 大众版回答不需要太长
            )
            
            if not response_text:
                logger.warning(f"LLM返回为空，第 {attempt + 1} 次尝试")
                continue
            
            # 提取全部标签
            public_result = _extract_public_response(response_text)
            rt = (public_result.get('response_type') or '').strip().lower()

            def has_content() -> bool:
                if rt == 'standard_advice':
                    return bool(public_result.get('brief_answer') or public_result.get('detailed_guidance') or public_result.get('health_tips') or public_result.get('reminder'))
                if rt == 'emergency_alert':
                    return bool(public_result.get('alert_header') or public_result.get('action_directive') or public_result.get('reasoning'))
                if rt == 'emotional_support':
                    return bool(public_result.get('empathy_statement') or public_result.get('comforting_perspective') or public_result.get('soft_suggestion'))
                if rt == 'boundary_handling':
                    return bool(public_result.get('direct_response') or public_result.get('pivot_topic'))
                # 未识别类型时，按 standard_advice 字段判断
                return bool(public_result.get('brief_answer') or public_result.get('detailed_guidance') or public_result.get('health_tips'))

            if has_content():
                return {
                    "success": True,
                    "response_type": rt or "standard_advice",
                    "brief_answer": public_result.get('brief_answer') or '',
                    "health_tips": public_result.get('health_tips') or public_result.get('detailed_guidance') or '',
                    "reminder": public_result.get('reminder') or '',
                    "alert_header": public_result.get('alert_header') or '',
                    "action_directive": public_result.get('action_directive') or '',
                    "reasoning": public_result.get('reasoning') or '',
                    "empathy_statement": public_result.get('empathy_statement') or '',
                    "comforting_perspective": public_result.get('comforting_perspective') or '',
                    "soft_suggestion": public_result.get('soft_suggestion') or '',
                    "direct_response": public_result.get('direct_response') or '',
                    "pivot_topic": public_result.get('pivot_topic') or '',
                    "raw_response": response_text,
                }
            # XML 提取失败时回退为整段原文
            logger.warning("未能提取结构化回答，使用原始响应")
            return {
                "success": True,
                "response_type": "standard_advice",
                "brief_answer": response_text[:200] if len(response_text) > 200 else response_text,
                "health_tips": response_text if len(response_text) <= 500 else "",
                "reminder": "以上建议仅供参考，具体情况请咨询医生。",
                "alert_header": "", "action_directive": "", "reasoning": "",
                "empathy_statement": "", "comforting_perspective": "", "soft_suggestion": "",
                "direct_response": "", "pivot_topic": "",
                "raw_response": response_text,
            }
                
        except Exception as e:
            logger.error(f"生成大众版建议第 {attempt + 1} 次尝试失败: {e}")
            if attempt < max_retries - 1:
                logger.info(f"准备进行第 {attempt + 2} 次重试...")
    
    return {
        "success": False,
        "error_message": f"生成健康建议经过 {max_retries} 次重试后仍失败"
    }


