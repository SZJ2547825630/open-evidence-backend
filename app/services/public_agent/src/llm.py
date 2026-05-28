"""
LLM 工具函数：复用项目的 model_config.json 配置

- get_llm(): 返回 LangChain ChatOpenAI 实例（用于 rewriter / judge 等节点）
- invoke_with_thinking(): DeepSeek 思考模式调用（用于 llm_main / llm_f 节点）
  通过 requests 直接调用 DashScope API，支持 enable_thinking 参数，
  避免直接依赖 openai 库。
"""
import re
import logging
from typing import Optional, Tuple

import requests

logger = logging.getLogger(__name__)


def _parse_think_content(raw_content: str) -> Tuple[str, Optional[str]]:
    """从 content 中解析 <think>...</think> 标签，返回 (answer, think_content)。"""
    if not raw_content or "</think>" not in raw_content:
        return raw_content, None
    m = re.search(r"(?s)<think>(.*?)</think>\s*(.*)", raw_content)
    if m:
        return (m.group(2) or "").strip(), (m.group(1) or "").strip() or None
    return raw_content, None


def get_llm(
    config=None,
    model: str = "deepseek-v3",
    temperature: float = 0,
    max_tokens: int = 2048,
):
    """
    创建 LangChain ChatOpenAI 实例，配置从项目 model_config.json 加载。

    Args:
        config: 兼容旧调用签名，已弃用（忽略）
        model: model_config.json 中的模型 key，如 "deepseek-v3"、"deepseek-r1"
        temperature: 温度
        max_tokens: 最大 token 数
    """
    from langchain_openai import ChatOpenAI
    from app.utils.llm_config import get_llm_model_entry

    entry = get_llm_model_entry(model)
    return ChatOpenAI(
        model=entry["model"],
        temperature=temperature,
        max_tokens=max_tokens,
        api_key=entry["api_key"],
        base_url=entry["base_url"],
    )


def invoke_with_thinking(
    system: str,
    user: str,
    model: str = "deepseek-r1",
    max_tokens: int = 4096,
) -> Tuple[str, Optional[str]]:
    """
    使用 DeepSeek 思考模式调用，返回 (content, reasoning_content)。

    通过 requests 直接请求 DashScope OpenAI 兼容接口，
    利用 enable_thinking 参数激活推理链，避免依赖 openai 库。
    """
    from app.utils.llm_config import get_llm_model_entry

    entry = get_llm_model_entry(model)
    base_url = entry["base_url"].rstrip("/")
    url = f"{base_url}/chat/completions"
    headers = {
        "Authorization": f"Bearer {entry['api_key']}",
        "Content-Type": "application/json",
    }
    body = {
        "model": entry["model"],
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "max_tokens": max_tokens,
    }

    is_dashscope = "dashscope" in base_url.lower()
    if is_dashscope:
        body["enable_thinking"] = True

    try:
        resp = requests.post(url, headers=headers, json=body, timeout=180)
        resp.raise_for_status()
        data = resp.json()
        msg = data["choices"][0]["message"]
        content = (msg.get("content") or "").strip()
        reasoning = msg.get("reasoning_content")
        if reasoning and isinstance(reasoning, str):
            reasoning = reasoning.strip() or None
        else:
            content, reasoning = _parse_think_content(content)
        return content, reasoning
    except Exception as first_err:
        logger.warning("thinking 模式调用失败 (%s)，回退为普通模式", first_err)
        body.pop("enable_thinking", None)
        try:
            resp = requests.post(url, headers=headers, json=body, timeout=180)
            resp.raise_for_status()
            data = resp.json()
            msg = data["choices"][0]["message"]
            raw = (msg.get("content") or "").strip()
            content, reasoning = _parse_think_content(raw)
            return content, reasoning
        except Exception as e:
            logger.error("invoke_with_thinking 调用失败: %s", e)
            return "", None
