import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Optional

from app.core.config import settings
from app.utils.utils.openai_llm import OpenAICompatibleClient, create_client

DEFAULT_LLM_MODEL_NAME = "qwen3-max"
DEFAULT_LLM_MODEL_CONFIG_PATH = Path(__file__).resolve().parent.parent / "services" / "model_config.json"


def get_llm_model_config_path() -> Path:
    configured_path = (settings.LLM_MODEL_CONFIG_PATH or "").strip()
    if configured_path:
        return Path(configured_path).expanduser()
    return DEFAULT_LLM_MODEL_CONFIG_PATH


@lru_cache(maxsize=1)
def load_llm_model_config() -> Dict[str, Any]:
    config_path = get_llm_model_config_path()
    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_default_llm_model_name() -> str:
    model_name = (settings.LLM_MODEL_NAME or "").strip()
    return model_name or DEFAULT_LLM_MODEL_NAME


def resolve_llm_model_name(model_name: Optional[str] = None) -> str:
    if model_name and model_name.strip():
        return model_name.strip()
    return get_default_llm_model_name()


def get_llm_model_entry(model_name: Optional[str] = None) -> Dict[str, Any]:
    use_model = resolve_llm_model_name(model_name)
    models = load_llm_model_config().get("models", {})
    if use_model not in models:
        config_path = get_llm_model_config_path()
        raise ValueError(f"未在模型配置文件 {config_path} 中找到模型配置: {use_model}")
    return models[use_model]


def create_llm_client_from_settings(
    model_name: Optional[str] = None,
    **kwargs: Any,
) -> OpenAICompatibleClient:
    config = get_llm_model_entry(model_name)
    return create_client(
        api_key=config["api_key"],
        base_url=config["base_url"],
        model=config["model"],
        **kwargs,
    )
