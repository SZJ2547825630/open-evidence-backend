"""
证据推荐相关的 Pydantic Schemas
"""
from pydantic import BaseModel, Field

from app.utils.llm_config import get_default_llm_model_name


class RecommendRequest(BaseModel):
    """证据推荐请求 Schema"""
    query: str = Field(..., description="查询问题")
    model_name: str = Field(default_factory=get_default_llm_model_name, description="模型名称")

