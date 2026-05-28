"""
应用配置模块
从环境变量读取配置，使用pydantic进行验证
"""
import json
import os
from typing import List, Optional, Any
from pydantic import field_validator, model_validator, ConfigDict
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """应用配置类"""

    # 项目基本信息
    PROJECT_NAME: str = "OpenEvidence Backend"
    VERSION: str = "1.0.0"
    DESCRIPTION: str = "FastAPI 后端服务"
    API_V1_STR: str = "/api/v1"

    # 服务器配置
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    DEBUG: bool = False

    # CORS配置（支持JSON格式或逗号分隔的字符串）
    # 注意：在.env文件中应使用JSON格式，例如：["http://localhost:3000","http://localhost:8080"]
    # 或者使用逗号分隔格式（需要引号）："http://localhost:3000,http://localhost:8080"
    BACKEND_CORS_ORIGINS: List[str] = ["http://localhost:3000", "http://localhost:8080"]

    @model_validator(mode="before")
    @classmethod
    def parse_cors_origins(cls, data: Any) -> Any:
        """在模型验证前处理CORS origins，支持逗号分隔格式"""
        if isinstance(data, dict):
            cors_value = data.get("BACKEND_CORS_ORIGINS")
            # 如果是从环境变量读取的字符串（不是JSON格式）
            if isinstance(cors_value, str) and not cors_value.strip().startswith("["):
                # 逗号分隔格式，转换为JSON数组字符串
                origins = [origin.strip() for origin in cors_value.split(",") if origin.strip()]
                data["BACKEND_CORS_ORIGINS"] = json.dumps(origins)
        return data

    # 数据库配置
    DATABASE_URL: Optional[str] = "mysql+pymysql://root:open_evidence_1234@120.46.150.36:23306/open_evidence"

    # Redis配置（可选）
    REDIS_URL: Optional[str] = None

    # JWT配置
    SECRET_KEY: str = "your-secret-key-change-this-in-production"
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 30

    # 日志配置
    LOG_LEVEL: str = "INFO"

    # RAG配置
    CHROMA_DB_PATH: str = "./chroma_db"
    CHROMA_HOST: Optional[str] = None  # ChromaDB HTTP服务地址（如果使用远程ChromaDB）
    CHROMA_PORT: Optional[int] = None  # ChromaDB HTTP服务端口（如果使用远程ChromaDB）
    EMBEDDING_MODEL_NAME: str = "BAAI/bge-m3"
    SPLADE_MODEL_PATH: Optional[str] = "/Users/pppsy/code/python/open-evidence-backend/app/services/RAG_services/models/splade-v3"  # SPLADE模型路径（可选，默认使用相对路径）
    USE_DEVICE: str = "cpu"
    SCORE_THRESHOLD: float = 0.3
    LLM_MODEL_CONFIG_PATH: Optional[str] = None
    LLM_MODEL_NAME: str = "qwen3-max"
    PROMPTS_JSON_PATH: Optional[str] = None
    RAG_DEBUG: bool = False  # RAG调试模式，启用时会将检索结果保存到debug.json
    EVIDENCE_GRADING_DOCUMENTS_TRUNCATE_NUM: Optional[int] = 35  # /api/v1/evidence/retrieve/grading 截断 documents_data 的数量；None 表示不截断
    GUIDELINE_QUERY_MATCH_THRESHOLD: float = 0.98  # guideline_querys 向量匹配阈值
    GUIDELINE_QUERY_MATCH_TOP_K: int = 5  # guideline_querys 向量匹配召回数

    # Reranking 配置（可选）
    # - "none": 关闭 rerank
    # - "bge_m3": BAAI/bge-reranker-v2-m3
    # - "bge_layerwise": BAAI/bge-reranker-v2-minicpm-layerwise
    RERANKER_TYPE: str = "none"
    # 仅对 bge_layerwise 生效（不再提供更细粒度的 rerank 超参 env 配置；统一使用代码默认值即可）
    RERANK_MODE: str = "base"  # "base" or "directness"
    # 可选：为 reranker 指定模型真实路径（或 RepoID）。
    # 说明：你传什么就加载什么（本地路径 / HuggingFace RepoID / ModelScope cache 路径均可）。
    # 示例：
    # - RERANKER_MODEL_NAME_OR_PATH=/home/medicine/.cache/modelscope/hub/models/BAAI/bge-reranker-v2-m3
    # - RERANKER_MODEL_NAME_OR_PATH=/home/medicine/.cache/modelscope/hub/models/BAAI/bge-reranker-v2-minicpm-layerwise
    RERANKER_MODEL_NAME_OR_PATH: Optional[str] = None
    # reranker 后端模式：local / http / api（推荐只使用该项切换）
    RERANKER_MODE: str = "local"
    # API 模式下的供应商配置 JSON 路径（可选，默认使用 reranking/rerank_api_providers.json）
    RERANKER_API_CONFIG_PATH: Optional[str] = None

    model_config = ConfigDict(
        env_file=".env",
        case_sensitive=True,
        # 允许从环境变量读取，即使没有在类中定义
        extra="ignore"
    )


settings = Settings()

# 调试：输出 ChromaDB 配置（仅在开发环境）
import os
if os.getenv("DEBUG", "False").lower() == "true" or settings.DEBUG:
    print(f"[DEBUG] ChromaDB 配置:")
    print(f"  CHROMA_HOST: {settings.CHROMA_HOST} (type: {type(settings.CHROMA_HOST)})")
    print(f"  CHROMA_PORT: {settings.CHROMA_PORT} (type: {type(settings.CHROMA_PORT)})")
    print(f"  CHROMA_DB_PATH: {settings.CHROMA_DB_PATH}")

