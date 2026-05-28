"""
证据检索器服务
使用依赖注入和单例模式管理EvidenceRetriever实例
"""
import os
import logging
from typing import Optional
from contextlib import asynccontextmanager

from app.services.RAG_services.RAG_Model.evidence_retriever import EvidenceRetriever
from app.core.config import settings
from app.utils.llm_config import get_default_llm_model_name, get_llm_model_config_path

logger = logging.getLogger(__name__)

# 全局检索器实例
_evidence_retriever: Optional[EvidenceRetriever] = None


def init_evidence_retriever() -> EvidenceRetriever:
    """
    初始化证据检索器实例
    
    在应用启动时调用，确保只初始化一次
    """
    global _evidence_retriever
    
    if _evidence_retriever is not None:
        return _evidence_retriever
    
    logger.info("正在初始化证据检索器...")
    
    # 从配置中获取参数
    chroma_db_path = settings.CHROMA_DB_PATH
    chroma_host = settings.CHROMA_HOST
    chroma_port = settings.CHROMA_PORT
    embedding_model_name = settings.EMBEDDING_MODEL_NAME
    splade_model_path = settings.SPLADE_MODEL_PATH
    use_device = settings.USE_DEVICE
    score_threshold = settings.SCORE_THRESHOLD
    
    # 调试日志：输出 ChromaDB 配置信息
    logger.info(f"ChromaDB 配置 - HOST: {chroma_host}, PORT: {chroma_port}, TYPE: {type(chroma_port)}")
    if chroma_host and chroma_port:
        logger.info(f"将使用远程 ChromaDB: {chroma_host}:{chroma_port}")
    else:
        logger.info(f"将使用本地 ChromaDB: {chroma_db_path} (HOST={chroma_host}, PORT={chroma_port})")
    
    # LLM配置路径
    llm_model_config_path = str(get_llm_model_config_path())
    if os.path.exists(llm_model_config_path):
        logger.info(f"使用统一LLM配置文件路径: {llm_model_config_path}")
    else:
        logger.warning(f"统一LLM配置文件不存在: {llm_model_config_path}")
        llm_model_config_path = None

    llm_model_name = get_default_llm_model_name()
    
    # 提示词路径
    prompts_json_path = settings.PROMPTS_JSON_PATH
    if not prompts_json_path:
        # 默认路径：app/utils/prompts/paradigm_prompts.json
        import app
        app_dir = os.path.dirname(app.__file__)
        default_path = os.path.join(
            app_dir, 'utils', 'prompts', 'paradigm_prompts.json'
        )
        prompts_json_path = default_path if os.path.exists(default_path) else None
        if prompts_json_path:
            logger.info(f"使用默认提示词文件路径: {prompts_json_path}")
        else:
            logger.warning(f"默认提示词文件不存在: {default_path}")
    
    # 记录配置信息
    logger.info(f"LLM配置 - 配置文件路径: {llm_model_config_path}, 文件存在: {llm_model_config_path and os.path.exists(llm_model_config_path) if llm_model_config_path else False}")
    logger.info(f"LLM配置 - 模型名称: {llm_model_name}")
    logger.info(f"提示词配置 - 文件路径: {prompts_json_path}, 文件存在: {prompts_json_path and os.path.exists(prompts_json_path) if prompts_json_path else False}")
    logger.info(f"Rerank配置 - RERANKER_TYPE: {settings.RERANKER_TYPE}, RERANK_MODE: {settings.RERANK_MODE}, RERANKER_MODE: {settings.RERANKER_MODE}")
    
    # 模式切换：.env 中 RERANKER_MODE=api 使用 API 路由，否则本地模型
    rerank_backend_mode = str(settings.RERANKER_MODE or "local").lower()
    rerank_api_config_path = getattr(settings, "RERANKER_API_CONFIG_PATH", None)

    _evidence_retriever = EvidenceRetriever(
        chroma_db_path=chroma_db_path,
        embedding_model_name=embedding_model_name,
        use_device=use_device,
        score_threshold=score_threshold,
        llm_model_config_path=llm_model_config_path if llm_model_config_path and os.path.exists(llm_model_config_path) else None,
        llm_model_name=llm_model_name,
        enable_query_expansion=True,
        enable_document_extraction=True,
        prompts_json_path=prompts_json_path if prompts_json_path and os.path.exists(prompts_json_path) else None,
        chroma_host=chroma_host,
        chroma_port=chroma_port,
        splade_model_path=splade_model_path,
        reranker_type=settings.RERANKER_TYPE,
        rerank_mode=settings.RERANK_MODE,
        reranker_model_name_or_path=settings.RERANKER_MODEL_NAME_OR_PATH,
        rerank_backend_mode=rerank_backend_mode,
        rerank_api_config_path=rerank_api_config_path,
    )
    
    logger.info("证据检索器初始化完成")
    return _evidence_retriever


def get_evidence_retriever() -> EvidenceRetriever:
    """
    获取证据检索器实例（依赖注入）
    
    使用方式：在路由函数中添加 retriever: EvidenceRetriever = Depends(get_evidence_retriever)
    
    注意：必须在应用启动时调用 init_evidence_retriever() 进行初始化
    """
    if _evidence_retriever is None:
        raise RuntimeError(
            "证据检索器未初始化。请在应用启动时调用 init_evidence_retriever()"
        )
    return _evidence_retriever


@asynccontextmanager
async def lifespan(app):
    """
    FastAPI应用生命周期管理
    
    在应用启动时初始化证据检索器，在应用关闭时清理资源
    """
    # 启动时初始化
    logger.info("应用启动：初始化证据检索器...")
    init_evidence_retriever()
    
    # 初始化任务管理器
    from app.services.task_manager import get_task_manager
    task_manager = get_task_manager(max_workers=2)  # 默认2个线程，避免资源竞争
    logger.info("任务管理器已初始化")
    
    yield
    
    # 关闭时清理
    logger.info("应用关闭：清理资源...")
    # 关闭任务管理器
    task_manager.shutdown(wait=True)
    logger.info("任务管理器已关闭")

