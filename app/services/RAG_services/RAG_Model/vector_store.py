#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
向量库管理
使用 ChromaDB 按 doc_type 分类存储向量
"""

import os
import time
from typing import List, Dict, Optional, Any
from chromadb import PersistentClient, HttpClient
from chromadb.config import Settings

import logging

# 导入 tqdm 用于进度显示
from tqdm import tqdm
# 导入稀疏编码器
try:
    from .encoders import SparseEncoder
    from .config import RAGConfig
except ImportError:
    SparseEncoder = None
    RAGConfig = None

# LangChain imports with fallback
# LangChain 1.x 中，vectorstores 和 embeddings 位于 langchain_community 和 langchain_openai
try:
    from langchain_community.vectorstores import Chroma
    from langchain_openai import OpenAIEmbeddings
    # 优先使用 langchain_community 中的 HuggingFaceEmbeddings（langchain-huggingface 与 LangChain 1.x 不兼容）
    try:
        from langchain_community.embeddings import HuggingFaceEmbeddings
    except ImportError:
        # 兼容旧版本
        try:
            from langchain_huggingface import HuggingFaceEmbeddings
        except ImportError:
            # 最后的降级方案（LangChain 0.1.x）
            from langchain.embeddings import HuggingFaceEmbeddings
except ImportError:
    # Fallback for older versions (LangChain 0.1.x)
    try:
        from langchain.vectorstores import Chroma
        from langchain.embeddings import OpenAIEmbeddings, HuggingFaceEmbeddings
    except ImportError:
        raise ImportError(
            "请安装 langchain: poetry add langchain langchain-openai langchain-community"
            "\n注意：LangChain 1.x 中，langchain-huggingface 暂时不兼容，请使用 langchain_community.embeddings.HuggingFaceEmbeddings"
        )

logger = logging.getLogger(__name__)


def retry_chromadb_operation(max_retries=3, base_delay=1.0, max_delay=10.0):
    """
    ChromaDB操作重试装饰器
    
    Args:
        max_retries: 最大重试次数
        base_delay: 基础延迟（秒），使用指数退避
        max_delay: 最大延迟（秒）
    """
    def decorator(func):
        def wrapper(*args, **kwargs):
            last_exception = None
            for attempt in range(max_retries):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    last_exception = e
                    error_str = str(e).lower()
                    # 检查是否是502错误或连接错误
                    is_retryable = (
                        "502" in error_str or
                        "bad gateway" in error_str or
                        "connection" in error_str or
                        "timeout" in error_str or
                        "unavailable" in error_str
                    )
                    
                    if not is_retryable or attempt == max_retries - 1:
                        # 如果不是可重试的错误，或者是最后一次尝试，直接抛出
                        raise
                    
                    # 计算延迟时间（指数退避）
                    delay = min(base_delay * (2 ** attempt), max_delay)
                    logger.warning(
                        f"ChromaDB操作失败（尝试 {attempt+1}/{max_retries}）: {e}，"
                        f"{delay:.1f}秒后重试..."
                    )
                    time.sleep(delay)
            
            # 如果所有重试都失败，抛出最后一个异常
            raise last_exception
        return wrapper
    return decorator


class VectorStore:
    """向量库管理器，按 doc_type 分类管理多个向量库"""

    @retry_chromadb_operation(max_retries=3, base_delay=1.0, max_delay=10.0)
    def _get_collection_for_inspect(self, name: str):
        """
        获取 collection（用于启动时打印索引配置/元数据）。
        注意：不同 chromadb 版本的返回对象差异较大，这里仅做“尽力而为”的兼容读取。
        """
        return self.client.get_collection(name=name)

    def _inspect_collection_details(self, name: str) -> Dict[str, Any]:
        """
        提取集合的可观测信息：metadata、configuration_json/hnsw 配置等。
        由于 ChromaDB Python client 版本差异，字段可能不存在；此函数保证不抛异常。
        """
        details: Dict[str, Any] = {"name": name}
        try:
            col = self._get_collection_for_inspect(name)
        except Exception as e:
            details["error"] = str(e)
            return details

        # 兼容读取：Collection 对象 / model
        model = None
        try:
            if hasattr(col, "get_model"):
                model = col.get_model()
            elif hasattr(col, "_model"):
                model = getattr(col, "_model")
        except Exception:
            model = None

        # 基本字段
        for attr in ("id", "name"):
            try:
                v = getattr(col, attr, None)
                if v:
                    details[attr] = v
            except Exception:
                pass

        # metadata
        meta = None
        try:
            if model is not None and hasattr(model, "metadata"):
                meta = getattr(model, "metadata", None)
            if meta is None and hasattr(col, "metadata"):
                meta = getattr(col, "metadata", None)
        except Exception:
            meta = None
        if meta is not None:
            details["metadata"] = meta

        # configuration_json（包含 hnsw 配置等）
        conf = None
        try:
            if model is not None and hasattr(model, "configuration_json"):
                conf = getattr(model, "configuration_json", None)
            if conf is None and hasattr(col, "configuration_json"):
                conf = getattr(col, "configuration_json", None)
        except Exception:
            conf = None

        # configuration_json 可能是 str / dict
        if isinstance(conf, str):
            try:
                import json as _json
                conf = _json.loads(conf)
            except Exception:
                pass
        if isinstance(conf, dict):
            details["configuration_json"] = conf
            # 常见：hnsw_configuration
            hnsw = conf.get("hnsw_configuration") or conf.get("hnsw") or conf.get("hnsw_config")
            if isinstance(hnsw, dict):
                details["hnsw_configuration"] = hnsw
        return details

    def _log_collections_index_details_on_startup(self, collection_names: List[str]) -> None:
        """
        服务启动时打印集合索引配置/元数据。
        说明：ChromaDB 的“索引运行设备(CPU/GPU)”通常是服务端内部实现细节，HTTP API / python client
        一般不会暴露；这里主要打印“索引类型/参数（HNSW 配置）”。
        """
        if not collection_names:
            return
        try:
            t0 = time.perf_counter()
            logger.info(f"启动检查：开始读取 {len(collection_names)} 个集合的索引配置/元数据（get_collection）")
            for name in collection_names:
                d = self._inspect_collection_details(name)
                if d.get("error"):
                    logger.warning(f"集合详情读取失败: name={name}, error={d['error']}")
                    continue
                hnsw = d.get("hnsw_configuration")
                meta = d.get("metadata")
                # 重点输出 HNSW 配置（索引类型/空间）与 metadata（如果有）
                if isinstance(hnsw, dict) and hnsw:
                    logger.info(f"集合索引配置: name={name}, hnsw={hnsw}, metadata={meta}")
                else:
                    # 没有暴露配置时也打印 metadata，至少确认集合可读
                    logger.info(f"集合信息: name={name}, metadata={meta}")
            total = time.perf_counter() - t0
            logger.info(f"启动检查：集合索引配置/元数据读取完成，耗时 {total:.3f}s")
        except Exception as e:
            logger.warning(f"启动检查：读取集合索引配置/元数据失败（忽略，不影响服务启动）: {e}")

    def __init__(
        self,
        db_path: str = "./chroma_db",
        embedding_model_name: str = "BAAI/bge-m3",
        embedding_api_key: Optional[str] = None,
        embedding_base_url: Optional[str] = None,
        use_device: str = "cpu",
        local_model_path: Optional[str] = None,
        chroma_host: Optional[str] = None,
        chroma_port: Optional[int] = None,
        config: Optional['RAGConfig'] = None
    ):
        """
        初始化向量库管理器

        Args:
            db_path: ChromaDB 存储路径
            embedding_model_name: 嵌入模型名称（默认：BAAI/bge-m3）
            embedding_api_key: API Key（可选，用于其他模型）
            embedding_base_url: API Base URL（可选）
            use_device: 设备类型（cpu 或 cuda）
            local_model_path: 本地模型路径（可选，用于离线模式）
        """
        self.db_path = db_path
        self.embedding_model_name = embedding_model_name
        self.embedding_api_key = embedding_api_key
        self.embedding_base_url = embedding_base_url
        self.use_device = use_device
        self.local_model_path = local_model_path
        self.config = config
        self.embeddings = None
        self.sparse_encoder = None

        # 创建存储目录
        os.makedirs(db_path, exist_ok=True)

        # 初始化嵌入模型
        self._init_embedding_model()

        # 初始化稀疏编码器（SPLADE）
        self._init_sparse_encoder()

        # 存储不同 doc_type 的向量库
        self.vector_stores: Dict[str, Chroma] = {}

        # 集合列表缓存，避免频繁 list_collections
        self._collections_cache: Optional[List[str]] = None
        self._collections_cache_time: float = 0.0
        self._collections_cache_ttl: float = 30.0  # 秒，按需调整

        # 调试日志
        logger.debug(f"ChromaDB 初始化参数: host={chroma_host}, port={chroma_port}, type(port)={type(chroma_port)}")

        if chroma_host and chroma_port:
            # 确保 port 是整数类型
            try:
                port = int(chroma_port) if isinstance(chroma_port, str) else chroma_port
            except (ValueError, TypeError):
                logger.error(f"无效的 ChromaDB 端口配置: {chroma_port}，将使用本地存储")
                port = None

            if port:
                logger.info(f"正在连接 ChromaDB HTTP 服务: {chroma_host}:{port}")
                try:
                    self.client = HttpClient(
                        host=chroma_host,
                        port=port,
                        settings=Settings(anonymized_telemetry=False)
                    )
                    # HttpClient 初始化时会尝试连接，如果失败会抛出异常
                    # 尝试一个简单的操作来验证连接
                    try:
                        # 尝试列出集合来验证连接（这是一个轻量级操作）
                        _ = list(self.client.list_collections())
                        logger.info(f"成功连接到远程 ChromaDB: {chroma_host}:{port} with {_}")
                        # 启动时顺便读取集合索引配置/元数据（尽力而为；不阻塞启动失败）
                        self._log_collections_index_details_on_startup(_)
                    except Exception as e:
                        logger.warning(f"ChromaDB 连接验证失败: {e}，将回退到本地存储")
                        raise
                except (ConnectionError, OSError, ValueError, Exception) as e:
                    error_msg = str(e)
                    logger.error(f"无法连接到远程 ChromaDB {chroma_host}:{port}")
                    logger.error(f"错误详情: {error_msg}")
                    logger.warning(f"将自动回退到本地 ChromaDB 存储: {db_path}")
                    logger.info("提示：如果远程 ChromaDB 服务可用，请检查：")
                    logger.info("  1. 服务器是否正在运行")
                    logger.info("  2. 网络连接是否正常（防火墙、VPN等）")
                    logger.info("  3. IP 地址和端口是否正确")
                    self.client = PersistentClient(
                        path=db_path,
                        settings=Settings(anonymized_telemetry=False)
                    )
            else:
                logger.warning(f"ChromaDB 端口配置无效，将使用本地存储")
                self.client = PersistentClient(
                    path=db_path,
                    settings=Settings(anonymized_telemetry=False)
                )
        else:
            logger.info(f"正在使用本地 ChromaDB 存储: {db_path}")
            if not chroma_host:
                logger.debug("未配置 CHROMA_HOST，使用本地存储")
            if not chroma_port:
                logger.debug("未配置 CHROMA_PORT，使用本地存储")
            self.client = PersistentClient(
                path=db_path,
                settings=Settings(anonymized_telemetry=False)
            )
        logger.info(f"向量库管理器初始化完成")

    def _init_embedding_model(self):
        """初始化嵌入模型"""
        if not self.embedding_model_name:
            logger.info("未指定 embedding_model_name，跳过模型初始化（仅支持纯检索操作）")
            self.embeddings = None
            return
        try:
            # 检查是否是 OpenAI 模型
            if self.embedding_model_name.startswith("text-embedding") and self.embedding_api_key:
                # 使用 OpenAI 嵌入模型
                self.embeddings = OpenAIEmbeddings(
                    model=self.embedding_model_name,
                    openai_api_key=self.embedding_api_key,
                    openai_api_base=self.embedding_base_url
                )
                logger.info(f"使用 OpenAI 嵌入模型: {self.embedding_model_name}")
            else:
                # 使用 HuggingFace 模型（包括 bge-m3）
                # 确定模型路径：优先使用本地路径，否则尝试从缓存查找
                model_path = self.embedding_model_name
                use_local_files = False

                # 检查本地路径是否存在
                if self.local_model_path and os.path.exists(self.local_model_path):
                    logger.info(f"使用指定的本地模型路径: {self.local_model_path}")
                    model_path = self.local_model_path
                    use_local_files = True
                else:
                    # 尝试从 modelscope 缓存路径查找
                    modelscope_cache = os.path.expanduser("~/.cache/modelscope/hub")
                    # 尝试直接使用模型名称（带斜杠）
                    potential_path = os.path.join(modelscope_cache, self.embedding_model_name)
                    if os.path.exists(potential_path):
                        logger.info(f"从 modelscope 缓存找到模型: {potential_path}")
                        model_path = potential_path
                        use_local_files = True
                    else:
                        # 尝试使用下划线替换斜杠
                        potential_path2 = os.path.join(modelscope_cache, self.embedding_model_name.replace("/", "_"))
                        if os.path.exists(potential_path2):
                            logger.info(f"从 modelscope 缓存找到模型: {potential_path2}")
                            model_path = potential_path2
                            use_local_files = True
                        else:
                            logger.warning(f"未找到本地模型，将尝试从 HuggingFace 下载: {self.embedding_model_name}")
                            logger.warning("如果网络不可用，请手动指定 local_model_path 参数")

                model_kwargs = {
                    "device": self.use_device,
                    "trust_remote_code": True
                }

                # 如果是本地路径，添加离线模式参数
                if use_local_files:
                    model_kwargs["local_files_only"] = True
                    logger.info(f"使用离线模式加载模型: {model_path}")

                encode_kwargs = {
                    "normalize_embeddings": True,#建议使用归一化
                    "batch_size": 32
                }
                self.embeddings = HuggingFaceEmbeddings(
                    model_name=model_path,
                    model_kwargs=model_kwargs,
                    encode_kwargs=encode_kwargs
                )
                logger.info(f"使用 HuggingFace 嵌入模型: {model_path}")
        except Exception as e:
            logger.error(f"初始化嵌入模型失败: {e}")
            logger.error("请确保已安装 transformers 和 torch: pip install transformers torch")
            logger.error("如果使用本地模型，请确保模型路径正确")
            import traceback
            logger.debug(traceback.format_exc())
            raise

    def _init_sparse_encoder(self):
        """初始化稀疏编码器（BM25 或 SPLADE）
        
        优化：在系统启动时一次性加载所有需要的模型
        
        注意：
        - 如果 enable_sparse_encoding = True，需要同时初始化 SPLADE 编码器（用于索引阶段生成向量）
        - sparse_retrieval_method 只用于检索时选择使用哪种稀疏检索方法
        - 如果 sparse_retrieval_method = "splade"，初始化 SPLADE 编码器（用于检索）
        - 如果 sparse_retrieval_method = "bm25"，初始化 BM25 编码器（用于检索）
        - 如果 enable_sparse_encoding = True，无论 sparse_retrieval_method 是什么，都需要初始化 SPLADE 编码器（用于索引）
        """
        if not self.config or not SparseEncoder:
            return

        try:
            # 根据 sparse_retrieval_method 初始化对应的编码器（用于检索）
            self.sparse_encoder = SparseEncoder(
                method=self.config.sparse_retrieval_method,  # "bm25" 或 "splade"
                splade_model_path=self.config.splade_model_path,
                device=self.config.use_device
            )
            logger.info(f"稀疏编码器初始化成功（VectorStore），方法: {self.config.sparse_retrieval_method}")
            
            # 如果 enable_sparse_encoding = True 且 sparse_retrieval_method != "splade"，
            # 需要额外初始化 SPLADE 编码器（用于索引阶段生成向量）
            if self.config.enable_sparse_encoding and self.config.sparse_retrieval_method != "splade":
                try:
                    from .encoders.sparse_encoder import SPLADEEncoder
                    # 检查当前编码器是否已经是 SPLADE
                    if not isinstance(self.sparse_encoder.encoder, SPLADEEncoder):
                        # 初始化 SPLADE 编码器（用于索引）
                        splade_encoder = SparseEncoder(
                            method="splade",
                            splade_model_path=self.config.splade_model_path,
                            device=self.config.use_device
                        )
                        # 将 SPLADE 编码器保存为单独的属性，供索引时使用
                        self.splade_encoder_for_indexing = splade_encoder
                        logger.info("SPLADE 编码器初始化成功（用于索引阶段生成向量）")
                    else:
                        # 如果已经是 SPLADE，直接使用
                        self.splade_encoder_for_indexing = self.sparse_encoder
                        logger.info("使用已有的 SPLADE 编码器（同时用于检索和索引）")
                except Exception as e:
                    logger.warning(f"初始化 SPLADE 编码器（用于索引）失败: {e}，索引时将跳过 SPLADE 向量生成")
                    self.splade_encoder_for_indexing = None
            elif self.config.enable_sparse_encoding and self.config.sparse_retrieval_method == "splade":
                # 如果 sparse_retrieval_method = "splade"，sparse_encoder 已经是 SPLADE，直接使用
                self.splade_encoder_for_indexing = self.sparse_encoder
                logger.info("SPLADE 编码器已初始化（同时用于检索和索引）")
            else:
                # enable_sparse_encoding = False，不需要 SPLADE 编码器
                self.splade_encoder_for_indexing = None
        except Exception as e:
            logger.warning(f"稀疏编码器初始化失败: {e}，将跳过稀疏编码")
            self.sparse_encoder = None
            self.splade_encoder_for_indexing = None

    @retry_chromadb_operation(max_retries=3, base_delay=1.0, max_delay=10.0)
    def _create_chroma_collection(self, collection_name: str) -> Chroma:
        """
        创建Chroma向量库集合（带重试机制）
        
        Args:
            collection_name: 集合名称
            
        Returns:
            Chroma 向量库对象
        """
        # 创建或获取 Chroma 向量库
        vector_store = Chroma(
            client=self.client,
            collection_name=collection_name,
            embedding_function=self.embeddings,
            persist_directory=os.path.join(self.db_path, collection_name)
        )
        return vector_store

    def get_or_create_collection(self, doc_type: str) -> Chroma:
        """
        获取或创建指定 doc_type 的向量库集合

        Args:
            doc_type: 文档类型（如 "doc_PICO", "evidence_PICO"）

        Returns:
            Chroma 向量库对象
        """
        if doc_type not in self.vector_stores:
            # 直接使用 doc_type 作为集合名称（不再添加 doc_type_ 前缀）
            collection_name = doc_type

            try:
                # 使用重试机制创建集合
                vector_store = self._create_chroma_collection(collection_name)
                self.vector_stores[doc_type] = vector_store
                logger.info(f"创建向量库集合: {collection_name}")
                # 创建后失效集合缓存
                self._collections_cache = None
            except Exception as e:
                logger.error(f"创建向量库集合失败（已重试）: {collection_name}, 错误: {e}")
                raise

        return self.vector_stores[doc_type]

    def add_texts(
        self,
        doc_type: str,
        texts: List[str],
        metadatas: List[Dict[str, Any]],
        ids: Optional[List[str]] = None,
        db: Optional[Any] = None,
        collection_type: Optional[str] = None
    ):
        """
        向指定类型的向量库添加文本

        Args:
            doc_type: 文档类型（向量库集合名称，如 "doc_PICO"）
            texts: 文本列表（句子列表）
            metadatas: 元数据列表，每个包含 DOI、doc_name、doc_title、chunk_index 等
            ids: 文档 ID 列表（可选）
            db: 数据库会话（可选，用于同步vector_collections和vector_collection_chunks）
            collection_type: 集合类型（"证据级索引" 或 "文档级索引"），用于数据库记录
        """
        vector_store = self.get_or_create_collection(doc_type)
        # 直接使用 doc_type 作为集合名称（不再添加 doc_type_ 前缀）
        collection_name = doc_type

        # 生成 IDs
        if ids is None:
            ids = [f"{doc_type}_{i}" for i in range(len(texts))]

        # 检查ID是否已存在
        try:
            # 尝试获取集合（如果不存在会抛出异常）
            try:
                chroma_collection = self.client.get_collection(name=collection_name)
            except Exception:
                # 集合不存在，所有ID都是新的
                logger.debug(f"集合 {collection_name} 不存在，所有ID都是新的")
                chroma_collection = None

            existing_ids = set()
            existing_metadatas = {}  # {id: metadata} 用于比较差异
            
            if chroma_collection is not None:
                # 批量检查哪些ID已存在
                # 注意：ChromaDB 的 get 方法要求 ids 列表中的 ID 必须唯一
                # 如果 ids 中有重复，需要先去重
                unique_ids = list(dict.fromkeys(ids))  # 保持顺序的去重
                if len(unique_ids) != len(ids):
                    duplicate_count = len(ids) - len(unique_ids)
                    logger.warning(f"检测到 {duplicate_count} 个重复的ID，将去重后查询")
                
                try:
                    existing_ids_result = chroma_collection.get(ids=unique_ids, include=['metadatas'])
                    existing_ids = set(existing_ids_result.get('ids', []))
                except Exception as get_e:
                    # 如果 get 失败（例如某些ID不存在），记录警告并继续
                    logger.warning(f"查询已存在ID时出错: {get_e}，将跳过重复检查")
                    existing_ids = set()
                
                # 构建现有metadata字典
                if existing_ids and 'metadatas' in existing_ids_result:
                    for idx, existing_id in enumerate(existing_ids_result.get('ids', [])):
                        if idx < len(existing_ids_result.get('metadatas', [])):
                            existing_metadatas[existing_id] = existing_ids_result['metadatas'][idx]
            else:
                existing_ids = set()

            # 分离新ID和已存在的ID
            # 同时处理输入列表中的重复ID（只保留第一个）
            seen_input_ids = {}  # {id: first_index} 记录每个ID第一次出现的位置
            duplicate_input_ids = set()  # 记录重复的ID
            
            new_texts = []
            new_metadatas = []
            new_ids = []
            update_ids = []
            update_texts = []
            update_metadatas = []

            # 使用 tqdm 显示处理进度
            for i, doc_id in enumerate(tqdm(ids, desc=f"处理 {doc_type} 向量", unit="条", leave=False)):
                # 检查输入列表中是否有重复的ID
                if doc_id in seen_input_ids:
                    # 这是重复的ID，记录并跳过
                    duplicate_input_ids.add(doc_id)
                    logger.debug(f"输入列表中检测到重复ID: {doc_id[:80]}... (位置 {seen_input_ids[doc_id]} 和 {i})，跳过位置 {i}")
                    continue
                else:
                    seen_input_ids[doc_id] = i
                
                if doc_id in existing_ids:
                    # ID已存在，需要检查metadata是否有差异
                    existing_meta = existing_metadatas.get(doc_id, {})
                    new_meta = metadatas[i]
                    
                    # 比较metadata差异
                    if self._metadata_has_changes(existing_meta, new_meta):
                        # 有差异，需要更新
                        update_ids.append(doc_id)
                        update_texts.append(texts[i])
                        update_metadatas.append(new_meta)
                        logger.info(f"ID已存在但metadata有变化，将更新: {doc_id[:80]}...")
                    else:
                        # 没有差异，但仍需要同步到数据库（确保数据库记录存在）
                        # 将ID和metadata添加到同步列表（但不更新ChromaDB）
                        logger.debug(f"ID已存在且metadata无变化，跳过ChromaDB更新: {doc_id[:80]}...")
                else:
                    # 新ID
                    new_texts.append(texts[i])
                    new_metadatas.append(metadatas[i])
                    new_ids.append(doc_id)

            # 添加新ID
            if new_ids:
                vector_store.add_texts(
                    texts=new_texts,
                    metadatas=new_metadatas,
                    ids=new_ids
                )
                logger.info(f"向 {doc_type} 向量库添加了 {len(new_ids)} 个新文本")

            # 更新已存在但metadata有变化的ID
            if update_ids:
                # ChromaDB的update方法需要embedding function，直接使用原生API可能失败
                # 因此直接使用删除后重新添加的方式（更可靠）
                try:
                    # 先删除旧记录
                    chroma_collection.delete(ids=update_ids)
                    # 然后使用 vector_store.add_texts 重新添加（会自动生成embedding）
                    vector_store.add_texts(
                        texts=update_texts,
                        metadatas=update_metadatas,
                        ids=update_ids
                    )
                    logger.info(f"通过删除后重新添加更新了 {len(update_ids)} 个文本")
                except Exception as update_e:
                    logger.error(f"更新文本失败: {update_e}")
                    import traceback
                    logger.debug(traceback.format_exc())

            # 同步到数据库（vector_collections 和 vector_collection_chunks）
            # 包括新添加的、更新的、以及已存在但无变化的ID（确保数据库记录存在）
            if db and collection_type:
                # 收集所有需要同步到数据库的ID和metadata
                # 包括：新ID、更新ID、已存在但无变化的ID
                all_sync_ids = new_ids + update_ids
                all_sync_metadatas = new_metadatas + update_metadatas
                
                # 添加已存在但无变化的ID（确保数据库记录存在）
                for i, doc_id in enumerate(ids):
                    if doc_id in existing_ids and doc_id not in update_ids:
                        all_sync_ids.append(doc_id)
                        all_sync_metadatas.append(metadatas[i])
                
                self._sync_to_database(
                    db=db,
                    collection_name=collection_name,
                    collection_type=collection_type,
                    ids=all_sync_ids,
                    metadatas=all_sync_metadatas
                )

        except Exception as e:
            # 如果检查失败（例如集合不存在），直接添加所有文本
            logger.warning(f"检查ID重复时出错: {e}，将直接添加所有文本")
            vector_store.add_texts(
                texts=texts,
                metadatas=metadatas,
                ids=ids
            )
            logger.info(f"向 {doc_type} 向量库添加了 {len(texts)} 个文本")
            
            # 即使出错也尝试同步到数据库
            if db and collection_type:
                try:
                    self._sync_to_database(
                        db=db,
                        collection_name=collection_name,
                        collection_type=collection_type,
                        ids=ids,
                        metadatas=metadatas
                    )
                except Exception as db_e:
                    logger.error(f"同步到数据库失败: {db_e}")

    def _metadata_has_changes(self, existing_meta: Dict[str, Any], new_meta: Dict[str, Any]) -> bool:
        """
        比较两个metadata字典是否有差异
        
        Args:
            existing_meta: 现有的metadata
            new_meta: 新的metadata
            
        Returns:
            True表示有差异，需要更新
        """
        # 检查字段差异
        all_keys = set(existing_meta.keys()) | set(new_meta.keys())
        
        changes = []
        for key in all_keys:
            # 忽略 splade_vectors 字段的比较
            # 因为 msgpack 压缩结果可能不同，但内容相同
            # 如果旧值已存在 splade_vectors，则认为不需要更新
            if key == 'splade_vectors':
                # 如果旧值已有 splade_vectors，则忽略新值的差异
                if key in existing_meta and existing_meta[key]:
                    continue  # 已有 splade_vectors，忽略差异
                # 如果旧值没有但新值有，这是新增字段，需要更新
                if key not in existing_meta and key in new_meta:
                    changes.append(f"新增字段: {key}=[已编码]")
                continue
            
            old_value = existing_meta.get(key)
            new_value = new_meta.get(key)
            
            # 如果字段不存在或值不同，则有差异
            if key not in existing_meta:
                # 限制新增字段值的输出长度为20个字符
                new_value_str = str(new_value)
                if len(new_value_str) > 20:
                    new_value_str = new_value_str[:20] + "..."
                changes.append(f"新增字段: {key}={new_value_str}")
                continue
            if key not in new_meta:
                # 新metadata中缺少字段，通常不需要更新（保留旧值）
                continue
            
            # 比较值（处理JSON字符串的情况）
            if old_value != new_value:
                # 对于复杂类型，尝试JSON解析后比较
                try:
                    import json
                    # 如果都是字符串且看起来像JSON，尝试解析后比较
                    if isinstance(old_value, str) and isinstance(new_value, str):
                        if (old_value.strip().startswith(('{', '[')) and 
                            new_value.strip().startswith(('{', '['))):
                            old_parsed = json.loads(old_value)
                            new_parsed = json.loads(new_value)
                            if old_parsed == new_parsed:
                                continue  # JSON解析后相同，不算差异
                except (json.JSONDecodeError, ValueError):
                    pass  # 不是JSON，继续原始比较
                
                # 限制字段值的输出长度
                old_value_str = str(old_value)
                new_value_str = str(new_value)
                if len(old_value_str) > 50:
                    old_value_str = old_value_str[:50] + "..."
                if len(new_value_str) > 50:
                    new_value_str = new_value_str[:50] + "..."
                changes.append(f"字段 {key} 值不同: 旧值={old_value_str}, 新值={new_value_str}")
        
        if changes:
            logger.info(f"检测到metadata差异，需要更新: {', '.join(changes)}")
            return True
        
        return False

    def _sync_to_database(
        self,
        db: Any,
        collection_name: str,
        collection_type: str,
        ids: List[str],
        metadatas: List[Dict[str, Any]]
    ):
        """
        同步向量库数据到数据库
        
        Args:
            db: 数据库会话
            collection_name: 集合名称（如 "doc_PICO"）
            collection_type: 集合类型（"证据级索引" 或 "文档级索引"）
            ids: 向量库ID列表
            metadatas: 元数据列表
        """
        try:
            from app.models.rag_data import VectorCollection, VectorCollectionChunk
            from sqlalchemy import func
            
            # 1. 确保 vector_collections 表中存在记录
            collection_obj = db.query(VectorCollection).filter_by(collection_name=collection_name).first()
            if not collection_obj:
                # 创建新记录
                collection_obj = VectorCollection(
                    collection_name=collection_name,
                    collection_type=collection_type
                )
                db.add(collection_obj)
                db.flush()  # 获取collection_id
                logger.info(f"创建vector_collections记录: {collection_name}, 类型: {collection_type}")
            else:
                # 更新updated_at（通过touch方式）
                collection_obj.updated_at = func.now()
                logger.debug(f"更新vector_collections的updated_at: {collection_name}")
            
            # 2. 同步 vector_collection_chunks
            collection_id = collection_obj.collection_id
            
            for idx, (vector_chunk_id, metadata) in enumerate(zip(ids, metadatas)):
                try:
                    # 确定chunk_category（根据索引类型）
                    # index_literature → chunk_category = "abstract"
                    # index_evidence_chunks → chunk_category = chunk_granularity
                    if collection_type == "文档级索引":
                        # index_literature：固定为 "abstract"
                        chunk_category = "abstract"
                    elif collection_type == "证据级索引":
                        # index_evidence_chunks：使用 chunk_granularity
                        chunk_granularity = metadata.get('chunk_granularity', 'paragraph')
                        chunk_category = chunk_granularity  # "paragraph" 或 "sentence"
                    else:
                        # 降级：根据evidence_type判断
                        evidence_type = metadata.get('evidence_type', 'doc')
                        chunk_granularity = metadata.get('chunk_granularity', 'paragraph')
                        if evidence_type == "doc":
                            chunk_category = "abstract"
                        else:
                            chunk_category = chunk_granularity
                    
                    doi = metadata.get('doi', '')
                    
                    # 检查是否已存在
                    chunk_obj = db.query(VectorCollectionChunk).filter_by(
                        vector_chunk_id=vector_chunk_id
                    ).first()
                    
                    if not chunk_obj:
                        # 创建新记录
                        chunk_obj = VectorCollectionChunk(
                            collection_id=collection_id,
                            vector_chunk_id=vector_chunk_id,
                            doi=doi,
                            chunk_category=chunk_category
                        )
                        db.add(chunk_obj)
                        logger.debug(f"创建chunk记录: {vector_chunk_id[:50]}..., category: {chunk_category}")
                    else:
                        # 更新现有记录（更新doi和chunk_category，如果变化）
                        updated_fields = []
                        if chunk_obj.doi != doi:
                            logger.info(f"更新chunk的DOI: {vector_chunk_id[:50]}..., 旧DOI: {chunk_obj.doi}, 新DOI: {doi}")
                            chunk_obj.doi = doi
                            updated_fields.append("doi")
                        if chunk_obj.chunk_category != chunk_category:
                            logger.info(f"更新chunk的category: {vector_chunk_id[:50]}..., 旧category: {chunk_obj.chunk_category}, 新category: {chunk_category}")
                            chunk_obj.chunk_category = chunk_category
                            updated_fields.append("chunk_category")
                        
                        if updated_fields:
                            chunk_obj.updated_at = func.now()
                            logger.debug(f"更新chunk字段: {', '.join(updated_fields)}")
                    
                    # 批量提交
                    if (idx + 1) % 100 == 0:
                        db.commit()
                        logger.debug(f"已同步 {idx + 1} 个chunk到数据库...")
                        
                except Exception as e:
                    logger.error(f"同步chunk到数据库失败 (ID: {vector_chunk_id[:50]}...): {e}")
                    import traceback
                    logger.debug(traceback.format_exc())
                    continue
            
            # 最终提交
            db.commit()
            logger.info(f"成功同步 {len(ids)} 个chunk到数据库")
            
        except Exception as e:
            logger.error(f"同步到数据库失败: {e}")
            db.rollback()
            import traceback
            logger.debug(traceback.format_exc())

    def similarity_search_with_score(
        self,
        doc_type: str,
        query: str,
        k: int = 10,
        score_threshold: float = 0.0,
        where: Optional[Dict[str, Any]] = None
    ) -> List[tuple]:
        """
        在指定类型的向量库中进行相似度搜索

        Args:
            doc_type: 文档类型
            query: 查询文本
            k: 返回结果数量
            score_threshold: 分数阈值
            where: 元数据过滤条件（可选），例如 {"doi": "10.1001/jama.2010.884"}
                   支持 ChromaDB 的 where 查询语法

        Returns:
            [(文档, 分数), ...]
        """
        # 如果内存中没有，尝试从 ChromaDB 客户端直接获取集合
        if doc_type not in self.vector_stores:
            # 直接使用 doc_type 作为集合名称
            collection_name = doc_type
            try:
                # 使用重试机制创建集合
                vector_store = self._create_chroma_collection(collection_name)
                self.vector_stores[doc_type] = vector_store
                logger.debug(f"从 ChromaDB 加载集合: {collection_name}")
            except Exception as e:
                logger.warning(f"向量库 {doc_type} 不存在（已重试）: {e}")
                return []

        vector_store = self.vector_stores[doc_type]

        # 执行相似度搜索（支持 where 过滤，带重试机制）
        # 注意：LangChain Chroma 使用 filter 参数而不是 where
        @retry_chromadb_operation(max_retries=3, base_delay=1.0, max_delay=10.0)
        def _search_with_retry():
            if where:
                # 使用 filter 参数进行过滤（LangChain Chroma 使用 filter 而不是 where）
                return vector_store.similarity_search_with_score(
                    query=query,
                    k=k,
                    filter=where  # LangChain Chroma 使用 filter 参数
                )
            else:
                return vector_store.similarity_search_with_score(
                    query=query,
                    k=k
                )
        
        t0 = time.perf_counter()
        try:
            results = _search_with_retry()
            if where:
                logger.debug(f"使用 filter 过滤条件: {where}")
        except Exception as e:
            logger.error(f"相似度搜索失败（已重试）: {e}")
            raise
        t1 = time.perf_counter()

        # 过滤低分结果（ChromaDB 使用距离，距离越小越好，所以需要转换）
        filtered_results = []
        for doc, distance in results:
            # 将距离转换为相似度分数（0-1之间）
            # 使用 1 / (1 + distance) 作为相似度分数
            similarity_score = 1 / (1 + distance)

            if similarity_score >= score_threshold:
                filtered_results.append((doc, similarity_score))

        total = time.perf_counter() - t0
        # 仅在明显慢时记录，便于定位“请求被接受但服务端排队/或本地处理慢”
        if total >= 1.0:
            logger.info(
                f"Chroma相似度搜索耗时: doc_type={doc_type}, k={k}, where={'Y' if where else 'N'}, "
                f"raw={len(results)}, kept={len(filtered_results)}, total={total:.3f}s"
            )

        return filtered_results

    @retry_chromadb_operation(max_retries=3, base_delay=1.0, max_delay=10.0)
    def _get_all_collections_from_chromadb(self) -> List[str]:
        """
        从ChromaDB获取所有集合名称（带重试机制）
        
        Returns:
            集合名称列表
        """
        # 从 ChromaDB 客户端获取所有集合名称
        # ChromaDB v0.6.0+ 中，list_collections() 可能返回集合对象或字符串列表
        all_collection_names = self.client.list_collections()

        # 处理不同的返回格式
        collection_names = []
        if all_collection_names:
            if isinstance(all_collection_names[0], str):
                # 字符串列表
                collection_names = all_collection_names
            else:
                # 集合对象列表，提取真实名称
                collection_names = []
                for col in all_collection_names:
                    if hasattr(col, 'name'):
                        # 集合对象有 name 属性
                        collection_names.append(col.name)
                    elif hasattr(col, 'id'):
                        # 某些版本可能使用 id
                        collection_names.append(col.id)
                    else:
                        # 其他情况，转换为字符串
                        collection_names.append(str(col))

        # 直接返回真实的集合名称（不进行任何转换）
        # 这些名称可以直接用于 ChromaDB 的 get_collection() 等操作
        logger.debug(f"从 ChromaDB 获取到 {len(collection_names)} 个集合（真实名称）: {collection_names}")
        return collection_names

    def get_all_collections(self) -> List[str]:
        """
        获取所有已创建的集合名称

        从 ChromaDB 客户端直接获取所有集合，而不仅仅是从内存中的 vector_stores
        返回真实的集合名称（用于 ChromaDB 操作）
        带重试机制，如果重试失败则降级使用内存中的集合
        """
        # 优先使用缓存，降低 list_collections 频率，减少锁/网络开销
        now_ts = time.time()
        if (
            self._collections_cache is not None
            and (now_ts - self._collections_cache_time) < self._collections_cache_ttl
        ):
            return self._collections_cache

        try:
            collections = self._get_all_collections_from_chromadb()
            # 更新缓存
            self._collections_cache = collections
            self._collections_cache_time = now_ts
            return collections
        except Exception as e:
            logger.warning(f"从 ChromaDB 获取集合列表失败（已重试）: {e}，尝试使用内存中的集合")
            import traceback
            logger.debug(traceback.format_exc())
            # 降级：返回内存中的集合
            cached = list(self.vector_stores.keys())
            # 更新缓存为降级数据，防止后续重复触发远端请求
            self._collections_cache = cached
            self._collections_cache_time = now_ts
            return cached

    def delete_collection(self, doc_type: str):
        """删除指定类型的向量库"""
        if doc_type in self.vector_stores:
            # 直接使用 doc_type 作为集合名称
            collection_name = doc_type
            try:
                self.client.delete_collection(name=collection_name)
                del self.vector_stores[doc_type]
                logger.info(f"删除向量库集合: {collection_name}")
                # 失效缓存
                self._collections_cache = None
            except Exception as e:
                logger.error(f"删除向量库集合失败: {e}")

    def rename_collection(self, old_name: str, new_name: str):
        """
        重命名集合
        
        Args:
            old_name: 旧的集合名称
            new_name: 新的集合名称
            
        Raises:
            ValueError: 如果旧集合不存在或新名称已存在
        """
        # 检查旧集合是否存在
        try:
            collection = self.client.get_collection(name=old_name)
        except Exception as e:
            raise ValueError(f"集合 {old_name} 不存在: {e}")
        
        # 检查新名称是否已存在
        try:
            existing_collection = self.client.get_collection(name=new_name)
            raise ValueError(f"集合 {new_name} 已存在，无法重命名")
        except Exception:
            # 新名称不存在，可以继续
            pass
        
        # 重命名集合
        try:
            collection.modify(name=new_name)
            logger.info(f"成功将集合 {old_name} 重命名为 {new_name}")
            
            # 更新内存中的映射（如果存在）
            if old_name in self.vector_stores:
                # 需要重新创建 LangChain Chroma 对象，因为集合名称已改变
                vector_store = Chroma(
                    client=self.client,
                    collection_name=new_name,
                    embedding_function=self.embeddings,
                    persist_directory=os.path.join(self.db_path, new_name)
                )
                self.vector_stores[new_name] = vector_store
                del self.vector_stores[old_name]
                logger.debug(f"更新内存中的集合映射: {old_name} -> {new_name}")
        except Exception as e:
            logger.error(f"重命名集合失败: {e}")
            raise ValueError(f"重命名集合失败: {e}")

    def clear_all(self):
        """清空所有向量库"""
        for doc_type in list(self.vector_stores.keys()):
            self.delete_collection(doc_type)
        logger.info("已清空所有向量库")

    def get_collection_stats(self, doc_type: str) -> Dict[str, Any]:
        """
        获取集合的统计信息和示例元数据
        
        Args:
            doc_type: 文档类型（用于确定集合名称）
            
        Returns:
            包含以下字段的字典：
            - chunk_count: 区块总数
            - sample_chunk: 示例区块的元数据（如果存在）
            - sample_chunk_id: 示例区块的ID（如果存在）
        """
        collection_name = doc_type
        
        try:
            # 获取集合对象
            collection = self.client.get_collection(name=collection_name)
            
            # 获取所有ID（不包含数据，只获取ID列表）
            all_data = collection.get(include=[])  # 只获取ID，不获取其他数据
            chunk_count = len(all_data.get("ids", []))
            
            # 获取一个示例区块的元数据
            sample_chunk = None
            sample_chunk_id = None
            if chunk_count > 0:
                # 获取第一个区块的完整信息（包括元数据）
                first_id = all_data["ids"][0]
                sample_data = collection.get(
                    ids=[first_id],
                    include=["documents", "metadatas"]
                )
                
                if sample_data.get("ids") and len(sample_data["ids"]) > 0:
                    sample_chunk_id = sample_data["ids"][0]
                    sample_chunk = {
                        "id": sample_chunk_id,
                        "document": sample_data.get("documents", [None])[0] if sample_data.get("documents") else None,
                        "metadata": sample_data.get("metadatas", [None])[0] if sample_data.get("metadatas") else None
                    }
            
            return {
                "chunk_count": chunk_count,
                "sample_chunk": sample_chunk,
                "sample_chunk_id": sample_chunk_id
            }
        except Exception as e:
            logger.error(f"获取集合 {collection_name} 统计信息失败: {e}")
            raise ValueError(f"获取集合统计信息失败: {str(e)}")

    def get_by_where(
        self,
        doc_type: str,
        where: Dict[str, Any],
        include_embeddings: bool = False,
        include_metadatas: bool = True,
        include_documents: bool = True
    ) -> List[Dict[str, Any]]:
        """
        根据 where 条件直接查询数据（不需要 query 向量）
        
        适用于已知 DOI 列表，直接根据 metadata 过滤查询的场景
        
        Args:
            doc_type: 文档类型（用于确定集合名称）
            where: where 过滤条件，例如 {"doi": {"$in": ["doi1", "doi2"]}}
            include_embeddings: 返回结果是否包含向量张量信息
            include_metadatas: 返回结果是否包含元数据
            include_documents: 返回结果是否包含文档文本内容
            
        Returns:
            查询结果列表，每个元素包含 document、metadata 等信息
        """
        collection_name = doc_type
        
        # 构造 ChromaDB 原生查询的 include 参数
        includes = []
        if include_documents:
            includes.append("documents")
        if include_metadatas:
            includes.append("metadatas")
        if include_embeddings:
            includes.append("embeddings")
        
        try:
            # 获取原生集合对象
            collection = self.client.get_collection(name=collection_name)
            
            # 使用 get 方法，传入 where 条件
            results = collection.get(
                where=where,
                include=includes
            )
            
            # 转换为统一的格式
            found_data = []
            ids_list = results.get("ids", [])
            documents_list = results.get("documents", [])
            metadatas_list = results.get("metadatas", [])
            embeddings_list = results.get("embeddings", [])
            
            for i, doc_id in enumerate(ids_list):
                item = {
                    "id": doc_id
                }
                
                if include_documents and i < len(documents_list):
                    item["document"] = documents_list[i]
                
                if include_metadatas and i < len(metadatas_list):
                    item["metadata"] = metadatas_list[i]
                
                if include_embeddings and i < len(embeddings_list):
                    item["embedding"] = embeddings_list[i]
                
                found_data.append(item)
            
            logger.debug(f"根据 where 条件查询集合 {collection_name}，找到 {len(found_data)} 条记录")
            return found_data
            
        except ValueError:
            logger.warning(f"集合 {collection_name} 不存在")
            return []
        except Exception as e:
            logger.error(f"根据 where 条件查询失败: {e}")
            import traceback
            logger.debug(traceback.format_exc())
            return []

    def query_by_ids(
        self,
        doc_type: str,
        ids: List[str],
        include_embeddings: bool = False,
        include_metadatas: bool = True
    ) -> tuple[List[str], Dict[str, Any]]:
        """
        根据 ID 列表查询数据

        Args:
            doc_type: 文档类型（用于确定集合名称）
            ids: 要查询的 vector_chunk_id 列表
            include_embeddings: 返回结果是否包含向量张量信息
            include_metadatas: 返回结果是否包含元数据

        Returns:
            tuple: (missing_ids, found_data)
                - missing_ids: 未查询到的 ID 列表
                - found_data: 查询到的 ID 对应的信息字典，格式为 {id: {data}}
        """
        # 直接使用 doc_type 作为集合名称
        collection_name = doc_type

        try:
            collection = self.client.get_collection(name=collection_name)

            # 第一步：优先查询 documents + metadatas，稳定拿到存在性信息
            # 注意：部分 Chroma HTTP 版本在 include=["embeddings", ...] 组合下可能报错
            base_includes = ["documents"]
            if include_metadatas:
                base_includes.append("metadatas")
            results = collection.get(ids=ids, include=base_includes)

            found_ids_list = results.get("ids", [])
            found_ids_set = set(found_ids_list)
            missing_ids = [doc_id for doc_id in ids if doc_id not in found_ids_set]

            found_data: Dict[str, Dict[str, Any]] = {}
            for i, doc_id in enumerate(found_ids_list):
                item_info = {
                    "document": results["documents"][i] if results.get("documents") else None
                }
                if include_metadatas and results.get("metadatas"):
                    item_info["metadata"] = results["metadatas"][i]
                found_data[doc_id] = item_info

            # 第二步：按需单独查询 embeddings，并与上一步结果合并
            def _to_serializable_embedding(value: Any) -> Any:
                """将 embedding 转为可 JSON 序列化的基础类型。"""
                if value is None:
                    return None
                # numpy.ndarray / torch.Tensor 通常都有 tolist()
                if hasattr(value, "tolist"):
                    try:
                        return value.tolist()
                    except Exception:
                        pass
                # 兜底：保持原值（如原本就是 list）
                return value

            if include_embeddings and found_ids_list:
                embedding_error = None

                # 尝试1：仅请求 embeddings（兼容性更好）
                try:
                    embedding_results = collection.get(ids=found_ids_list, include=["embeddings"])
                    embedding_ids = embedding_results.get("ids", [])
                    embedding_values = embedding_results.get("embeddings", [])
                    for i, emb_id in enumerate(embedding_ids):
                        if emb_id in found_data and i < len(embedding_values):
                            found_data[emb_id]["embedding"] = _to_serializable_embedding(
                                embedding_values[i]
                            )
                except Exception as e:
                    embedding_error = e

                # 尝试2：部分版本需要带 documents 一起取 embeddings
                if embedding_error is not None:
                    try:
                        embedding_results = collection.get(ids=found_ids_list, include=["documents", "embeddings"])
                        embedding_ids = embedding_results.get("ids", [])
                        embedding_values = embedding_results.get("embeddings", [])
                        for i, emb_id in enumerate(embedding_ids):
                            if emb_id in found_data and i < len(embedding_values):
                                found_data[emb_id]["embedding"] = _to_serializable_embedding(
                                    embedding_values[i]
                                )
                    except Exception as e2:
                        logger.error(
                            f"查询向量嵌入失败（collection={collection_name}）: "
                            f"first_error={embedding_error}; second_error={e2}"
                        )
                        # 不再把 embedding 查询失败伪装成 missing_ids
                        raise RuntimeError(
                            f"集合 {collection_name} 当前无法返回 embeddings，请检查 Chroma 版本兼容性或服务端配置"
                        ) from e2

            return missing_ids, found_data

        except ValueError:
            # get_collection 如果找不到集合会抛出 ValueError
            logger.warning(f"集合 {collection_name} 不存在")
            return ids, {}
        except Exception as e:
            logger.error(f"查询 ID 列表失败: {e}")
            import traceback
            logger.debug(traceback.format_exc())
            raise

    def delete_by_ids(
        self,
        doc_type: str,
        ids: List[str]
    ) -> tuple[List[str], List[str]]:
        """
        根据 ID 列表删除文档

        Args:
            doc_type: 文档类型（用于确定集合名称）
            ids: 要删除的 vector_chunk_id 列表

        Returns:
            tuple: (deleted_ids, missing_ids)
                - deleted_ids: 成功删除的 ID 列表
                - missing_ids: 未找到的 ID 列表
        """
        # 直接使用 doc_type 作为集合名称
        collection_name = doc_type

        try:
            # 获取原生集合对象
            collection = self.client.get_collection(name=collection_name)

            # 先查询这些ID是否存在
            existing_results = collection.get(ids=ids)
            existing_ids_set = set(existing_results.get("ids", []))

            # 分离存在的ID和缺失的ID
            ids_to_delete = [doc_id for doc_id in ids if doc_id in existing_ids_set]
            missing_ids = [doc_id for doc_id in ids if doc_id not in existing_ids_set]

            # 删除存在的ID
            if ids_to_delete:
                collection.delete(ids=ids_to_delete)
                logger.info(f"从集合 {collection_name} 删除 {len(ids_to_delete)} 个文档")

            return ids_to_delete, missing_ids

        except ValueError:
            # get_collection 如果找不到集合会抛出 ValueError
            logger.warning(f"集合 {collection_name} 不存在")
            return [], ids
        except Exception as e:
            logger.error(f"删除 ID 列表失败: {e}")
            import traceback
            logger.debug(traceback.format_exc())
            return [], ids

