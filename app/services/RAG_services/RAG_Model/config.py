#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RAG 系统配置文件
"""

from dataclasses import dataclass
from typing import Optional, List
import os


@dataclass
class RAGConfig:
    """RAG 系统配置类"""
    
    # ChromaDB 配置
    chroma_db_path: str = "./chroma_db"  # ChromaDB 存储路径
    
    # 嵌入模型配置
    embedding_model_name: str = "BAAI/bge-m3"  # BGE-M3 嵌入模型
    embedding_api_key: Optional[str] = None  # API Key（可选，用于其他模型）
    embedding_base_url: Optional[str] = None  # API Base URL（可选，用于兼容其他服务）
    use_device: str = "cpu"  # 设备类型：cpu 或 cuda
    
    # 句子切分配置，一般严格按照分块不进行切分，除非超过max_token_length
    sentence_split_chunk_size: int = 512  # 句子块大小（用于 sentence_split 方法）
    sentence_split_overlap: int = 50  # 句子块重叠大小（用于 sentence_split 方法）
    min_sentence_length: int = 10  # 最小句子长度
    max_token_length: int = 8192  # 最大 token 长度（BGE-M3 支持 8192）
    
    # 检索配置
    top_k_sentences: int = 500  # 检索的句子数量(实际召回区块数量，优化：从200增加到500以提高召回率)
    score_threshold: float = 0.6  # 相关性分数阈值（低于此值过滤）
    dense_search_weight: float = 0.7  # 稠密检索权重（向量检索），稀疏检索权重自动为 1 - dense_search_weight
    result_cache_size: int = 100  # 结果缓存大小（LRU缓存，缓存常见查询结果）
    
    # 混合检索配置
    use_hybrid_search: bool = True  # 是否使用混合检索
    sparse_retrieval_method: str = "bm25"  # 稀疏检索方法："bm25" 或 "splade"
    splade_model_path: Optional[str] = None  # SPLADE模型路径（从app/core/config.py读取，如果为None则使用默认路径）
    enable_sparse_encoding: bool = True  # 是否启用SPLADE稀疏编码（索引阶段生成并存储SPLADE向量，默认True）
    # rerank 只对“候选中的前 N 个”进行（按初检分数截断），避免一次性对 150+ 候选在 CPU 上 rerank 造成耗时/内存问题
    # 说明：N 越大 rerank 越充分但越慢；N 越小越快但可能影响排序质量。
    rerank_top_k: int = 160
    # GPU rerank 批大小（显存充足时可调大以提高吞吐）
    rerank_gpu_batch_size: int = 256
    
    # Reranking 配置（可选）
    # - none: 关闭 rerank
    # - bge_m3: BAAI/bge-reranker-v2-m3
    # - bge_layerwise: BAAI/bge-reranker-v2-minicpm-layerwise
    reranker_type: str = "none"
    rerank_mode: str = "base"  # "base" or "directness"（仅 bge_layerwise）
    # reranker 模型路径（可选）：支持 HF RepoID 或本地真实路径（例如 modelscope/huggingface cache）
    # 说明：你传什么就加载什么；由 reranker_type 决定用哪种 reranker 类来加载它。
    reranker_model_name_or_path: Optional[str] = None
    rerank_use_fp16: bool = True
    rerank_use_bf16: bool = False
    rerank_http_base_url: Optional[str] = None
    rerank_http_timeout_s: float = 30.0
    rerank_http_max_retries: int = 2
    rerank_http_backoff_s: float = 0.5
    rerank_api_config_path: Optional[str] = None
    # reranker 后端模式：local / http / api
    rerank_backend_mode: str = "local"
    directness_alpha: float = 0.4
    directness_tau: float = 0.0
    directness_layers: Optional[List[int]] = None
    
    # 证据区块配置
    evidence_chunk_nums: int = 12  # 每个文档最终返回的证据区块数量上限（默认12）
    
    # 并行检索配置
    enable_parallel_retrieval: bool = True  # 是否启用并行检索（默认True）
    max_retrieval_workers: int = 36  # 最大并发检索工作线程数（默认10）
    # rerank_parallel=True 时使用的 reranker 池大小（每路一个实例，墙钟并行）
    rerank_parallel_pool_size: int = 3

    # SPLADE 并发控制（避免并发时解析/编码阶段互相竞争锁/GIL导致耗时被拉长）
    # 说明：该限制仅影响 method="splade" 的稀疏检索阶段；BM25 不受影响。
    max_splade_workers: int = 1  # 建议 1-2，根据机器与模型线程安全情况调整
    
    def __post_init__(self):
        """初始化后处理：如果splade_model_path为None，设置默认路径"""
        import app
        app_dir = os.path.dirname(app.__file__)
        if self.splade_model_path is None:
            # 默认使用相对路径（相对于项目根目录）
            default_path = os.path.join(
                app_dir, 'services', 'RAG_services', 'models', 'splade-v3'
            )
            # 如果默认路径不存在，使用 HuggingFace 模型名称（会自动下载）
            if not os.path.exists(default_path):
                self.splade_model_path = "naver/splade-v3"
            else:
                self.splade_model_path = default_path
        if self.rerank_api_config_path is None:
            # 默认使用 reranking 目录下的 providers 配置
            self.rerank_api_config_path = os.path.join(
                app_dir,
                "services",
                "RAG_services",
                "RAG_Model",
                "reranking",
                "rerank_api_providers.json",
            )
        
        if self.directness_layers is None:
            self.directness_layers = [20, 28, 40]
    
    @classmethod
    def from_env(cls) -> 'RAGConfig':
        """从环境变量创建配置"""
        return cls(
            embedding_api_key=os.getenv("OPENAI_API_KEY"),
            embedding_base_url=os.getenv("OPENAI_BASE_URL"),
            chroma_db_path=os.getenv("CHROMA_DB_PATH", "./chroma_db")
        )
    
    @property
    def vector_search_weight(self) -> float:
        """向量检索权重（向后兼容属性）"""
        return self.dense_search_weight
    
    @property
    def sparse_search_weight(self) -> float:
        """稀疏检索权重（自动计算：1 - dense_search_weight）"""
        return 1.0 - self.dense_search_weight
    
    def validate(self):
        """验证配置"""
        if self.score_threshold < 0 or self.score_threshold > 1:
            raise ValueError("score_threshold 必须在 0-1 之间")
        
        if self.dense_search_weight < 0 or self.dense_search_weight > 1:
            raise ValueError("dense_search_weight 必须在 0-1 之间")
        
        if self.sparse_retrieval_method not in ["bm25", "splade"]:
            raise ValueError("sparse_retrieval_method 必须是 'bm25' 或 'splade'")
        
        if self.use_device not in ["cpu", "cuda"]:
            raise ValueError("use_device 必须是 'cpu' 或 'cuda'")

