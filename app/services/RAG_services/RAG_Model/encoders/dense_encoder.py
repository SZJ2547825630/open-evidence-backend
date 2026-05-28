"""
稠密编码器

管理稠密编码（bge-m3），复用现有的VectorStore
"""
from typing import List, Any, Optional
import logging

from .base_encoder import BaseEncoder

logger = logging.getLogger(__name__)


class DenseEncoder(BaseEncoder):
    """
    稠密编码器
    
    封装VectorStore的嵌入功能，提供统一的编码接口
    """
    
    def __init__(self, vector_store):
        """
        初始化稠密编码器
        
        Args:
            vector_store: VectorStore实例，包含嵌入模型
        """
        self.vector_store = vector_store
    
    def encode(self, texts: List[str]) -> List[Any]:
        """
        使用bge-m3编码文本
        
        Args:
            texts: 文本列表
            
        Returns:
            编码后的向量列表
        """
        if not self.vector_store.embeddings:
            raise ValueError("嵌入模型未初始化")
        
        # 使用VectorStore的嵌入模型进行编码
        embeddings = self.vector_store.embeddings.embed_documents(texts)
        return embeddings
    
    def calculate_similarity(
        self,
        query_vector: Any,
        doc_vectors: List[Any]
    ) -> List[float]:
        """
        计算查询向量与文档向量的余弦相似度
        
        Args:
            query_vector: 查询向量
            doc_vectors: 文档向量列表
            
        Returns:
            相似度分数列表
        """
        import numpy as np
        
        query_vec = np.array(query_vector)
        doc_vecs = np.array(doc_vectors)
        
        # 计算余弦相似度
        query_norm = np.linalg.norm(query_vec)
        doc_norms = np.linalg.norm(doc_vecs, axis=1)
        
        # 避免除零
        if query_norm == 0:
            return [0.0] * len(doc_vectors)
        
        similarities = np.dot(doc_vecs, query_vec) / (doc_norms * query_norm)
        
        # 处理NaN值
        similarities = np.nan_to_num(similarities, nan=0.0)
        
        return similarities.tolist()

