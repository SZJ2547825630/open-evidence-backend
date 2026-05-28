"""
编码器基类

定义编码器的统一接口
"""
from abc import ABC, abstractmethod
from typing import List, Any, Optional


class BaseEncoder(ABC):
    """编码器基类"""
    
    @abstractmethod
    def encode(self, texts: List[str]) -> List[Any]:
        """
        编码文本为向量
        
        Args:
            texts: 文本列表
            
        Returns:
            编码后的向量列表
        """
        pass
    
    @abstractmethod
    def calculate_similarity(
        self,
        query_vector: Any,
        doc_vectors: List[Any]
    ) -> List[float]:
        """
        计算查询向量与文档向量的相似度
        
        Args:
            query_vector: 查询向量
            doc_vectors: 文档向量列表
            
        Returns:
            相似度分数列表
        """
        pass

