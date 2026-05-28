"""
相似度计算工具

提供批量相似度计算等优化功能
"""
from typing import List, Any
import logging

logger = logging.getLogger(__name__)


class SimilarityCalculator:
    """
    相似度计算工具类
    
    提供批量相似度计算等优化功能
    """
    
    @staticmethod
    def batch_calculate(
        retriever: Any,  # HybridRetriever
        query_text: str,
        doc_texts: List[str]
    ) -> List[float]:
        """
        批量计算一个查询文本与多个文档文本的相似度（优化版本）
        
        对于相同的查询文本，只嵌入一次，然后与多个文档文本批量计算相似度
        这可以显著提升性能，特别是当有多个文档需要与同一个查询文本比较时
        
        Args:
            retriever: 混合检索器（HybridRetriever）
            query_text: 查询文本（单个）
            doc_texts: 文档文本列表（多个）
            
        Returns:
            相似度分数列表，与 doc_texts 一一对应
        """
        if not doc_texts:
            return []
        
        # 使用 HybridRetriever 的批量计算方法
        if hasattr(retriever, 'calculate_text_similarities_batch'):
            return retriever.calculate_text_similarities_batch(query_text, doc_texts)
        else:
            # 回退到逐个计算
            logger.warning("HybridRetriever 不支持批量计算，回退到逐个计算")
            results = []
            for doc_text in doc_texts:
                similarity = retriever.calculate_text_similarity(query_text, doc_text)
                results.append(similarity)
            return results

