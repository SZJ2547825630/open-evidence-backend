"""
检索策略基类

定义所有检索策略的统一接口
"""
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional
from sqlalchemy.orm import Session

logger = None  # 延迟导入，避免循环依赖


class RetrievalStrategy(ABC):
    """
    检索策略基类
    
    所有检索算法都应该实现这个接口，便于后续优化和扩展
    """
    
    def __init__(
        self,
        retriever: Any,  # HybridRetriever
        query_expander: Optional[Any] = None,  # QueryExpander
        document_extractor: Optional[Any] = None,  # DocumentExtractor
        reranker: Optional[Any] = None,  # BaseReranker (optional)
    ):
        """
        初始化检索策略
        
        Args:
            retriever: 混合检索器（HybridRetriever）
            query_expander: 问题扩展器（可选）
            document_extractor: 文档抽取器（可选）
        """
        self.retriever = retriever
        self.query_expander = query_expander
        self.document_extractor = document_extractor
        self.reranker = reranker
    
    @abstractmethod
    def retrieve(
        self,
        query: str,
        expanded_query: str,
        analysis_type: str,
        collection_name: str,
        where: Optional[Dict[str, Any]] = None,
        db: Optional[Session] = None,
        **kwargs
    ) -> List[Dict[str, Any]]:
        """
        执行检索
        
        Args:
            query: 原始查询问题（用于获取问题抽取结果，不用于向量检索）
            expanded_query: 扩展后的查询问题（用于向量检索）
            analysis_type: 分析类型（"PICO", "PI-Co", "PCC"）
            collection_name: 向量库名称
            where: 元数据过滤条件
            db: 数据库会话（可选）
            **kwargs: 其他策略特定的参数
            
        Returns:
            检索结果列表
        """
        pass
    
    def get_extraction_for_analysis_type(
        self,
        query: str,
        analysis_type: str,
        db: Optional[Session] = None
    ) -> List[Dict[str, str]]:
        """
        获取指定analysis_type的抽取结果（P、I、C等）
        
        这是一个辅助方法，供子类使用
        委托给 QueryExpander 实现，返回列表格式以保持一致性
        
        Args:
            query: 原始问题
            analysis_type: 分析类型
            db: 数据库会话
            
        Returns:
            抽取结果列表，每个元素是一个字典（包含P、I、C、O等字段）
            如果失败则返回空列表 []
        """
        if not self.query_expander:
            return []
        
        # 委托给 QueryExpander 实现
        return self.query_expander.get_extraction_for_analysis_type(query, analysis_type, db=db)

