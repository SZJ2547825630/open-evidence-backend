"""
RAG 数据模型定义
"""
import enum
from sqlalchemy import Column, String, Text, JSON, ForeignKey, UniqueConstraint, Index
from sqlalchemy.dialects.mysql import BIGINT, TIMESTAMP, ENUM, LONGTEXT
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func
from app.db.base import Base


# 定义枚举类型以供 SQLAlchemy 使用
class AnalysisType(str, enum.Enum):
    PICO = "PICO"
    PI_Co = "PI-Co"
    PCC = "PCC"

class ResultType(str, enum.Enum):
    extraction = "extraction"
    rewrite = "rewrite"

class ArticlesMetadata(Base):
    """文献元数据表"""
    __tablename__ = "articles_metadata"

    id = Column(BIGINT(unsigned=True), primary_key=True, autoincrement=True, comment='主键ID')
    paper_index = Column(String(50), nullable=False, unique=True, comment='论文索引号')
    title = Column(Text, nullable=False, comment='论文标题')
    abstract = Column(LONGTEXT, comment='摘要内容')
    doi = Column(String(255), nullable=True, index=True, comment='数字对象标识符DOI')
    doc_name = Column(String(500), comment='文档名称（文件路径）')
    doc_type = Column(String(100), nullable=False, index=True, comment='文档类型')
    
    analysis_type = Column(ENUM(AnalysisType), nullable=False, index=True, comment='分析类型')
    published = Column(String(50), index=True, comment='发布日期')
    
    authors = Column(JSON, comment='作者列表')
    publication_types = Column(JSON, comment='发表类型列表')
    
    created_at = Column(TIMESTAMP, server_default=func.now(), comment='创建时间')
    updated_at = Column(TIMESTAMP, server_default=func.now(), onupdate=func.now(), comment='更新时间')

    # 复合唯一索引
    __table_args__ = (
        UniqueConstraint('doi', 'analysis_type', name='uk_doi_analysis_type'),
    )


class QueryExtraction(Base):
    """查询抽取结果表"""
    __tablename__ = "query_extractions"

    id = Column(BIGINT(unsigned=True), primary_key=True, autoincrement=True, comment='主键ID')
    query_hash = Column(String(64), nullable=False, index=True, comment='查询文本的MD5哈希值')
    query_text = Column(Text, nullable=False, comment='原始查询文本')
    analysis_type = Column(ENUM(AnalysisType), nullable=False, index=True, comment='分析类型')
    result_type = Column(ENUM(ResultType), nullable=False, comment='结果类型')
    
    extraction_result = Column(JSON, comment='抽取结果')
    rewrite_result = Column(Text, comment='重写结果')
    
    created_at = Column(TIMESTAMP, server_default=func.now(), comment='创建时间')
    updated_at = Column(TIMESTAMP, server_default=func.now(), onupdate=func.now(), comment='更新时间')

    __table_args__ = (
        UniqueConstraint('query_hash', 'analysis_type', 'result_type', name='uk_query_hash_analysis_type_result_type'),
    )


class DocExtraction(Base):
    """文档抽取结果表"""
    __tablename__ = "doc_extractions"

    id = Column(BIGINT(unsigned=True), primary_key=True, autoincrement=True, comment='主键ID')
    abstract_hash = Column(String(64), nullable=False, index=True, comment='摘要文本的MD5哈希值')
    abstract_text = Column(LONGTEXT, nullable=False, comment='摘要文本')
    doi = Column(String(255), index=True, comment='数字对象标识符')
    analysis_type = Column(ENUM(AnalysisType), nullable=False, index=True, comment='分析类型')
    extraction_index = Column(BIGINT(unsigned=True), nullable=False, default=0, comment='抽取结果序号')
    
    extraction_result = Column(JSON, nullable=False, comment='抽取结果')
    
    created_at = Column(TIMESTAMP, server_default=func.now(), comment='创建时间')
    updated_at = Column(TIMESTAMP, server_default=func.now(), onupdate=func.now(), comment='更新时间')

    __table_args__ = (
        UniqueConstraint('abstract_hash', 'analysis_type', 'extraction_index', name='uk_abstract_hash_analysis_type_extraction_index'),
    )


class VectorCollection(Base):
    """向量库集合管理表"""
    __tablename__ = "vector_collections"

    collection_id = Column(BIGINT(unsigned=True), primary_key=True, autoincrement=True, comment='集合ID')
    collection_name = Column(String(255), nullable=False, unique=True, comment='实际集合名称')
    collection_type = Column(String(255), nullable=False, index=True, comment='用途类别')
    
    created_at = Column(TIMESTAMP, server_default=func.now(), comment='创建时间')
    updated_at = Column(TIMESTAMP, server_default=func.now(), onupdate=func.now(), comment='更新时间')

    # 建立与 chunks 的关系
    chunks = relationship("VectorCollectionChunk", back_populates="collection", cascade="all, delete-orphan")


class VectorCollectionChunk(Base):
    """向量库集合区块管理表"""
    __tablename__ = "vector_collection_chunks"

    chunk_id = Column(BIGINT(unsigned=True), primary_key=True, autoincrement=True, comment='主键ID')
    collection_id = Column(BIGINT(unsigned=True), ForeignKey("vector_collections.collection_id", ondelete="CASCADE", onupdate="CASCADE"), nullable=False, index=True, comment='集合ID')
    vector_chunk_id = Column(String(500), nullable=False, unique=True, comment='区块ID')
    doi = Column(String(255), nullable=False, index=True, comment='文献DOI')
    chunk_category = Column(String(50), nullable=False, index=True, comment='区块类别')
    
    created_at = Column(TIMESTAMP, server_default=func.now(), comment='创建时间')
    updated_at = Column(TIMESTAMP, server_default=func.now(), onupdate=func.now(), comment='更新时间')

    # 建立与 collection 的关系
    collection = relationship("VectorCollection", back_populates="chunks")

    __table_args__ = (
        Index('idx_collection_doi', 'collection_id', 'doi'),
    )