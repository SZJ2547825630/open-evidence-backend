"""
临床版数据模型定义

包含：
- GuidelineMetadata: 指南元数据表
- Recommendation: 诊疗意见表
"""
import enum
from sqlalchemy import Column, String, Text, Integer, JSON, ForeignKey, Index
from sqlalchemy.dialects.mysql import BIGINT, TIMESTAMP
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func

from app.db.base import Base


class ProcessStatus(str, enum.Enum):
    """处理状态枚举"""
    pending = "pending"
    processing = "processing"
    completed = "completed"
    failed = "failed"


class GuidelineMetadata(Base):
    """指南元数据表"""
    __tablename__ = "guideline_metadata"

    id = Column(BIGINT(unsigned=True), primary_key=True, autoincrement=True, comment='主键ID')
    
    # 基本信息
    doc_name = Column(String(500), nullable=False, comment='文档文件名')
    title = Column(String(1000), nullable=False, comment='指南标题')
    doc_type = Column(String(100), default="Guideline", comment='文档类型')
    
    # 元信息
    publish_year = Column(Integer, comment='发布年份（从文件名提取）')
    publish_org = Column(String(500), comment='发布机构')
    
    # 处理状态
    process_status = Column(String(50), default="pending", index=True,
                           comment='处理状态：pending/processing/completed/failed')
    rec_count = Column(Integer, default=0, comment='抽取的Recommendation数量')
    
    # 时间戳
    created_at = Column(TIMESTAMP, server_default=func.now(), comment='创建时间')
    updated_at = Column(TIMESTAMP, server_default=func.now(), onupdate=func.now(), comment='更新时间')
    
    # 关联
    recommendations = relationship("Recommendation", back_populates="guideline", cascade="all, delete-orphan")
    
    __table_args__ = (
        Index('idx_guideline_doc_name', 'doc_name'),
        Index('idx_guideline_publish_year', 'publish_year'),
    )


class Recommendation(Base):
    """
    诊疗意见表
    
    设计理念（基于RAG专家建议）：
    - scenario: 推荐场景描述，用于向量检索匹配用户问题
    - rec_text: 具体的推荐建议/治疗措施
    - supporting_context: 所在段落的完整内容，提供背景依据
    
    检索流程：用户问题 → 匹配 scenario → 返回 rec_text + supporting_context
    """
    __tablename__ = "recommendation"
    
    id = Column(BIGINT(unsigned=True), primary_key=True, autoincrement=True, comment='主键ID')
    
    # 关联指南
    guideline_id = Column(BIGINT(unsigned=True), ForeignKey('guideline_metadata.id', ondelete="CASCADE"), 
                          nullable=False, index=True, comment='关联指南ID')
    
    # 核心内容（场景 + 推荐 分离）
    scenario = Column(Text, nullable=False, comment='推荐场景描述，用于向量检索匹配，如"65岁以上高血压患者的血压控制目标"')
    rec_text = Column(Text, nullable=False, comment='具体推荐建议，如"建议血压控制目标<130/80mmHg"')
    
    # 分类信息
    topic = Column(String(100), nullable=False, index=True,
                   comment='话题分类：筛查/诊断/分层/治疗目标/用药/随访/转诊/禁忌/生活方式/其他')
    
    # 适用条件（结构化JSON，与 scenario 对应）
    applicability = Column(JSON, comment='''
        结构化适用条件：
        {
            "population": "适用人群",
            "conditions": ["合并症/特殊情况"],
            "thresholds": ["数值阈值"],
            "exclusions": ["排除条件"]
        }
    ''')
    
    # 证据等级
    strength = Column(String(50), index=True, comment='推荐强度：I/IIa/IIb/III')
    evidence_level = Column(String(50), index=True, comment='证据等级：A/B/C')
    
    # 上下文
    supporting_context = Column(Text, comment='解释性上下文')
    heading_path = Column(JSON, comment='章节路径')
    source_block_id = Column(String(100), comment='来源内容块ID')
    
    # 向量化状态
    vector_indexed = Column(Integer, default=0, comment='是否已向量化：0否/1是')
    vector_chunk_id = Column(String(200), comment='向量库chunk ID')
    
    # 时间戳
    created_at = Column(TIMESTAMP, server_default=func.now(), comment='创建时间')
    updated_at = Column(TIMESTAMP, server_default=func.now(), onupdate=func.now(), comment='更新时间')
    
    # 关联
    guideline = relationship("GuidelineMetadata", back_populates="recommendations")


# Topic枚举值（用于验证）
RECOMMENDATION_TOPICS = [
    "筛查",      # screening
    "诊断",      # diagnosis
    "分层",      # risk_stratification
    "治疗目标",   # treatment_target
    "用药",      # medication
    "随访",      # follow_up
    "转诊",      # referral
    "禁忌",      # contraindication
    "生活方式",   # lifestyle
    "其他"       # other
]
