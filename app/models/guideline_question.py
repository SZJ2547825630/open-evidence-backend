"""
指南预设问题数据模型

用于存储指南中的原问题与子问题，支持后续问题路由：
- 用户输入问题 → 匹配原问题或子问题
- 若命中原问题 → 返回子问题列表供用户选择
- 子问题映射回原问题 → 关联官方候选文献列表 → 调整检索策略

包含：
- GuidelineQuestion: 指南原问题（主问题）
- GuidelineSubQuestion: 指南子问题（由推荐条目拆分）
"""
from sqlalchemy import Column, String, Text, Integer, ForeignKey, UniqueConstraint, Index
from sqlalchemy.dialects.mysql import BIGINT, TIMESTAMP, LONGTEXT
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func

from app.db.base import Base


class GuidelineQuestion(Base):
    """
    指南原问题表（主问题）

    每条记录对应指南中的一个临床问题，如 "中国成人高血压诊断标准的合理水平？"
    一个原问题下可包含多个子问题（由推荐条目拆解而来）。
    """
    __tablename__ = "guideline_question"

    id = Column(BIGINT(unsigned=True), primary_key=True, autoincrement=True, comment='主键ID')

    guideline_name = Column(String(500), nullable=False, index=True,
                            comment='来源指南名称，如"中国高血压临床实践指南"')
    question_number = Column(String(20), nullable=False,
                             comment='问题编号，如 1, 11‑1, 11‑2')
    question = Column(Text, nullable=False, comment='原问题文本')
    recommendation_explanation = Column(LONGTEXT, comment='推荐解释/背景说明')
    normalized_dois = Column(
        LONGTEXT,
        comment='标准化DOI列表（JSON数组字符串）'
    )

    created_at = Column(TIMESTAMP, server_default=func.now(), comment='创建时间')
    updated_at = Column(TIMESTAMP, server_default=func.now(), onupdate=func.now(), comment='更新时间')

    sub_questions = relationship(
        "GuidelineSubQuestion",
        back_populates="parent_question",
        cascade="all, delete-orphan",
        order_by="GuidelineSubQuestion.sort_order",
    )

    __table_args__ = (
        UniqueConstraint('guideline_name', 'question_number', name='uk_guideline_question_number'),
        Index('idx_guideline_name_question', 'guideline_name'),
    )


class GuidelineSubQuestion(Base):
    """
    指南子问题表

    每条记录对应原问题下的一个推荐条目拆出的子问题。
    即使原问题只有一个推荐且子问题文本与原问题一致，也需在此表存储。
    """
    __tablename__ = "guideline_sub_question"

    id = Column(BIGINT(unsigned=True), primary_key=True, autoincrement=True, comment='主键ID')

    question_id = Column(
        BIGINT(unsigned=True),
        ForeignKey('guideline_question.id', ondelete="CASCADE"),
        nullable=False, index=True,
        comment='关联原问题ID',
    )

    sort_order = Column(Integer, nullable=False, default=0,
                        comment='排序序号，保持推荐条目在原问题中的顺序')
    sub_question = Column(Text, nullable=False, comment='子问题文本')
    recommendation = Column(Text, comment='对应的推荐建议正文')
    recommendation_level = Column(String(20), comment='推荐等级，如 1A, 1B, 2C, GPS')

    created_at = Column(TIMESTAMP, server_default=func.now(), comment='创建时间')
    updated_at = Column(TIMESTAMP, server_default=func.now(), onupdate=func.now(), comment='更新时间')

    parent_question = relationship("GuidelineQuestion", back_populates="sub_questions")

    __table_args__ = (
        Index('idx_sub_question_question_id', 'question_id'),
    )
