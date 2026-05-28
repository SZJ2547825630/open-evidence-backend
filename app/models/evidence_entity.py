from typing import Union, Dict, Any, Optional
import enum
from sqlalchemy import Column, String, ForeignKey
from sqlalchemy.dialects.mysql import BIGINT, TIMESTAMP, ENUM, LONGTEXT
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func
from app.db.base import Base

class StudyDesign(str, enum.Enum):
    RANDOMIZED_CONTROLLED_TRIAL = 'Randomized Controlled Trial'
    Observational_Study = 'Observational Study'
    Pre_specified_Subgroup_Analysis = 'Pre-specified Subgroup Analysis'
    Post_Hoc_Subgroup_Analysis = 'Post Hoc Subgroup Analysis'
    # 注意：重启预处理写入数据库前，要调整MYSQL中的ENUM定义，新增了两个枚举值
    Systematic_Review_Meta_Analysis = 'Systematic Review / Meta-Analysis'
    Clinical_Practice_Guideline = 'Clinical Practice Guideline'
    Study_Protocol = 'Study Protocol'
    Other_Study_Design = 'Other Study Design'

class RCTRisk(str, enum.Enum):
    LOW_RISK = 'Low risk of bias'
    MODERATE_RISK = 'Some concerns'
    HIGH_RISK = 'High risk of bias'

class Paper:
    """
    论文实体类，主要存储论文ID号码，正文信息，研究类型，研究类型判断依据，论文GRADE初始等级，论文GRADE最终等级，论文GRADE最终等级判断依据
    """
    def __init__(self, paper_id: str, paper_text: str):
        # 初始化只需要论文ID号码和正文信息，其他信息都是后续补充
        self.paper_id = paper_id
        self.paper_text = paper_text

    # 设置研究类型
    def set_study_design(self, study_design: Union[StudyDesign, str]):
        """
        设置研究类型

        Args:
            study_design: 研究类型，可以是 StudyDesign 枚举或字符串
        """
        if isinstance(study_design, str):
            # 如果是字符串，尝试转换为枚举
            study_design = self._string_to_enum(study_design)
        self.study_design = study_design

    def _string_to_enum(self, study_design_str: str) -> StudyDesign:
        """
        将字符串转换为 StudyDesign 枚举

        Args:
            study_design_str: 研究类型字符串

        Returns:
            StudyDesign 枚举值

        Raises:
            ValueError: 如果字符串无法匹配任何枚举值
        """
        study_design_str = study_design_str.strip()
        for design in StudyDesign:
            if design.value.lower() == study_design_str.lower():
                return design
        raise ValueError(f"无法将字符串 '{study_design_str}' 转换为 StudyDesign 枚举")

    # 设置研究类型判断依据
    def set_study_design_evidence(self, study_design_evidence: str):
        self.study_design_evidence = study_design_evidence

    # 设置GRADE初始等级
    def set_grade_initial_level(self, grade_initial_level: str):
        self.grade_initial_level = grade_initial_level

    # 设置GRADE最终等级
    def set_grade_final_level(self, grade_final_level: str):
        self.grade_final_level = grade_final_level

    # 设置GRADE最终等级判断依据
    def set_grade_final_level_evidence(self, grade_final_level_evidence: str):
        self.grade_final_level_evidence = grade_final_level_evidence

    # 设置整体偏倚风险评估结果
    def set_overall_risk(self, overall_risk: RCTRisk):
        self.overall_risk = overall_risk

    # 设置整体偏倚风险评估结果判断依据
    def set_overall_risk_evidence(self, overall_risk_evidence: str):
        self.overall_risk_evidence = overall_risk_evidence

    # 设置具体偏倚风险评估结果
    def set_bias_detail_result(self, bias_detail_result: Dict[str, Dict[str, Any]]):
        """
        设置具体偏倚风险评估结果

        以字典形式存储各个domain的评估结果，对应PaperBiasDetailEntity中的字段。
        字典格式：
        {
            "randomization_process_question": {
                "judgement": "Low risk of bias",
                "judgement_reasoning": "..."
            },
            "intended_intervention": {
                "judgement": "Some concerns",
                "judgement_reasoning": "..."
            },
            ...
        }

        Args:
            bias_detail_result: 包含各个domain评估结果的字典
                - 键为domain名称（如 "randomization_process_question"）
                - 值为包含 "judgement" 和 "judgement_reasoning" 的字典
        """
        # 支持的domain名称列表
        valid_domains = [
            "randomization_process_question",
            "intended_intervention",
            "missing_outcome",
            "measurement_of_the_outcome",
            "selection_of_the_reported_result"
        ]

        # 初始化bias_detail_result属性（如果不存在）
        if not hasattr(self, 'bias_detail_result'):
            self.bias_detail_result = {}

        # 验证并存储每个domain的结果
        for domain, domain_result in bias_detail_result.items():
            if domain not in valid_domains:
                raise ValueError(f"不支持的domain名称: {domain}。支持的domain: {', '.join(valid_domains)}")

            if not isinstance(domain_result, dict):
                raise ValueError(f"domain {domain} 的结果必须是字典类型")

            # 验证字典中是否包含judgement和judgement_reasoning
            if 'judgement' not in domain_result:
                raise ValueError(f"domain {domain} 的结果中缺少 'judgement' 字段")

            # judgement_reasoning 是可选的
            self.bias_detail_result[domain] = {
                'judgement': domain_result.get('judgement'),
                'judgement_reasoning': domain_result.get('judgement_reasoning', '')
            }

    def __str__(self):
        study_design_str = self.study_design.value if isinstance(self.study_design, StudyDesign) else self.study_design
        return f"Paper ID: {self.paper_id}, Study Design: {study_design_str}, Grade Initial Level: {self.grade_initial_level}, Grade Final Level: {self.grade_final_level}"


class PaperEntity(Base):
    """论文偏倚评估结果表"""
    __tablename__ = "papers_bias_assessment"

    id = Column(BIGINT(unsigned=True), primary_key=True, autoincrement=True, comment='主键ID')
    paper_id = Column(String(255), nullable=False, unique=True, index=True, comment='论文ID')
    study_design = Column(ENUM(StudyDesign), nullable=False, index=True, comment='研究类型')
    grade_initial_level = Column(String(10), nullable=False, index=True, comment='GRADE初始等级')
    grade_final_level = Column(String(10), nullable=False, index=True, comment='GRADE最终等级')
    overall_risk = Column(ENUM(RCTRisk), nullable=True, index=True, comment='整体偏倚风险评估结果')
    overall_risk_reasoning = Column(LONGTEXT, nullable=True, comment='整体偏倚风险评估结果判断依据')

    created_at = Column(TIMESTAMP, server_default=func.now(), comment='创建时间')
    updated_at = Column(TIMESTAMP, server_default=func.now(), onupdate=func.now(), comment='更新时间')

    # 建立与 bias_detail 的关系（可选的一对一关系，因为有些Paper可能没有详细评估数据）
    bias_detail = relationship("PaperBiasDetailEntity", back_populates="paper", uselist=False, cascade="all, delete-orphan")


class PaperBiasDetailEntity(Base):
    """论文偏倚评估详细结果表 - 存储各个domain的评估结果"""
    __tablename__ = "papers_bias_detail"

    id = Column(BIGINT(unsigned=True), primary_key=True, autoincrement=True, comment='主键ID')
    paper_id = Column(BIGINT(unsigned=True), ForeignKey("papers_bias_assessment.id", ondelete="CASCADE", onupdate="CASCADE"), nullable=False, unique=True, index=True, comment='论文ID外键')

    # 各个domain的judgement字段
    randomization_process_question_judgement = Column(String(50), nullable=True, comment='随机化过程评估结果')
    randomization_process_question_judgement_reasoning = Column(LONGTEXT, nullable=True, comment='随机化过程评估结果判断依据')

    intended_intervention_judgement = Column(String(50), nullable=True, comment='预期干预评估结果')
    intended_intervention_judgement_reasoning = Column(LONGTEXT, nullable=True, comment='预期干预评估结果判断依据')

    missing_outcome_judgement = Column(String(50), nullable=True, comment='缺失结局评估结果')
    missing_outcome_judgement_reasoning = Column(LONGTEXT, nullable=True, comment='缺失结局评估结果判断依据')

    measurement_of_the_outcome_judgement = Column(String(50), nullable=True, comment='结局测量评估结果')
    measurement_of_the_outcome_judgement_reasoning = Column(LONGTEXT, nullable=True, comment='结局测量评估结果判断依据')

    selection_of_the_reported_result_judgement = Column(String(50), nullable=True, comment='报告结果选择评估结果')
    selection_of_the_reported_result_judgement_reasoning = Column(LONGTEXT, nullable=True, comment='报告结果选择评估结果判断依据')

    created_at = Column(TIMESTAMP, server_default=func.now(), comment='创建时间')
    updated_at = Column(TIMESTAMP, server_default=func.now(), onupdate=func.now(), comment='更新时间')

    # 建立与 paper 的关系
    paper = relationship("PaperEntity", back_populates="bias_detail")