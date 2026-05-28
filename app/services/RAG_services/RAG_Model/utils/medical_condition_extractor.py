"""
医学病症提取器

从文本中提取医学病症关键词，用于检索优化
"""
from typing import Set
import logging

logger = logging.getLogger(__name__)


class MedicalConditionExtractor:
    """
    医学病症提取器
    
    使用关键词匹配方法识别常见的医学病症术语
    """
    
    # 常见的医学病症关键词（可以根据需要扩展）
    COMMON_CONDITIONS = [
        # 高血压及血压异常
        'hypertension', 'hypertensive', 'htn',
        'resistant hypertension', 'refractory hypertension',
        'white coat hypertension', 'masked hypertension',
        'blood pressure', 'bp', 'sbp', 'dbp',

        # 冠心病 / 动脉粥样硬化性心血管病
        'coronary artery disease', 'cad',
        'ischemic heart disease',
        'stable angina', 'unstable angina',
        'myocardial infarction', 'mi',
        'acute coronary syndrome', 'acs',
        'atherosclerotic cardiovascular disease', 'ascvd',
        'cardiovascular disease', 'cvd', 'cardiovascular',

        # 心力衰竭 & 心肌结构
        'heart failure', 'hf',
        'hfref', 'hfpef',
        'left ventricular hypertrophy', 'lvh',
        'cardiomyopathy',

        # 心律失常
        'atrial fibrillation', 'af', 'afib',
        'atrial flutter',
        'ventricular tachycardia', 'vt',
        'arrhythmia',

        # 脑血管事件
        'stroke', 'cerebrovascular',
        'transient ischemic attack', 'tia',
        'intracerebral hemorrhage', 'subarachnoid hemorrhage',

        # 肾脏相关
        'chronic kidney disease', 'ckd',
        'end stage renal disease', 'esrd',
        'kidney', 'renal', 'nephropathy',
        'albuminuria', 'proteinuria',

        # 代谢性疾病
        'diabetes mellitus', 'type 1 diabetes', 'type 2 diabetes',
        'diabetes', 'diabetic',
        'metabolic syndrome',
        'dyslipidemia', 'hyperlipidemia',
        'hypercholesterolemia', 'hypertriglyceridemia',
        'cholesterol',
        'obesity', 'overweight',

        # 其他与高血压高度相关的病症 / 状态
        'peripheral artery disease', 'pad',
        'carotid artery disease',
        'dementia', 'vascular dementia', 'alzheimer',
        'obstructive sleep apnea', 'osa',
    ]
    
    @classmethod
    def extract(cls, text: str) -> Set[str]:
        """
        从文本中提取医学病症关键词
        
        Args:
            text: 输入文本
            
        Returns:
            病症关键词集合
        """
        if not text:
            return set()
        
        text_lower = text.lower()
        found_conditions = set()
        
        # 匹配病症关键词
        for condition in cls.COMMON_CONDITIONS:
            if condition in text_lower:
                found_conditions.add(condition)
        
        return found_conditions
    
    @classmethod
    def calculate_coverage_score(
        cls,
        query_conditions: Set[str],
        doc_conditions: Set[str]
    ) -> float:
        """
        TODO 计算病症覆盖情况的奖励/惩罚分数

        设计思路：
        1. 先看"召回"——问题里的病症有多少被覆盖（越多越好）
        2. 再看"额外病症"——文档多出来多少病症（越多越差）
        3. 综合成一个 0~1 的相似度，再映射到 [0.5, 1.3] 的调整系数
        
        Args:
            query_conditions: 问题中的病症集合
            doc_conditions: 文档中的病症集合
            
        Returns:
            调整系数（0.5~1.3）
        """
        # 问题中没有病症信息，不做调整
        if not query_conditions:
            return 1.0

        # 文档中完全没有病症，但问题里有 → 直接给一个比较明显的惩罚
        if not doc_conditions:
            return 0.7

        intersection = query_conditions & doc_conditions

        # 文档一个查询病症都没覆盖 → 强惩罚
        if not intersection:
            return 0.5

        # 召回率：问题里的病症有多少被覆盖
        recall = len(intersection) / len(query_conditions)

        # 文档里多出来的病症数量
        extra = len(doc_conditions - query_conditions)

        # 对"多出来的病症"做一个衰减因子：
        # extra 越多，extra_factor 越小（例如 extra=0 时为 1；extra=5 时明显变小）
        alpha = 0.5  # 每个额外病症带来的惩罚强度，可按需要调节
        extra_factor = 1.0 / (1.0 + alpha * extra)

        # 综合得分：以 recall 为主体，被多余病症衰减
        similarity = recall * extra_factor  # 范围大致在 0~1

        # 映射到调整系数 [0.5, 1.3]：
        # similarity = 0 → 0.5（强惩罚）
        # similarity = 1 → 1.3（强奖励）
        adjustment = 0.5 + 0.8 * similarity

        # 再保险裁剪一下
        adjustment = max(0.5, min(1.3, adjustment))

        return adjustment
    
    @classmethod
    def condition_similarity_from_adjustment(cls, coverage_adjustment: float) -> float:
        """
        将 [0.5, 1.3] 的调整系数映射到 [0, 1] 的病症相似度
        0.5 -> 0   （最差）
        1.3 -> 1   （最好）
        中间线性插值
        
        Args:
            coverage_adjustment: 调整系数（0.5~1.3）
            
        Returns:
            病症相似度（0~1）
        """
        # 防御性裁剪，避免因为数值误差超出范围
        coverage_adjustment = max(0.5, min(1.3, coverage_adjustment))
        return (coverage_adjustment - 0.5) / 0.8
    
    @classmethod
    def combine_similarity_with_conditions(
        cls,
        pi_similarity: float,
        coverage_adjustment: float,
        alpha: float = 0.3,
    ) -> float:
        """
        将语义相似度 pi_similarity 与病症覆盖情况融合成最终打分。

        Args:
            pi_similarity: 原始语义相似度（0~1）
            coverage_adjustment: 病症覆盖调整系数（约 0.5~1.3）
            alpha: 病症相似度的权重，0~1，越大说明越看重病症匹配

        Returns:
            融合后的相似度（0~1）
        """
        # 映射到 0~1 的病症相似度
        condition_similarity = cls.condition_similarity_from_adjustment(coverage_adjustment)

        # 加权平均：最终得分同时考虑语义相似度+病症匹配
        # - alpha 越大，病症匹配影响越大
        # - 在 pi_similarity 一样时，condition_similarity 越大，最终分数越高
        final_score = (1 - alpha) * pi_similarity + alpha * condition_similarity

        # 防御性裁剪
        final_score = max(0.0, min(1.0, final_score))
        return final_score

