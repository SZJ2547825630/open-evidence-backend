"""
Recommendation抽取器

采用"规则候选召回 + LLM结构化抽取"两阶段策略，从标准化MD中抽取诊疗意见。

优化特性：
- 动态批处理：根据内容长度自动调整批次大小
- 增强Prompt：要求输出完整的上下文信息
- JSON修复：支持修复常见的JSON格式错误
"""
import re
import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Tuple

from app.utils.llm_config import create_llm_client_from_settings, get_default_llm_model_name
from .md_normalizer import NormalizedDocument, ContentBlock

logger = logging.getLogger(__name__)

DEFAULT_MODEL_NAME = get_default_llm_model_name()

# 动态批处理的字符阈值（更保守，避免超时）
BATCH_CHAR_THRESHOLDS = {
    'small': 800,     # 平均<800字符：batch_size = 3
    'medium': 1500,   # 平均<1500字符：batch_size = 2
    # 超过medium：batch_size = 1
}


def _create_llm_client(model_name: Optional[str] = None):
    """创建LLM客户端（遵循项目规范）"""
    try:
        return create_llm_client_from_settings(
            model_name=model_name or DEFAULT_MODEL_NAME,
            timeout=90,  # 增加超时时间到60秒
        )
    except ValueError as e:
        logger.warning("%s", e)
        return None


def _try_fix_json(json_str: str) -> Optional[str]:
    """
    尝试修复常见的JSON格式错误
    
    常见问题：
    1. 最后一个元素后多余的逗号
    2. 缺少结束括号
    3. 字符串中的换行符未转义
    """
    # 移除可能的markdown代码块标记
    json_str = re.sub(r'^```json\s*', '', json_str.strip())
    json_str = re.sub(r'\s*```$', '', json_str)
    
    # 1. 修复最后一个元素后多余的逗号 (,])
    json_str = re.sub(r',\s*\]', ']', json_str)
    json_str = re.sub(r',\s*\}', '}', json_str)
    
    # 2. 尝试补全缺失的括号
    open_brackets = json_str.count('[')
    close_brackets = json_str.count(']')
    if open_brackets > close_brackets:
        json_str = json_str + ']' * (open_brackets - close_brackets)
    
    open_braces = json_str.count('{')
    close_braces = json_str.count('}')
    if open_braces > close_braces:
        json_str = json_str + '}' * (open_braces - close_braces)
    
    # 3. 修复未转义的换行符（在字符串值内）
    # 这是一个简化处理，可能不完美
    def escape_newlines_in_strings(match):
        s = match.group(0)
        return s.replace('\n', '\\n').replace('\r', '\\r')
    
    # 匹配JSON字符串值
    json_str = re.sub(r'"[^"\\]*(?:\\.[^"\\]*)*"', escape_newlines_in_strings, json_str)
    
    return json_str


def _parse_json_robust(json_str: str) -> Optional[List[Dict]]:
    """
    健壮的JSON解析，支持多种修复策略
    
    Returns:
        解析后的列表，失败返回None
    """
    # 1. 直接解析
    try:
        return json.loads(json_str)
    except json.JSONDecodeError:
        pass
    
    # 2. 提取JSON数组部分
    json_match = re.search(r'\[[\s\S]*\]', json_str)
    if json_match:
        extracted = json_match.group()
        try:
            return json.loads(extracted)
        except json.JSONDecodeError:
            pass
        
        # 3. 尝试修复后解析
        fixed = _try_fix_json(extracted)
        if fixed:
            try:
                return json.loads(fixed)
            except json.JSONDecodeError as e:
                logger.debug(f"修复后仍无法解析: {e}")
    
    # 4. 尝试使用json5（更宽松的解析器）
    try:
        import json5
        return json5.loads(json_str)
    except ImportError:
        logger.debug("json5未安装，跳过宽松解析")
    except Exception as e:
        logger.debug(f"json5解析失败: {e}")
    
    return None


@dataclass
class Applicability:
    """适用条件"""
    population: Optional[str] = None        # 适用人群
    conditions: List[str] = field(default_factory=list)  # 合并症/特殊情况
    thresholds: List[str] = field(default_factory=list)  # 数值阈值
    exclusions: List[str] = field(default_factory=list)  # 排除条件
    
    def to_dict(self) -> Dict:
        return {
            "population": self.population,
            "conditions": self.conditions,
            "thresholds": self.thresholds,
            "exclusions": self.exclusions
        }


@dataclass
class ExtractedRecommendation:
    """
    抽取的诊疗意见
    
    设计理念（基于RAG专家建议）：
    - scenario: 推荐场景描述，用于向量检索匹配用户问题
    - rec_text: 具体的推荐建议/治疗措施
    - supporting_context: 所在段落完整内容，提供背景依据
    
    检索流程：用户问题 → 向量匹配 scenario → 返回 rec_text + supporting_context
    """
    scenario: str                           # 推荐场景描述（用于向量检索）
    rec_text: str                           # 具体推荐建议
    topic: str                              # 话题分类
    applicability: Applicability = field(default_factory=Applicability)
    strength: Optional[str] = None          # 推荐强度
    evidence_level: Optional[str] = None    # 证据等级
    supporting_context: Optional[str] = None  # 所在段落完整内容
    source_block_id: str = ""               # 来源内容块ID
    heading_path: List[str] = field(default_factory=list)  # 章节路径


@dataclass
class CandidateBlock:
    """候选块"""
    block: ContentBlock
    score: float


class RecommendationExtractor:
    """Recommendation抽取器（优化版）"""
    
    # 诊疗意见关键词（扩展版 - 增加定义和标准类关键词）
    RECOMMENDATION_KEYWORDS = [
        "推荐", "建议", "应", "不应", "首选", "可考虑", "禁忌",
        "必须", "避免", "目标", "阈值", "转诊", "可以", "不宜",
        "强烈", "优先", "常规", "酌情",
        # 新增：定义/标准/诊断类
        "定义", "标准", "诊断为", "分级", "分期", "分类",
        "指标", "界值", "切点", "达标"
    ]
    
    # 数值阈值模式（用于召回包含具体数值标准的段落）
    THRESHOLD_PATTERNS = [
        r'[≥≤><]\s*\d+',                    # ≥140, <130
        r'\d+\s*[-~]\s*\d+\s*mmHg',          # 140-159 mmHg
        r'\d+\s*[-~]\s*\d+\s*mmol/L',        # 4.9-5.5 mmol/L
        r'\d+\s*[-~]\s*\d+\s*mg/dl',         # 100-130 mg/dl
        r'BMI\s*[≥≤><]?\s*\d+',              # BMI≥24
        r'[血压|血糖|LDL|HDL].{0,10}[≥≤><]\s*\d+',  # 血压≥140
    ]
    
    # 结构标记
    STRUCTURE_MARKERS = [
        "要点", "推荐意见", "治疗目标", "诊断标准",
        "筛查流程", "用药方案", "随访", "转诊指征"
    ]
    
    # 等级标记正则
    GRADE_PATTERNS = [
        r'\([IⅠⅡ]+[ab]?,\s*[ABC]\)',  # (I,A), (IIa,B)
        r'[IⅠⅡ]+[ab]?类',              # I类, IIa类
        r'证据等级[ABC]',               # 证据等级A
        r'●+○*',                        # ●●○○
        r'\(Ⅰ,\s*[ABC]\)',             # (Ⅰ,A)
        r'\(Ⅱ[ab],\s*[ABC]\)',         # (Ⅱa,B)
    ]
    
    # Topic分类关键词映射
    TOPIC_KEYWORDS_MAP = {
        "筛查": ["筛查", "普查", "检出", "早期发现", "高危人群"],
        "诊断": ["诊断", "确诊", "诊断标准", "鉴别", "评估"],
        "分层": ["分层", "分级", "危险分层", "风险评估", "危险度"],
        "治疗目标": ["目标", "达标", "控制目标", "靶目标"],
        "用药": ["用药", "药物", "降压药", "剂量", "联合用药", "首选药"],
        "随访": ["随访", "复查", "监测", "定期"],
        "转诊": ["转诊", "转院", "急诊", "住院"],
        "禁忌": ["禁忌", "禁用", "不宜", "慎用", "避免"],
        "生活方式": ["生活方式", "饮食", "运动", "戒烟", "限酒", "减重"],
    }
    
    def __init__(self, model_name: str = None, config: Dict = None):
        self.model_name = model_name or DEFAULT_MODEL_NAME
        # 合并默认配置和传入配置（传入配置覆盖默认值）
        self.config = self._default_config()
        if config:
            self.config.update(config)
        self._grade_patterns = [re.compile(p) for p in self.GRADE_PATTERNS]
        self._threshold_patterns = [re.compile(p) for p in self.THRESHOLD_PATTERNS]
    
    def _default_config(self) -> Dict:
        return {
            'recall_threshold': 0.25,   # 降低阈值，减少漏检
            'base_batch_size': 2,       # 基础批次大小（保守值，避免超时）
            'use_llm': True,            # 是否使用LLM进行结构化抽取
            'max_tokens': 8192,         # 增加输出token限制
            'enable_dynamic_batch': True  # 启用动态批处理
        }
    
    def extract(self, normalized_doc: NormalizedDocument) -> List[ExtractedRecommendation]:
        """
        主抽取流程：
        1. 规则候选召回
        2. LLM结构化抽取（可选）
        3. 去重与合并
        """
        logger.info(f"开始抽取Recommendation: {normalized_doc.doc_name}")
        
        # 1. 规则候选召回
        candidates = self._rule_based_recall(normalized_doc)
        logger.info(f"规则召回候选块: {len(candidates)} 个")
        
        if not candidates:
            logger.warning("未找到候选块")
            return []
        
        # 2. LLM结构化抽取或规则抽取
        if self.config.get('use_llm', True):
            recommendations = self._llm_extract(candidates, normalized_doc)
        else:
            recommendations = self._rule_extract(candidates, normalized_doc)
        
        logger.info(f"抽取完成: {len(recommendations)} 条Recommendation")
        
        # 3. 去重
        recommendations = self._deduplicate(recommendations)
        
        return recommendations
    
    def _rule_based_recall(self, doc: NormalizedDocument) -> List[CandidateBlock]:
        """规则候选召回"""
        candidates = []
        
        for block in doc.blocks:
            # 跳过纯标题块
            if block.block_type == "heading" and block.heading_level <= 2:
                continue
            
            score = self._calculate_candidate_score(block)
            if score > self.config['recall_threshold']:
                candidates.append(CandidateBlock(block=block, score=score))
        
        # 按分数排序
        candidates.sort(key=lambda x: x.score, reverse=True)
        return candidates
    
    def _calculate_candidate_score(self, block: ContentBlock) -> float:
        """
        计算候选分数（优化版）
        
        评分公式：
        score = keyword_score×0.35 + structure_score×0.25 + grade_score×0.25 + threshold_score×0.15
        
        新增数值阈值信号，可以召回包含具体诊断/治疗标准的段落
        """
        content = block.content
        
        # 1. 关键词信号（权重0.35）
        keyword_score = sum(1 for kw in self.RECOMMENDATION_KEYWORDS if kw in content)
        keyword_score = min(keyword_score / 3, 1.0)  # 归一化
        
        # 2. 结构信号（权重0.25）
        structure_score = 0.0
        if block.block_type == "keypoint":
            structure_score = 0.8
        elif any(marker in ' '.join(block.heading_path) for marker in self.STRUCTURE_MARKERS):
            structure_score = 0.6
        elif any(marker in content for marker in self.STRUCTURE_MARKERS):
            structure_score = 0.4
        
        # 3. 等级标记信号（权重0.25）
        grade_score = 0.0
        for pattern in self._grade_patterns:
            if pattern.search(content):
                grade_score = 1.0
                break
        
        # 4. 数值阈值信号（新增，权重0.15）- 召回包含具体标准的段落
        threshold_score = 0.0
        threshold_matches = sum(1 for p in self._threshold_patterns if p.search(content))
        if threshold_matches >= 2:
            threshold_score = 1.0  # 多个数值阈值
        elif threshold_matches == 1:
            threshold_score = 0.6  # 单个数值阈值
        
        return keyword_score * 0.35 + structure_score * 0.25 + grade_score * 0.25 + threshold_score * 0.15
    
    def _calculate_dynamic_batch_size(self, candidates: List[CandidateBlock]) -> int:
        """
        根据候选块总字符数动态计算批次大小
        
        原则：内容越长，批次越小，避免LLM超时或输出截断
        """
        if not self.config.get('enable_dynamic_batch', True):
            return self.config.get('base_batch_size', 2)
        
        total_chars = sum(len(c.block.content) for c in candidates)
        avg_chars = total_chars / len(candidates) if candidates else 0
        
        # 根据平均字符数决定批次大小（更保守的策略）
        if avg_chars < BATCH_CHAR_THRESHOLDS['small']:
            batch_size = 3  # 短内容：最多3个一批
        elif avg_chars < BATCH_CHAR_THRESHOLDS['medium']:
            batch_size = 2  # 中等内容：最多2个一批
        else:
            batch_size = 1  # 长内容：单独处理
        
        logger.info(f"动态批次大小: {batch_size} (平均字符数: {avg_chars:.0f})")
        return batch_size
    
    def _llm_extract(self, candidates: List[CandidateBlock], 
                     doc: NormalizedDocument) -> List[ExtractedRecommendation]:
        """使用LLM进行结构化抽取（优化版）"""
        client = _create_llm_client(self.model_name)
        if not client:
            logger.error("无法创建LLM客户端，回退到规则抽取")
            return self._rule_extract(candidates, doc)
        
        recommendations = []
        
        # 动态计算批次大小
        batch_size = self._calculate_dynamic_batch_size(candidates)
        logger.info(f"使用批次大小: {batch_size}")
        
        max_tokens = self.config.get('max_tokens', 8192)
        
        # 按批次处理
        batch_num = 0
        for i in range(0, len(candidates), batch_size):
            batch = candidates[i:i + batch_size]
            batch_num += 1
            
            # 检查当前批次字符数，必要时进一步拆分
            batch_chars = sum(len(c.block.content) for c in batch)
            if batch_chars > 3000 and len(batch) > 1:
                # 如果单批次内容过长，拆分处理
                logger.info(f"批次 {batch_num} 内容过长({batch_chars}字符)，拆分处理")
                for single_candidate in batch:
                    single_recs = self._extract_single_batch(
                        [single_candidate], doc, client, max_tokens, batch_num
                    )
                    recommendations.extend(single_recs)
            else:
                batch_recs = self._extract_single_batch(
                    batch, doc, client, max_tokens, batch_num
                )
                recommendations.extend(batch_recs)
        
        return recommendations
    
    def _extract_single_batch(self, 
                              batch: List[CandidateBlock],
                              doc: NormalizedDocument,
                              client,
                              max_tokens: int,
                              batch_num: int) -> List[ExtractedRecommendation]:
        """处理单个批次的抽取"""
        prompt = self._build_extraction_prompt(batch, doc)
        
        try:
            response = client.simple_chat(
                message=prompt,
                temperature=0.1,
                max_tokens=max_tokens
            )
            
            if response:
                batch_recs = self._parse_llm_response(response, batch)
                logger.info(f"批次 {batch_num}: 抽取 {len(batch_recs)} 条")
                return batch_recs
            else:
                logger.warning(f"批次 {batch_num}: LLM返回空响应")
                return self._rule_extract(batch, doc)
                
        except Exception as e:
            logger.warning(f"批次 {batch_num} LLM抽取失败: {e}，使用规则抽取")
            return self._rule_extract(batch, doc)
    
    def _build_extraction_prompt(self, candidates: List[CandidateBlock], 
                                  doc: NormalizedDocument) -> str:
        """
        构建抽取提示词（场景化版本）
        
        核心设计：
        1. scenario: 推荐场景描述，用于向量检索匹配用户问题
        2. rec_text: 具体的推荐建议/治疗措施
        3. 如果一条原文包含多个场景，需要拆分成多条记录
        """
        content_parts = []
        for idx, candidate in enumerate(candidates, 1):
            block = candidate.block
            heading_path = " > ".join(block.heading_path) if block.heading_path else "无"
            content_parts.append(f"### 内容块 {idx}\n章节：{heading_path}\n{block.content}\n")
        
        prompt = f"""你是医学指南信息抽取专家。请从以下医学指南内容中抽取诊疗推荐意见，输出JSON数组。

## 文档来源
{doc.doc_name}

## 待抽取内容
{chr(10).join(content_parts)}

## 核心抽取规则（必须严格遵守）

### 1. scenario（推荐场景）⭐最重要

scenario是用于检索匹配的场景描述，回答"这条推荐适用于什么情况/什么问题"。

**格式要求**：
- 结构："[人群/疾病状态] + [具体问题/需求]"
- 长度：15-50字
- **禁止包含具体数值**（数值放在rec_text中）

**好的示例** ✓：
- "65岁以上高血压患者的血压控制目标"
- "高血压合并糖尿病患者的降压药物选择"
- "家庭血压监测的测量时机和方法"
- "妊娠期高血压的诊断标准"
- "难治性高血压的定义和识别"

**差的示例** ✗（不要这样写）：
- "血压<130/80mmHg" ← 缺少人群，且包含数值
- "建议使用ACEI" ← 这是具体建议，不是场景
- "高血压" ← 太笼统，缺少具体问题
- "推荐" ← 无意义

### 2. rec_text（具体推荐）

rec_text是具体的、可执行的诊疗建议。

**格式要求**：
- 包含具体数值、药物名称、操作方法
- 长度：30-150字
- 必须是可执行的建议

**好的示例** ✓：
- "建议血压控制目标<130/80mmHg（I,A）"
- "首选ACEI或ARB类药物，如培哚普利4mg/日或缬沙坦80mg/日"
- "每日早晚各测量1次，每次测量2-3遍，取平均值"

**差的示例** ✗：
- "需要控制血压" ← 没有具体目标值
- "建议用药" ← 没有具体药物
- "定期随访" ← 没有具体频率

### 3. 多场景拆分原则

如果一段原文包含多个独立的推荐场景，必须拆分：

**原文**："高血压合并房颤患者，血压应控制在<130/80mmHg，同时推荐使用ARB类药物，如缬沙坦"

**正确拆分**：
```json
[
  {{"scenario": "高血压合并房颤的血压控制目标", "rec_text": "血压应控制在<130/80mmHg", "topic": "治疗目标", ...}},
  {{"scenario": "高血压合并房颤的用药选择", "rec_text": "推荐使用ARB类药物，如缬沙坦", "topic": "用药", ...}}
]
```

### 4. 排除原则（以下内容不抽取）

- 纯定义描述（如"高血压是指..."）
- 纯流行病学数据（如"患病率约27%"）
- 章节标题、目录条目
- 不含具体建议的背景描述

## 输出格式
```json
[
  {{
    "scenario": "推荐场景描述（不含数值，如：老年高血压患者的血压控制目标）",
    "rec_text": "具体推荐建议（含数值，如：建议血压控制目标<130/80mmHg）",
    "topic": "筛查/诊断/分层/治疗目标/用药/随访/转诊/禁忌/生活方式/其他",
    "applicability": {{
      "population": "适用人群",
      "conditions": ["合并症/特殊情况"],
      "thresholds": ["数值阈值，如<130/80mmHg"],
      "exclusions": ["排除条件"]
    }},
    "strength": "I/IIa/IIb/III或null",
    "evidence_level": "A/B/C或null",
    "source_block_index": 1
  }}
]
```

## 注意
- 只输出JSON数组，不要输出任何其他内容
- 如果内容块中没有符合要求的推荐意见，输出空数组 []
- 确保JSON格式正确"""
        return prompt
    
    def _parse_llm_response(self, response: str, 
                            candidates: List[CandidateBlock]) -> List[ExtractedRecommendation]:
        """解析LLM响应（场景化版本）"""
        recommendations = []
        
        # 使用健壮的JSON解析
        data = _parse_json_robust(response)
        
        if data is None:
            logger.warning("JSON解析完全失败，回退到规则抽取")
            return self._rule_extract(candidates, None)
        
        if not isinstance(data, list):
            logger.warning("解析结果不是列表")
            return self._rule_extract(candidates, None)
        
        for item in data:
            try:
                # 获取来源块
                source_idx = item.get('source_block_index', 1) - 1
                if 0 <= source_idx < len(candidates):
                    source_block = candidates[source_idx].block
                else:
                    source_block = candidates[0].block
                
                # 解析适用条件
                app_data = item.get('applicability', {}) or {}
                applicability = Applicability(
                    population=app_data.get('population'),
                    conditions=app_data.get('conditions', []) or [],
                    thresholds=app_data.get('thresholds', []) or [],
                    exclusions=app_data.get('exclusions', []) or []
                )
                
                # 验证topic
                topic = item.get('topic', '其他')
                if topic not in self.TOPIC_KEYWORDS_MAP and topic != '其他':
                    topic = self._infer_topic(item.get('rec_text', ''))
                
                # 获取 scenario（推荐场景）
                scenario = item.get('scenario', '').strip()
                if not scenario:
                    # 如果LLM没有返回scenario，自动生成
                    scenario = self._generate_scenario(item, source_block)
                
                # 获取 rec_text（具体推荐）
                rec_text = item.get('rec_text', '').strip()
                if not rec_text:
                    continue
                
                # 获取 supporting_context（所在段落完整内容）
                supporting_context = self._generate_default_context(rec_text, source_block)
                
                recommendations.append(ExtractedRecommendation(
                    scenario=scenario,
                    rec_text=rec_text,
                    topic=topic,
                    applicability=applicability,
                    strength=item.get('strength'),
                    evidence_level=item.get('evidence_level'),
                    supporting_context=supporting_context,
                    source_block_id=source_block.block_id,
                    heading_path=source_block.heading_path
                ))
            except Exception as e:
                logger.debug(f"解析单条推荐失败: {e}")
                continue
        
        return recommendations
    
    def _generate_scenario(self, item: Dict, source_block: ContentBlock) -> str:
        """
        当LLM未返回scenario时，自动生成推荐场景描述
        
        生成逻辑：
        1. 从 applicability.population 生成
        2. 结合 topic 生成
        3. 从章节路径生成
        """
        app_data = item.get('applicability', {}) or {}
        topic = item.get('topic', '其他')
        rec_text = item.get('rec_text', '')
        
        # 优先从 population 生成
        population = app_data.get('population', '')
        if population:
            # 根据 topic 添加具体问题描述
            topic_suffix_map = {
                '筛查': '的筛查建议',
                '诊断': '的诊断标准',
                '分层': '的风险分层',
                '治疗目标': '的治疗目标',
                '用药': '的用药选择',
                '随访': '的随访管理',
                '转诊': '的转诊指征',
                '禁忌': '的禁忌事项',
                '生活方式': '的生活方式干预',
            }
            suffix = topic_suffix_map.get(topic, '的诊疗建议')
            return f"{population}{suffix}"
        
        # 从章节路径生成
        if source_block.heading_path:
            path = source_block.heading_path[-1] if source_block.heading_path else ""
            if path:
                return path
        
        # 兜底：从 rec_text 前20字符生成
        if rec_text:
            return rec_text[:30] + "..." if len(rec_text) > 30 else rec_text
        
        return "诊疗建议"
    
    def _generate_default_context(self, rec_text: str, source_block: ContentBlock) -> str:
        """
        当LLM未提供supporting_context时，使用推荐意见所在段落的完整内容
        
        逻辑：
        1. supporting_context = 推荐意见所在内容块的完整文本
        2. 如果内容块文本和 rec_text 完全相同，返回空（避免重复）
        3. 控制长度，最多500字符
        """
        content = source_block.content.strip()
        
        # 规范化比较（去除空白差异）
        normalized_rec = re.sub(r'\s+', '', rec_text)
        normalized_content = re.sub(r'\s+', '', content)
        
        # 如果内容块和推荐意见基本相同，不重复存储
        if normalized_content == normalized_rec:
            return ""
        
        # 如果推荐意见已经包含了大部分内容块内容，也不重复
        if len(normalized_rec) > 0.8 * len(normalized_content):
            return ""
        
        # 返回内容块的完整文本，限制长度
        if len(content) > 500:
            return content[:500] + "..."
        
        return content
    
    def _rule_extract(self, candidates: List[CandidateBlock], 
                      doc: NormalizedDocument) -> List[ExtractedRecommendation]:
        """规则抽取（场景化版本）"""
        recommendations = []
        
        for candidate in candidates:
            block = candidate.block
            content = block.content
            
            # 按句子分割，但保留更多上下文
            sentences = re.split(r'(?<=[。；])\s*', content)
            
            for i, sentence in enumerate(sentences):
                sentence = sentence.strip()
                if not sentence or len(sentence) < 10:
                    continue
                
                # 检查是否包含推荐关键词
                if not any(kw in sentence for kw in self.RECOMMENDATION_KEYWORDS):
                    continue
                
                # 尝试合并上下文：如果当前句子较短，尝试合并前一句
                rec_text = sentence
                if len(sentence) < 40 and i > 0:
                    prev_sentence = sentences[i-1].strip()
                    if prev_sentence and len(prev_sentence) < 100:
                        rec_text = f"{prev_sentence}。{sentence}"
                
                # 推断topic
                topic = self._infer_topic(rec_text)
                
                # 提取证据等级
                strength, evidence_level = self._extract_grade(rec_text)
                
                # 尝试提取适用条件
                applicability = self._extract_applicability_by_rule(rec_text, content)
                
                # 生成 scenario（推荐场景）
                scenario = self._generate_scenario_by_rule(rec_text, topic, applicability, block)
                
                # 生成 supporting_context（所在段落完整内容）
                supporting_context = self._generate_default_context(sentence, block)
                
                recommendations.append(ExtractedRecommendation(
                    scenario=scenario,
                    rec_text=rec_text,
                    topic=topic,
                    applicability=applicability,
                    strength=strength,
                    evidence_level=evidence_level,
                    supporting_context=supporting_context,
                    source_block_id=block.block_id,
                    heading_path=block.heading_path
                ))
        
        return recommendations
    
    def _generate_scenario_by_rule(self, rec_text: str, topic: str, 
                                    applicability: Applicability, 
                                    source_block: ContentBlock) -> str:
        """
        规则抽取时生成推荐场景描述
        
        生成逻辑：
        1. 从 applicability.population 生成
        2. 结合 topic 生成
        3. 从章节路径生成
        4. 从 rec_text 前缀生成
        """
        # 根据 topic 生成后缀
        topic_suffix_map = {
            '筛查': '的筛查建议',
            '诊断': '的诊断标准',
            '分层': '的风险分层',
            '治疗目标': '的治疗目标',
            '用药': '的用药选择',
            '随访': '的随访管理',
            '转诊': '的转诊指征',
            '禁忌': '的禁忌事项',
            '生活方式': '的生活方式干预',
        }
        suffix = topic_suffix_map.get(topic, '的诊疗建议')
        
        # 优先从 population 生成
        if applicability.population:
            return f"{applicability.population}{suffix}"
        
        # 从章节路径生成
        if source_block.heading_path:
            path = source_block.heading_path[-1] if source_block.heading_path else ""
            if path and len(path) < 50:
                return path
        
        # 从 rec_text 提取人群信息
        population_match = re.search(
            r'(高血压患者|糖尿病患者|老年人|老年患者|儿童|孕妇|成人|一般人群|高危人群|'
            r'合并[^，。；]+患者|[^，。；]*患者)',
            rec_text
        )
        if population_match:
            return f"{population_match.group(1)}{suffix}"
        
        # 兜底：使用 rec_text 前30字符
        return rec_text[:30] + "..." if len(rec_text) > 30 else rec_text
    
    def _extract_applicability_by_rule(self, rec_text: str, full_content: str) -> Applicability:
        """
        规则抽取适用条件
        """
        applicability = Applicability()
        
        # 提取人群关键词
        population_patterns = [
            r'(高血压患者|糖尿病患者|老年人|儿童|青少年|孕妇|成人|一般人群|高危人群)',
            r'(合并[^，。；]+的患者)',
            r'(年龄[><=≥≤]\s*\d+岁)',
        ]
        for pattern in population_patterns:
            match = re.search(pattern, rec_text)
            if match:
                applicability.population = match.group(1)
                break
        
        # 提取数值阈值
        threshold_pattern = r'([血压|血糖|BMI|年龄|心率|LDL|HDL|收缩压|舒张压][^，。；]*[><=≥≤]\s*\d+[^，。；]*)'
        thresholds = re.findall(threshold_pattern, rec_text + full_content[:200])
        if thresholds:
            applicability.thresholds = list(set(thresholds[:3]))  # 最多3个
        
        # 提取条件
        condition_patterns = [
            r'合并([^，。；]+)',
            r'伴有([^，。；]+)',
            r'存在([^，。；]+)',
        ]
        conditions = []
        for pattern in condition_patterns:
            matches = re.findall(pattern, rec_text)
            conditions.extend(matches)
        if conditions:
            applicability.conditions = list(set(conditions[:3]))
        
        return applicability
    
    def _infer_topic(self, text: str) -> str:
        """推断topic分类"""
        for topic, keywords in self.TOPIC_KEYWORDS_MAP.items():
            if any(kw in text for kw in keywords):
                return topic
        return "其他"
    
    def _extract_grade(self, text: str) -> Tuple[Optional[str], Optional[str]]:
        """提取证据等级"""
        strength = None
        evidence_level = None
        
        # 匹配 (I,A) 或 (Ⅰ,A) 格式
        match = re.search(r'\(([IⅠⅡ]+[ab]?),\s*([ABC])\)', text)
        if match:
            strength = match.group(1)
            evidence_level = match.group(2)
        else:
            # 匹配 I类 或 Ⅰ类 格式
            match = re.search(r'([IⅠⅡ]+[ab]?)类', text)
            if match:
                strength = match.group(1)
            
            # 单独匹配证据等级
            match = re.search(r'证据等级\s*([ABC])', text)
            if match:
                evidence_level = match.group(1)
        
        return strength, evidence_level
    
    def _deduplicate(self, recommendations: List[ExtractedRecommendation]) -> List[ExtractedRecommendation]:
        """
        增强版去重，处理包含关系和语义重复
        
        策略：
        1. 按长度降序排序（优先保留更完整的版本）
        2. 基于全文去重（完全相同）
        3. 基于包含关系去重（短文本被长文本包含则去除短的）
        4. 基于前缀相似去重（前缀高度相似则认为重复）
        """
        if not recommendations:
            return []
        
        # 1. 按长度降序排序（优先保留更完整的）
        sorted_recs = sorted(recommendations, key=lambda r: len(r.rec_text), reverse=True)
        
        unique = []
        normalized_texts = []  # 存储规范化后的文本，用于包含关系检查
        
        for rec in sorted_recs:
            # 规范化文本（去除空白和常见标点差异）
            normalized = re.sub(r'[\s，。；：、""''【】（）\(\)]+', '', rec.rec_text)
            
            # 检查是否与已有推荐重复
            is_duplicate = False
            
            for existing_norm in normalized_texts:
                # 检查1：完全相同
                if normalized == existing_norm:
                    is_duplicate = True
                    logger.debug(f"去重（完全相同）: {rec.rec_text[:50]}...")
                    break
                
                # 检查2：包含关系（当前文本被已有文本包含）
                if normalized in existing_norm:
                    is_duplicate = True
                    logger.debug(f"去重（被包含）: {rec.rec_text[:50]}...")
                    break
                
                # 检查3：前缀高度相似（处理略有差异但实质相同的情况）
                # 只对较长的文本进行此检查
                if len(normalized) > 40 and len(existing_norm) > 40:
                    # 计算较短文本的长度作为比较基准
                    compare_len = min(len(normalized), len(existing_norm)) - 10
                    if compare_len > 30:
                        # 前缀匹配
                        if normalized[:compare_len] == existing_norm[:compare_len]:
                            is_duplicate = True
                            logger.debug(f"去重（前缀相似）: {rec.rec_text[:50]}...")
                            break
            
            if not is_duplicate:
                unique.append(rec)
                normalized_texts.append(normalized)
        
        logger.info(f"去重结果: {len(recommendations)} -> {len(unique)} 条")
        return unique
