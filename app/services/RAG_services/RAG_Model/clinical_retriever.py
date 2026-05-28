#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
临床版检索器（精简版）

流程：LLM 查询理解 -> 查询改写 -> 混合检索 -> BGE Reranker 精排 -> 截断返回

配置位置（本文件内，仅两个召回相关参数）：
- 召回总数限制：RECALL_TOP_K（向向量库请求的条数，召回结果全部送入 Reranker）
- 召回相似度限制：SCORE_THRESHOLD（>0 时过滤 score 低于该值的结果，0 表示不过滤）
- 混合检索权重：CLINICAL_DENSE_WEIGHT / CLINICAL_SPARSE_WEIGHT
- 最终返回条数：用户传 top_k 或 DEFAULT_RETURN_K
"""
import json
import logging
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from sqlalchemy.orm import Session
from app.utils.llm_config import create_llm_client_from_settings, get_default_llm_model_name

logger = logging.getLogger(__name__)


# ============================================================
# LLM 客户端配置（用于患者特征提取和查询改写）
# ============================================================

DEFAULT_QUERY_MODEL = get_default_llm_model_name()


def _create_llm_client(model_name: Optional[str] = None):
    """创建LLM客户端"""
    try:
        return create_llm_client_from_settings(
            model_name=model_name or DEFAULT_QUERY_MODEL,
            timeout=30,  # 查询理解需要快速响应
        )
    except Exception as e:
        logger.error(f"创建LLM客户端失败: {e}")
        return None


# ============================================================
# 数据类定义
# ============================================================

@dataclass
class ClinicalRetrievalResult:
    """临床检索结果"""
    rec_id: str
    scenario: str                     # 推荐场景（用于匹配用户问题）
    rec_text: str                     # 具体推荐建议
    topic: str
    applicability: Dict[str, Any]
    strength: Optional[str]
    evidence_level: Optional[str]
    guideline_title: str
    guideline_id: str
    score: float
    final_score: float = 0.0          # 重排序后的最终分数
    supporting_context: Optional[str] = None
    heading_path: Optional[str] = None
    match_reason: str = ""            # 匹配原因说明
    retrieval_score: float = 0.0      # 原始检索分数（混合检索后）
    rerank_score: float = 0.0         # Reranker 分数（精排后）


# ============================================================
# LLM 查询理解器（替代规则）
# ============================================================

class LLMQueryUnderstanding:
    """
    使用 LLM 进行查询理解
    
    功能：
    1. 患者特征提取（年龄、合并症、血压值等）
    2. 问题类型识别（诊断/治疗目标/用药/随访等）
    3. 检索关键词扩展（中文同义词，不引入英文）
    """
    
    # 用于 LLM 提取的提示词
    QUERY_UNDERSTANDING_PROMPT = """你是一个医学问题分析专家。请分析以下临床问题，提取关键信息。

## 临床问题
{query}

## 提取要求
请从问题中提取以下信息，以JSON格式输出：

1. **patient_features** (患者特征)：
   - age: 年龄数值（如65），无法确定则为null
   - age_group: 年龄段，从以下选项选择：高龄老年(≥80岁)/老年(65-79岁)/中青年(<65岁)/null
   - gender: 性别（男/女/null）
   - conditions: 合并症列表（如["糖尿病", "肾病"]），注意排除"无xxx"等否定表述
   - blood_pressure: 血压值对象（如{{"systolic": 150, "diastolic": 90}}），无则为null

2. **query_topic** (问题类型)：从以下选项选择一个最匹配的
   - 筛查：关于疾病筛查、高危人群识别
   - 诊断：关于诊断标准、如何确诊
   - 分层：关于风险分层、疾病分级
   - 治疗目标：关于血压目标、控制目标、达标值
   - 用药：关于药物选择、用什么药、剂量、联合用药
   - 随访：关于复查频率、监测、多久查一次
   - 转诊：关于何时转诊、住院指征
   - 禁忌：关于禁忌症、不能用什么药
   - 生活方式：关于饮食、运动、戒烟限酒
   - 其他：不属于以上类别

3. **search_keywords** (检索关键词)：
   - 提取3-5个核心中文关键词，用于检索指南
   - 只输出中文，不要英文
   - 包含：疾病名称、人群特征、诊疗环节等

## 输出格式（严格JSON）
```json
{{
  "patient_features": {{
    "age": 65,
    "age_group": "老年",
    "gender": null,
    "conditions": ["糖尿病"],
    "blood_pressure": null
  }},
  "query_topic": "治疗目标",
  "search_keywords": ["高血压", "糖尿病", "老年", "血压控制目标"]
}}
```

注意：
- 只输出JSON，不要其他内容
- 如果信息无法从问题中提取，对应字段填null或空数组
- "无糖尿病"、"不伴肾病"等否定表述，不应加入conditions"""
    
    def __init__(self, llm_client=None, model_name: str = None):
        """
        初始化
        
        Args:
            llm_client: 预创建的LLM客户端（可选）
            model_name: 模型名称（可选）
        """
        self._llm_client = llm_client
        self._model_name = model_name
        self._cache = {}  # 简单缓存，避免重复调用
    
    def _get_client(self):
        """获取或创建LLM客户端"""
        if self._llm_client is None:
            self._llm_client = _create_llm_client(self._model_name)
        return self._llm_client
    
    def understand_query(self, query: str) -> Dict[str, Any]:
        """
        使用LLM理解查询，提取患者特征和问题类型
        
        Args:
            query: 用户原始查询
        
        Returns:
            {
                "patient_features": {...},
                "query_topic": "...",
                "search_keywords": [...]
            }
        """
        # 检查缓存
        cache_key = query.strip()
        if cache_key in self._cache:
            logger.debug(f"使用缓存的查询理解结果")
            return self._cache[cache_key]
        
        client = self._get_client()
        if client is None:
            logger.warning("LLM客户端不可用，降级到规则提取")
            return self._fallback_rule_extract(query)
        
        prompt = self.QUERY_UNDERSTANDING_PROMPT.format(query=query)
        
        try:
            response = client.simple_chat(
                message=prompt,
                temperature=0.1,  # 低温度保证稳定性
                max_tokens=1024
            )
            
            if not response:
                logger.warning("LLM返回空响应，降级到规则提取")
                return self._fallback_rule_extract(query)
            
            # 解析JSON
            result = self._parse_response(response)
            
            # 缓存结果
            self._cache[cache_key] = result
            
            logger.info(f"LLM查询理解完成: topic={result.get('query_topic')}, "
                       f"conditions={result.get('patient_features', {}).get('conditions', [])}")
            
            return result
            
        except Exception as e:
            logger.warning(f"LLM查询理解失败: {e}，降级到规则提取")
            return self._fallback_rule_extract(query)
    
    def _parse_response(self, response: str) -> Dict[str, Any]:
        """解析LLM响应"""
        # 提取JSON部分
        json_match = re.search(r'\{[\s\S]*\}', response)
        if json_match:
            try:
                result = json.loads(json_match.group())
                # 验证必要字段
                if 'patient_features' not in result:
                    result['patient_features'] = {}
                if 'query_topic' not in result:
                    result['query_topic'] = None
                if 'search_keywords' not in result:
                    result['search_keywords'] = []
                return result
            except json.JSONDecodeError as e:
                logger.warning(f"JSON解析失败: {e}")
        
        # 解析失败，返回空结构
        return {
            "patient_features": {},
            "query_topic": None,
            "search_keywords": []
        }
    
    def _fallback_rule_extract(self, query: str) -> Dict[str, Any]:
        """降级到规则提取（与原 extract_patient_features 兼容）"""
        features = _extract_patient_features_rule(query)
        
        # 简单的关键词提取
        keywords = []
        keyword_list = ["高血压", "糖尿病", "肾病", "心衰", "房颤", "冠心病", 
                       "老年", "血压", "用药", "目标", "监测", "筛查"]
        for kw in keyword_list:
            if kw in query:
                keywords.append(kw)
        
        return {
            "patient_features": features,
            "query_topic": features.get("query_topic"),
            "search_keywords": keywords[:5]
        }
    
    def build_rewritten_query(self, query: str, understanding: Dict[str, Any]) -> str:
        """
        基于LLM理解结果构建改写后的查询
        
        Args:
            query: 原始查询
            understanding: LLM理解结果
        
        Returns:
            改写后的查询（用于向量检索）
        """
        keywords = understanding.get("search_keywords", [])
        
        if not keywords:
            return query
        
        # 过滤掉已在query中的关键词，避免重复
        new_keywords = [kw for kw in keywords if kw not in query]
        
        if new_keywords:
            # 最多添加3个关键词
            rewritten = f"{query} {' '.join(new_keywords[:3])}"
            logger.debug(f"查询改写: '{query}' -> '{rewritten}'")
            return rewritten
        
        return query


# ============================================================
# 查询改写器（保留规则版本作为降级方案）
# ============================================================

class QueryRewriter:
    """
    临床查询改写器（规则版本，作为LLM的降级方案）
    
    功能：
    1. 同义词扩展：将口语化词汇扩展为专业术语
    2. 患者特征补齐：将患者信息融入查询
    3. 诊疗环节识别：识别问题类型并补充关键词
    """
    
    # 同义词映射（仅中文，移除英文避免噪声）
    # 注意：合并症（糖尿病、肾病等）不应扩展同义词，因为它们是患者特征用于加权，
    # 而不是核心查询词。例如"高血压合并糖尿病患者的血压目标"中，
    # "糖尿病"是患者特征，核心查询是"血压目标"，不应扩展为"血糖异常"
    SYNONYM_MAP = {
        "血压高": ["高血压", "血压升高"],
        "高血压": ["血压升高"],
        # "糖尿病" 不扩展，避免污染检索（如把"血压目标"变成"血糖目标"）
        "高血脂": ["血脂异常"],  # 移除"高脂血症"避免过度扩展
        "心衰": ["心力衰竭"],  # 简化
        "肾病": ["慢性肾脏病"],  # 简化，不扩展"肾功能不全"
        "老年": ["老年人"],  # 简化
        "高龄": ["高龄老年"],  # 简化
        "房颤": ["心房颤动"],
        "冠心病": ["冠状动脉粥样硬化性心脏病"],
        "脑梗": ["脑梗死", "缺血性卒中"],
        "动态血压": ["24小时血压监测"],
        "家庭血压": ["家庭血压监测"],
    }
    
    # 诊疗环节关键词
    TOPIC_KEYWORDS = {
        "治疗目标": ["目标值", "控制目标", "靶目标", "降到多少", "控制到", "达标"],
        "用药": ["吃什么药", "首选药物", "降压药", "联合用药", "药物选择", "剂量"],
        "诊断": ["怎么诊断", "诊断标准", "如何确诊", "判断标准", "正常值"],
        "随访": ["多久复查", "随访频率", "监测", "复诊", "多长时间"],
        "筛查": ["筛查", "检查", "评估", "排查", "哪些检查"],
        "生活方式": ["饮食", "运动", "生活方式", "非药物", "戒烟", "限盐"],
    }
    
    def rewrite(self, query: str, patient_info: Optional[Dict] = None) -> str:
        """
        改写查询（规则版本）
        
        Args:
            query: 原始查询
            patient_info: 患者信息
        
        Returns:
            改写后的查询
        """
        expanded_terms = []
        
        # 1. 补齐同义词（最多补2个，仅中文）
        for term, synonyms in self.SYNONYM_MAP.items():
            if term in query:
                expanded_terms.extend(synonyms[:2])
        
        # 2. 补齐患者特征
        if patient_info:
            if patient_info.get('age_group'):
                age_group = patient_info['age_group']
                if age_group not in query:
                    expanded_terms.append(age_group)
            
            for condition in patient_info.get('conditions', []):
                if condition not in query:
                    expanded_terms.append(condition)
        
        # 3. 识别诊疗环节并补齐关键词
        for topic, keywords in self.TOPIC_KEYWORDS.items():
            if any(kw in query for kw in keywords):
                expanded_terms.append(topic)
                break
        
        # 4. 组合改写后的查询
        if expanded_terms:
            unique_terms = list(dict.fromkeys(expanded_terms))
            rewritten = f"{query} {' '.join(unique_terms[:3])}"  # 最多补3个词
        else:
            rewritten = query
        
        logger.debug(f"规则查询改写: '{query}' -> '{rewritten}'")
        return rewritten
    
    def get_detected_topic(self, query: str) -> Optional[str]:
        """识别查询的诊疗环节"""
        for topic, keywords in self.TOPIC_KEYWORDS.items():
            if any(kw in query for kw in keywords):
                return topic
        return None


# ============================================================
# 临床检索器（主类）
# ============================================================

class ClinicalRetriever:
    """
    临床版检索器（精简版）：查询理解 -> 查询改写 -> 混合检索 -> BGE Reranker -> 截断返回
    """
    
    COLLECTION_NAME = "recommendation_Guideline"
    
    # ---------- 1. 召回总数限制（在这里调整） ----------
    # 向向量库请求的条数，召回到的结果（经相似度过滤后）全部送入 Reranker 精排
    RECALL_TOP_K = 40
    
    # ---------- 2. 召回相似度限制（在这里调整） ----------
    # 0：不过滤；>0 时过滤掉 score < 该值的结果（建议 0.2~0.4 先小范围试）
    SCORE_THRESHOLD = 0.3
    
    # 最终返回条数（用户未传 top_k 时使用）
    DEFAULT_RETURN_K = 15
    
    # ---------- 混合检索权重（向量 vs 稀疏占比） ----------
    CLINICAL_DENSE_WEIGHT = 0.99
    CLINICAL_SPARSE_WEIGHT = 0.01
    
    def __init__(
        self,
        vector_store=None,
        retriever=None,
        config=None,
        use_llm_query_understanding: bool = True,
        reranker=None,
        disable_rerank: bool = False
    ):
        self.vector_store = vector_store
        self.retriever = retriever
        self.use_llm_query_understanding = use_llm_query_understanding
        self.reranker = reranker
        self.disable_rerank = disable_rerank
        self.config = config
        self.query_rewriter = QueryRewriter()
        self._llm_query_understanding: Optional[LLMQueryUnderstanding] = None
        logger.info(
            f"临床检索器: dense={self.CLINICAL_DENSE_WEIGHT}, sparse={self.CLINICAL_SPARSE_WEIGHT}, "
            f"rerank={'on' if reranker and not disable_rerank else 'off'}"
        )
    
    def _get_llm_query_understanding(self) -> LLMQueryUnderstanding:
        """获取 LLM 查询理解器（惰性初始化）"""
        if self._llm_query_understanding is None:
            self._llm_query_understanding = LLMQueryUnderstanding()
        return self._llm_query_understanding
    
    def retrieve(
        self,
        query: str,
        patient_info: Optional[Dict] = None,
        topic_filter: Optional[List[str]] = None,
        top_k: int = None,
        score_threshold: float = None,
        db: Optional[Session] = None,
        use_llm: bool = None,
        disable_rerank: bool = None
    ) -> List[ClinicalRetrievalResult]:
        """
        临床检索主流程：查询理解 -> 查询改写 -> 混合检索 -> BGE Reranker -> 截断返回。
        """
        t_total_start = time.perf_counter()
        return_k = top_k if top_k is not None else self.DEFAULT_RETURN_K
        recall_limit = self.RECALL_TOP_K  # 召回总数限制
        if score_threshold is None:
            score_threshold = self.SCORE_THRESHOLD
        if use_llm is None:
            use_llm = self.use_llm_query_understanding
        if disable_rerank is None:
            disable_rerank = self.disable_rerank
        
        logger.info(
            f"临床检索: 召回总数限制={recall_limit}, 召回相似度限制={score_threshold}, "
            f"最终返回={return_k}, rerank={not disable_rerank}"
        )
        
        # 1. 查询理解
        t0 = time.perf_counter()
        search_keywords = []
        if not patient_info:
            if use_llm:
                try:
                    llm_understanding = self._get_llm_query_understanding()
                    understanding_result = llm_understanding.understand_query(query)
                    patient_features = understanding_result.get("patient_features", {})
                    patient_info = {
                        "age": patient_features.get("age"),
                        "age_group": patient_features.get("age_group"),
                        "gender": patient_features.get("gender"),
                        "conditions": patient_features.get("conditions", []),
                        "blood_pressure": patient_features.get("blood_pressure"),
                        "query_topic": understanding_result.get("query_topic")
                    }
                    search_keywords = understanding_result.get("search_keywords", [])
                except Exception as e:
                    logger.warning(f"LLM查询理解失败: {e}，降级规则")
                    patient_info = _extract_patient_features_rule(query)
            else:
                patient_info = _extract_patient_features_rule(query)
        logger.info(f"[耗时] 查询理解: {time.perf_counter() - t0:.3f}s")
        
        # 2. 查询改写
        t0 = time.perf_counter()
        if search_keywords:
            new_keywords = [kw for kw in search_keywords if kw not in query]
            rewritten_query = f"{query} {' '.join(new_keywords[:3])}" if new_keywords else query
        else:
            rewritten_query = self.query_rewriter.rewrite(query, patient_info)
        logger.info(f"[耗时] 查询改写: {time.perf_counter() - t0:.3f}s")
        
        # 3. 混合检索（召回总数=RECALL_TOP_K，召回相似度限制=score_threshold）
        where_filter = self._build_where_filter(topic_filter)
        t0 = time.perf_counter()
        raw_results = self._execute_hybrid_retrieval(
            query=rewritten_query,
            top_k=recall_limit,
            where_filter=where_filter,
            score_threshold=score_threshold
        )
        logger.info(
            f"[耗时] 混合检索: {time.perf_counter() - t0:.3f}s, "
            f"召回总数限制={recall_limit}, 经相似度过滤后={len(raw_results)} 条"
        )
        
        results = self._convert_results(raw_results)
        
        # 4. BGE Reranker：所有召回结果（经相似度过滤后）全部送入精排
        t_rerank_start = time.perf_counter()
        if self.reranker is not None and not disable_rerank and results:
            results = self._apply_reranker(results, rewritten_query)
        t_rerank_elapsed = time.perf_counter() - t_rerank_start
        if self.reranker is not None and not disable_rerank:
            logger.info(f"[耗时] Reranker 精排: {t_rerank_elapsed:.3f}s (参与精排候选数={len(results)})")
        else:
            logger.info(f"[耗时] Reranker: 未启用，跳过 (elapsed={t_rerank_elapsed:.3f}s)")
        
        final_results = results[:return_k]
        logger.info(f"[耗时] 临床检索总: {time.perf_counter() - t_total_start:.3f}s, 最终返回={len(final_results)}")
        return final_results
    
    def _apply_reranker(
        self,
        results: List[ClinicalRetrievalResult],
        query: str
    ) -> List[ClinicalRetrievalResult]:
        """
        使用 BGE Reranker 对结果进行精排
        
        Args:
            results: 检索结果列表
            query: 查询文本（改写后的）
        
        Returns:
            重排序后的结果列表
        """
        if not results or self.reranker is None:
            return results
        
        try:
            # 保留原始检索分数
            for r in results:
                if not hasattr(r, 'retrieval_score') or r.score > 0:
                    r.retrieval_score = r.final_score if r.final_score > 0 else r.score
            
            # 按原始分数排序（输入 reranker 前按检索分排序）
            results.sort(key=lambda x: float(getattr(x, 'retrieval_score', 0.0) or 0.0), reverse=True)
            
            # 构建 (query, passage) pairs
            pairs = []
            for r in results:
                passage = f"【推荐场景】{r.scenario}\n【具体建议】{r.rec_text}"
                if r.topic:
                    passage += f"\n【话题】{r.topic}"
                pairs.append((query, passage))
            
            # # 【调试】重排序调用方式：一次调用，输入为 N 对 (query, passage)
            # total_passage_chars = sum(len(p[1]) for p in pairs)
            # print(
            #     f"[Reranker] 一次调用: {len(pairs)} 对 (query, passage). "
            #     f"query 长度={len(query)} 字符, 内容={repr(query[:80])}{'...' if len(query) > 80 else ''}"
            # )
            # if pairs:
            #     first_passage = pairs[0][1]
            #     print(
            #         f"[Reranker] 所有 passage 总字符数={total_passage_chars}, "
            #         f"第一条 passage 长度={len(first_passage)}, 预览={repr(first_passage[:120])}{'...' if len(first_passage) > 120 else ''}"
            #     )
            
            # 所有召回结果全部送入 Reranker（临时取消 reranker 内部 top_k 截断）
            old_rerank_top_k = getattr(self.reranker, 'rerank_top_k', None)
            try:
                self.reranker.rerank_top_k = None  # 精排全部候选
                scores = self.reranker.compute_scores(pairs, normalize=True)
            finally:
                self.reranker.rerank_top_k = old_rerank_top_k
            
            # 更新分数
            for r, s in zip(results, scores):
                r.rerank_score = float(s)
                if s > float('-inf'):
                    r.final_score = float(s)
            
            # 按 rerank_score 排序，次级按原始检索分数
            results.sort(
                key=lambda x: (
                    float(getattr(x, 'rerank_score', float('-inf'))),
                    float(getattr(x, 'retrieval_score', 0.0) or 0.0),
                ),
                reverse=True,
            )
            
        except Exception as e:
            logger.warning(f"Reranker失败，保持原始排序: {e}", exc_info=True)
        
        return results
    
    def retrieve_simple(
        self,
        query: str,
        patient_info: Optional[Dict] = None,
        topic_filter: Optional[List[str]] = None,
        top_k: int = None,
        score_threshold: float = None,
        db: Optional[Session] = None
    ) -> List[ClinicalRetrievalResult]:
        """兼容旧接口，直接调用 retrieve。"""
        return self.retrieve(
            query=query,
            patient_info=patient_info,
            topic_filter=topic_filter,
            top_k=top_k,
            score_threshold=score_threshold,
            db=db
        )
    
    def _build_where_filter(self, topic_filter: Optional[List[str]]) -> Optional[Dict]:
        """构建Chroma where过滤条件"""
        if not topic_filter:
            return None
        
        if len(topic_filter) == 1:
            return {"topic": topic_filter[0]}
        return {"topic": {"$in": topic_filter}}
    
    def _execute_hybrid_retrieval(
        self,
        query: str,
        top_k: int,
        where_filter: Optional[Dict],
        score_threshold: float
    ) -> List[Dict[str, Any]]:
        """
        执行混合检索（临床版自定义实现）
        
        原因：HybridRetriever 使用 doi_doc_name_chunk_index 作为文档唯一ID
        但临床推荐意见没有 doi 和 chunk_index，会导致大量 ID 冲突被覆盖
        所以临床版使用自定义逻辑，使用 rec_id 作为唯一标识
        """
        if not self.vector_store:
            logger.error("向量库未初始化，无法执行检索")
            return []
        
        try:
            # 1. 执行纯向量检索（BGE）
            vector_results = self.vector_store.similarity_search_with_score(
                doc_type=self.COLLECTION_NAME,
                query=query,
                k=top_k,
                score_threshold=0.0,  # 不过滤
                where=where_filter
            )
            
            logger.info(f"向量检索返回 {len(vector_results)} 条结果")
            
            if not vector_results:
                return []
            
            # 2. 计算 SPLADE 稀疏分数（如果有 retriever 和 SPLADE 编码器）
            sparse_scores = {}  # {rec_id: splade_score}
            
            if self.retriever and hasattr(self.retriever, 'splade_encoder') and self.retriever.splade_encoder:
                try:
                    # 提取候选文档的 SPLADE 向量并计算分数
                    sparse_scores = self._calculate_splade_scores(query, vector_results)
                    logger.info(f"SPLADE 分数计算完成，有效分数 {len([s for s in sparse_scores.values() if s > 0])} 个")
                except Exception as e:
                    logger.warning(f"SPLADE 分数计算失败: {e}，仅使用向量检索分数")
            else:
                logger.debug("SPLADE 编码器不可用，仅使用向量检索分数")
            
            # 3. 合并分数（使用 rec_id 作为唯一标识）
            results = []
            for doc, vec_score in vector_results:
                metadata = doc.metadata.copy() if hasattr(doc, 'metadata') else {}
                metadata['sentence_text'] = doc.page_content if hasattr(doc, 'page_content') else ''
                
                rec_id = str(metadata.get('rec_id', ''))
                sparse_score = sparse_scores.get(rec_id, 0.0)
                
                # 加权融合
                combined_score = (
                    self.CLINICAL_DENSE_WEIGHT * vec_score +
                    self.CLINICAL_SPARSE_WEIGHT * sparse_score
                )
                
                # 转换为字典格式
                result = {
                    'metadata': metadata,
                    'score': combined_score,
                    'vec_score': vec_score,
                    'sparse_score': sparse_score,
                    'paragraph_text': metadata.get('sentence_text', ''),
                    # 保留原始字段便于后续处理
                    'rec_id': rec_id,
                    'scenario': metadata.get('scenario', ''),
                    'rec_text': metadata.get('rec_text', ''),
                    'topic': metadata.get('topic', ''),
                    'applicability': metadata.get('applicability', ''),
                    'strength': metadata.get('strength', ''),
                    'evidence_level': metadata.get('evidence_level', ''),
                    'doc_title': metadata.get('doc_title', ''),
                    'doc_id': metadata.get('doc_id', ''),
                    'supporting_context': metadata.get('supporting_context', ''),
                    'heading_path': metadata.get('heading_path', ''),
                }
                results.append(result)
            
            # 4. 按融合分数排序
            results.sort(key=lambda x: x['score'], reverse=True)
            
            # 5. 相似度阈值过滤（SCORE_THRESHOLD > 0 时生效）
            if score_threshold is not None and score_threshold > 0:
                before = len(results)
                results = [r for r in results if float(r.get('score', 0) or 0) >= score_threshold]
                logger.info(f"相似度阈值过滤: threshold={score_threshold}, {before} -> {len(results)} 条")
            
            logger.info(f"混合检索完成，返回 {len(results)} 条结果")
            return results
            
        except Exception as e:
            logger.error(f"混合检索失败: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return self._fallback_vector_search(query, top_k, where_filter)
    
    def _calculate_splade_scores(
        self,
        query: str,
        vector_results: List[tuple]
    ) -> Dict[str, float]:
        """
        计算 SPLADE 稀疏分数
        
        Args:
            query: 查询文本
            vector_results: 向量检索结果 [(doc, score), ...]
        
        Returns:
            {rec_id: splade_score}
        """
        import json
        import numpy as np
        
        sparse_scores = {}
        
        # 编码查询
        query_vector = self.retriever.splade_encoder.encoder.encode([query])[0]
        
        # 计算每个文档的 SPLADE 分数
        for doc, _ in vector_results:
            metadata = doc.metadata if hasattr(doc, 'metadata') else {}
            rec_id = str(metadata.get('rec_id', ''))
            
            if not rec_id:
                continue
            
            # 从 metadata 中提取 SPLADE 向量
            splade_vectors_raw = metadata.get('splade_vectors')
            if not splade_vectors_raw:
                sparse_scores[rec_id] = 0.0
                continue
            
            try:
                # 解析 SPLADE 向量
                if isinstance(splade_vectors_raw, str):
                    splade_vecs = json.loads(splade_vectors_raw)
                elif isinstance(splade_vectors_raw, list):
                    splade_vecs = splade_vectors_raw
                else:
                    sparse_scores[rec_id] = 0.0
                    continue
                
                # 解析每个子向量
                parsed_vecs = []
                for vec_item in splade_vecs:
                    if isinstance(vec_item, str):
                        # 尝试 msgpack 解码
                        try:
                            import msgpack
                            import base64
                            decoded = base64.b64decode(vec_item)
                            vec = msgpack.unpackb(decoded, raw=False)
                            if isinstance(vec, dict):
                                parsed_vecs.append({int(k): float(v) for k, v in vec.items()})
                        except:
                            # 尝试 JSON 解码
                            try:
                                vec = json.loads(vec_item)
                                if isinstance(vec, dict):
                                    parsed_vecs.append({int(k): float(v) for k, v in vec.items()})
                            except:
                                pass
                    elif isinstance(vec_item, dict):
                        parsed_vecs.append({int(k): float(v) for k, v in vec_item.items()})
                
                if parsed_vecs:
                    # 计算相似度（取最大值）
                    sub_scores = self.retriever.splade_encoder.encoder.calculate_similarity(
                        query_vector, parsed_vecs
                    )
                    # SPLADE 分数归一化（sigmoid）
                    if sub_scores:
                        max_score = max(sub_scores)
                        normalized_score = 1 / (1 + np.exp(-max_score / 100))  # sigmoid 归一化
                        sparse_scores[rec_id] = normalized_score
                    else:
                        sparse_scores[rec_id] = 0.0
                else:
                    sparse_scores[rec_id] = 0.0
                    
            except Exception as e:
                logger.debug(f"解析 rec_id={rec_id} 的 SPLADE 向量失败: {e}")
                sparse_scores[rec_id] = 0.0
        
        return sparse_scores
    
    def _fallback_vector_search(
        self,
        query: str,
        top_k: int,
        where_filter: Optional[Dict]
    ) -> List[Dict[str, Any]]:
        """降级向量检索"""
        if not self.vector_store:
            logger.error("向量库未初始化，无法执行检索")
            return []
        
        try:
            results = self.vector_store.similarity_search(
                query=query,
                doc_type=self.COLLECTION_NAME,
                k=top_k,
                where=where_filter
            )
            return results
        except Exception as e:
            logger.error(f"向量检索也失败: {e}")
            return []
    
    def _convert_results(self, raw_results: List[Dict[str, Any]]) -> List[ClinicalRetrievalResult]:
        """
        转换原始结果为结构化对象
        
        适配两种格式：
        1. HybridRetriever.retrieve 返回的格式（字段直接在顶层）
        2. 向量库直接返回的格式（字段在 metadata 子字典中）
        """
        results = []
        
        for result in raw_results:
            try:
                # 兼容两种格式：
                # 1. HybridRetriever 返回格式：字段直接在顶层
                # 2. 向量库返回格式：字段在 metadata 子字典中
                metadata = result.get('metadata', {})
                
                # 如果 metadata 为空或缺少关键字段，尝试从顶层获取
                # 这是 HybridRetriever.retrieve 返回的格式
                def get_field(field_name: str, default=''):
                    """从 metadata 或顶层获取字段"""
                    val = metadata.get(field_name)
                    if val is None or val == '':
                        val = result.get(field_name, default)
                    return val if val is not None else default
                
                # 解析applicability
                applicability = {}
                app_str = get_field('applicability', '')
                if app_str:
                    try:
                        applicability = json.loads(app_str) if isinstance(app_str, str) else app_str
                    except json.JSONDecodeError:
                        applicability = {}
                
                # 获取 scenario（推荐场景）
                scenario = get_field('scenario', '')
                if not scenario:
                    # 兜底：从文档内容提取
                    doc_text = result.get('document', '') or result.get('paragraph_text', '')
                    scenario = self._extract_scenario_from_text(doc_text)
                
                # 获取 rec_text（具体推荐）
                rec_text = get_field('rec_text', '')
                if not rec_text:
                    doc_text = result.get('document', '') or result.get('paragraph_text', '')
                    rec_text = self._extract_rec_text_from_text(doc_text)
                
                # 获取 guideline_id（兼容 doc_id）
                guideline_id = get_field('doc_id', '')
                if not guideline_id:
                    guideline_id = get_field('guideline_id', '')
                if guideline_id is None:
                    guideline_id = ''
                else:
                    guideline_id = str(guideline_id).strip()
                
                # 获取 rec_id
                rec_id = get_field('rec_id', '')
                
                # 获取 guideline_title（兼容 doc_title）
                guideline_title = get_field('doc_title', '')
                if not guideline_title:
                    guideline_title = get_field('guideline_title', '')
                
                clinical_result = ClinicalRetrievalResult(
                    rec_id=rec_id,
                    scenario=scenario,
                    rec_text=rec_text,
                    topic=get_field('topic', '其他'),
                    applicability=applicability,
                    strength=get_field('strength', None) or None,
                    evidence_level=get_field('evidence_level', None) or None,
                    guideline_title=guideline_title,
                    guideline_id=guideline_id,
                    score=result.get('score', 0.0),
                    final_score=result.get('score', 0.0),
                    supporting_context=get_field('supporting_context', None),
                    heading_path=get_field('heading_path', None),
                    match_reason=""
                )
                results.append(clinical_result)
            except Exception as e:
                logger.warning(f"转换结果失败: {e}")
                continue
        
        return results
    
    def _extract_scenario_from_text(self, text: str) -> str:
        """从向量文本中提取推荐场景"""
        match = re.search(r'【推荐场景】([^【]+)', text)
        if match:
            return match.group(1).strip()
        return ""
    
    def _extract_rec_text_from_text(self, text: str) -> str:
        """从向量文本中提取具体建议"""
        match = re.search(r'【具体建议】([^【]+)', text)
        if match:
            return match.group(1).strip()
        
        # 兜底：去除标签后返回
        cleaned = re.sub(r'【[^】]+】', '', text)
        return cleaned.strip()[:500]
    
    def to_dict_list(self, results: List[ClinicalRetrievalResult]) -> List[Dict[str, Any]]:
        """将结果转换为字典列表（用于JSON序列化）"""
        return [
            {
                'rec_id': r.rec_id,
                'scenario': r.scenario,
                'rec_text': r.rec_text,
                'topic': r.topic,
                'applicability': r.applicability,
                'strength': r.strength,
                'evidence_level': r.evidence_level,
                'guideline_title': r.guideline_title,
                'guideline_id': r.guideline_id,
                'score': r.score,
                'final_score': r.final_score,
                'supporting_context': r.supporting_context,
                'heading_path': r.heading_path,
                'match_reason': r.match_reason,
                'retrieval_score': r.retrieval_score,
                'rerank_score': r.rerank_score,
            }
            for r in results
        ]


# ============================================================
# 患者特征提取（独立函数）
# ============================================================

# 全局 LLM 查询理解器实例（惰性初始化）
_llm_query_understanding: Optional[LLMQueryUnderstanding] = None


def _get_llm_query_understanding() -> LLMQueryUnderstanding:
    """获取全局 LLM 查询理解器实例"""
    global _llm_query_understanding
    if _llm_query_understanding is None:
        _llm_query_understanding = LLMQueryUnderstanding()
    return _llm_query_understanding


def extract_patient_features(query: str, use_llm: bool = True) -> Dict[str, Any]:
    """
    从临床问题中提取患者特征
    
    默认使用 LLM 提取，失败时降级到规则提取
    
    Args:
        query: 临床问题
        use_llm: 是否使用 LLM（默认 True）
    
    Returns:
        患者特征字典，包含：
        - age: 年龄
        - age_group: 年龄段（老年/高龄/中青年）
        - gender: 性别
        - conditions: 合并症列表
        - blood_pressure: 血压值
        - query_topic: 问题类型
    """
    if use_llm:
        try:
            llm_understanding = _get_llm_query_understanding()
            result = llm_understanding.understand_query(query)
            
            # 从 LLM 结果中提取 patient_features
            patient_features = result.get("patient_features", {})
            
            # 确保返回格式与规则版本兼容
            features = {
                "age": patient_features.get("age"),
                "age_group": patient_features.get("age_group"),
                "gender": patient_features.get("gender"),
                "conditions": patient_features.get("conditions", []),
                "blood_pressure": patient_features.get("blood_pressure"),
                "query_topic": result.get("query_topic")
            }
            
            logger.info(f"LLM提取患者特征: {features}")
            return features
            
        except Exception as e:
            logger.warning(f"LLM提取患者特征失败: {e}，降级到规则提取")
    
    # 降级到规则提取
    return _extract_patient_features_rule(query)


def extract_patient_features_with_keywords(query: str, use_llm: bool = True) -> Tuple[Dict[str, Any], List[str]]:
    """
    提取患者特征和检索关键词（完整版）
    
    Args:
        query: 临床问题
        use_llm: 是否使用 LLM
    
    Returns:
        (patient_features, search_keywords)
    """
    if use_llm:
        try:
            llm_understanding = _get_llm_query_understanding()
            result = llm_understanding.understand_query(query)
            
            patient_features = result.get("patient_features", {})
            features = {
                "age": patient_features.get("age"),
                "age_group": patient_features.get("age_group"),
                "gender": patient_features.get("gender"),
                "conditions": patient_features.get("conditions", []),
                "blood_pressure": patient_features.get("blood_pressure"),
                "query_topic": result.get("query_topic")
            }
            
            keywords = result.get("search_keywords", [])
            
            return features, keywords
            
        except Exception as e:
            logger.warning(f"LLM提取失败: {e}，降级到规则")
    
    # 降级
    features = _extract_patient_features_rule(query)
    keywords = []
    return features, keywords


def _extract_patient_features_rule(query: str) -> Dict[str, Any]:
    """
    从临床问题中提取患者特征（规则版本，作为降级方案）
    
    提取内容：
    - age: 年龄
    - age_group: 年龄段（老年/高龄/中青年）
    - gender: 性别
    - conditions: 合并症列表
    - blood_pressure: 血压值
    - query_topic: 问题类型
    
    Returns:
        患者特征字典
    """
    features = {
        "age": None,
        "age_group": None,
        "gender": None,
        "conditions": [],
        "blood_pressure": None,
        "query_topic": None
    }
    
    # 否定词检测（用于排除"无糖尿病"等情况）
    negation_patterns = [
        r'无(.{1,5})',
        r'没有(.{1,5})',
        r'不伴(.{1,5})',
        r'排除(.{1,5})',
    ]
    negated_terms = set()
    for pattern in negation_patterns:
        matches = re.findall(pattern, query)
        negated_terms.update(matches)
    
    # 年龄提取
    age_match = re.search(r'(\d+)\s*岁', query)
    if age_match:
        features["age"] = int(age_match.group(1))
        if features["age"] >= 80:
            features["age_group"] = "高龄老年"
        elif features["age"] >= 65:
            features["age_group"] = "老年"
        else:
            features["age_group"] = "中青年"
    elif "高龄" in query:
        features["age_group"] = "高龄老年"
    elif "老年" in query:
        features["age_group"] = "老年"
    
    # 性别提取
    if "男" in query and "女" not in query:
        features["gender"] = "男"
    elif "女" in query and "男" not in query:
        features["gender"] = "女"
    
    # 合并症提取（扩展列表，排除否定词）
    condition_keywords = [
        "糖尿病", "肾病", "冠心病", "心衰", "心力衰竭", "房颤",
        "心房颤动", "卒中", "脑梗", "脑血管病", "肥胖",
        "血脂异常", "高血脂", "蛋白尿", "妊娠", "哺乳",
        "慢性肾脏病", "CKD", "动脉粥样硬化", "心肌梗死",
        "肝硬化", "COPD", "哮喘", "痛风", "甲亢", "甲减",
        "睡眠呼吸暂停", "主动脉夹层", "外周动脉疾病"
    ]
    for condition in condition_keywords:
        if condition in query:
            # 检查是否被否定
            is_negated = any(condition in neg for neg in negated_terms)
            if not is_negated:
                features["conditions"].append(condition)
    
    # 血压值提取
    bp_match = re.search(r'(\d{2,3})[/／](\d{2,3})', query)
    if bp_match:
        features["blood_pressure"] = {
            "systolic": int(bp_match.group(1)),
            "diastolic": int(bp_match.group(2))
        }
    
    # 问题类型识别
    topic_keywords = {
        "治疗目标": ["目标", "控制到", "降到多少", "靶目标", "达标", "目标值"],
        "用药": ["用药", "药物", "吃什么药", "降压药", "首选", "联合用药", "剂量", "什么药"],
        "诊断": ["诊断", "怎么判断", "标准", "分级", "分期", "正常值", "判断"],
        "随访": ["随访", "复查", "多久查一次", "监测", "频率", "多长时间"],
        "生活方式": ["饮食", "运动", "生活", "戒烟", "限酒", "减重", "限盐", "非药物"],
        "转诊": ["转诊", "住院", "急诊", "紧急"],
        "筛查": ["筛查", "检查", "评估", "排查", "哪些检查"]
    }
    for topic, keywords in topic_keywords.items():
        if any(kw in query for kw in keywords):
            features["query_topic"] = topic
            break
    
    return features


def format_patient_features_for_sse(features: Dict[str, Any]) -> Optional[str]:
    """
    将患者特征格式化为SSE输出字符串
    """
    parts = []
    
    # 患者特征部分
    patient_parts = []
    if features.get("age"):
        patient_parts.append(f"{features['age']}岁")
    if features.get("age_group"):
        patient_parts.append(features["age_group"])
    if features.get("gender"):
        patient_parts.append(features["gender"])
    if features.get("conditions"):
        patient_parts.append(f"合并{'/'.join(features['conditions'])}")
    if features.get("blood_pressure"):
        bp = features["blood_pressure"]
        patient_parts.append(f"血压{bp['systolic']}/{bp['diastolic']}mmHg")
    
    if patient_parts:
        parts.append(f"**患者特征:** {', '.join(patient_parts)}")
    
    # 问题类型部分
    if features.get("query_topic"):
        parts.append(f"**诊疗问题:** {features['query_topic']}")
    
    return ";\n".join(parts) if parts else None


