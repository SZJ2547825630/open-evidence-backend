"""
临床版推荐服务 (app/services/clinical_recommend.py)

与 evidence_recommend.py 结构对齐，确保输出格式一致
专门针对中文医学指南的Recommendation进行证据综合和推荐生成
"""

import json
import logging
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.utils.llm_config import create_llm_client_from_settings, get_default_llm_model_name

logger = logging.getLogger(__name__)

DEFAULT_MODEL_NAME = get_default_llm_model_name()

# 提示词文件路径
PROMPT_SYNTHESIS_FILE_PATH = Path(__file__).parent / "prompts" / "clinical_evidence_synthesis.txt"
PROMPT_RECOMMEND_FILE_PATH = Path(__file__).parent / "prompts" / "clinical_recommend.txt"
PROMPT_MERGED_FILE_PATH = Path(__file__).parent / "prompts" / "clinical_evidence_recommend_merged.txt"


def _create_llm_client(model_name: str = None):
    """创建LLM客户端（遵循项目规范）"""
    return create_llm_client_from_settings(
        model_name=model_name or DEFAULT_MODEL_NAME,
        timeout=120  # 临床版可能需要处理较长文本
    )


def _load_prompt(prompt_file: Path) -> str:
    """加载提示词文件"""
    try:
        with open(prompt_file, 'r', encoding='utf-8') as f:
            return f.read()
    except FileNotFoundError:
        logger.error(f"提示词文件不存在: {prompt_file}")
        return ""


def _format_recommendations_for_prompt(retrieved_recommendations: List[Dict]) -> str:
    """
    格式化Recommendation列表用于提示词
    
    适配新的数据结构：
    - scenario: 推荐场景（用于检索匹配）
    - rec_text: 具体推荐建议
    - supporting_context: 所在段落完整内容
    """
    rec_text_parts = []
    
    for idx, rec in enumerate(retrieved_recommendations, 1):
        parts = [f"\n## 推荐{idx}"]
        
        # 来源指南
        guideline_title = rec.get('guideline_title', '未知指南')
        parts.append(f"**来源指南**：{guideline_title}")
        
        # 章节路径
        heading_path = rec.get('heading_path', '')
        if heading_path:
            parts.append(f"**章节**：{heading_path}")
        
        # 话题分类
        topic = rec.get('topic', '其他')
        parts.append(f"**话题分类**：{topic}")
        
        # 推荐等级和证据等级（分开标注）
        strength = rec.get('strength', '')
        evidence_level = rec.get('evidence_level', '')
        if strength:
            parts.append(f"**推荐等级**：{strength}")
        if evidence_level:
            parts.append(f"**证据等级**：{evidence_level}")
        
        # 推荐场景（新增）
        scenario = rec.get('scenario', '')
        if scenario:
            parts.append(f"**推荐场景**：{scenario}")
        
        # 具体推荐建议
        rec_text = rec.get('rec_text', '')
        parts.append(f"**具体建议**：{rec_text}")
        
        # 依据说明（所在段落完整内容）
        supporting_context = rec.get('supporting_context', '')
        if supporting_context:
            # 截断过长的上下文
            if len(supporting_context) > 500:
                supporting_context = supporting_context[:500] + "..."
            parts.append(f"**依据说明**：{supporting_context}")
        
        # 适用条件
        applicability = rec.get('applicability', {})
        if applicability:
            app_parts = []
            if applicability.get('population'):
                app_parts.append(f"适用人群：{applicability['population']}")
            if applicability.get('conditions'):
                conditions_str = "、".join(applicability['conditions'])
                app_parts.append(f"适用条件：{conditions_str}")
            if applicability.get('thresholds'):
                thresholds_str = "、".join(applicability['thresholds'])
                app_parts.append(f"数值阈值：{thresholds_str}")
            if applicability.get('exclusions'):
                exclusions_str = "、".join(applicability['exclusions'])
                app_parts.append(f"排除条件：{exclusions_str}")
            if app_parts:
                parts.append(f"**适用范围**：\n  - " + "\n  - ".join(app_parts))
        
        # 匹配原因（新增，来自检索器）
        match_reason = rec.get('match_reason', '')
        if match_reason:
            parts.append(f"**匹配原因**：{match_reason}")
        
        # 检索分数（显示 final_score 如果有）
        final_score = rec.get('final_score', 0.0)
        score = rec.get('score', 0.0)
        if final_score > 0:
            parts.append(f"**相关性分数**：{final_score:.3f}")
        else:
            parts.append(f"**相关性分数**：{score:.3f}")
        
        rec_text_parts.append("\n".join(parts))
    
    return "\n".join(rec_text_parts)


def _extract_key_findings_from_response(response_text: str) -> str:
    """从LLM响应中提取关键发现"""
    # 尝试提取 <key_findings> 标签内容
    match = re.search(r'<key_findings>(.*?)</key_findings>', response_text, re.DOTALL)
    if match:
        return match.group(1).strip()
    
    # 尝试提取 <关键发现> 标签
    match = re.search(r'<关键发现>(.*?)</关键发现>', response_text, re.DOTALL)
    if match:
        return match.group(1).strip()
    
    # 如果没有标签，取前500字符作为关键发现
    if len(response_text) > 500:
        return response_text[:500].strip() + "..."
    return response_text.strip()


def _extract_synthesis_from_response(response_text: str) -> Dict[str, str]:
    """从LLM响应中提取证据综合结果"""
    result = {
        'evidence_summary': None,
        'key_findings': None,
        'conflicts': None,
        'uncertainties': None
    }
    
    # 提取各个标签的内容
    tag_mappings = {
        'evidence_summary': ['evidence_summary', '证据综合', '综合分析'],
        'key_findings': ['key_findings', '关键发现', '主要发现'],
        'conflicts': ['conflicts', '意见冲突', '冲突分析'],
        'uncertainties': ['uncertainties', '不确定性', '局限性']
    }
    
    for key, tags in tag_mappings.items():
        for tag in tags:
            pattern = rf'<{tag}>(.*?)</{tag}>'
            match = re.search(pattern, response_text, re.DOTALL)
            if match:
                result[key] = match.group(1).strip()
                break
    
    return result


def _extract_recommendation_from_response(response_text: str) -> Dict[str, str]:
    """从LLM响应中提取推荐意见（丁香医生风格：只需要recommendation）"""
    result = {
        'recommendation': None,
        'recommendation_strength': None,
        'reasoning': None
    }
    
    # 提取 <recommendation> 标签内容（核心输出）
    for tag in ['recommendation', '推荐意见']:
        pattern = rf'<{tag}>(.*?)</{tag}>'
        match = re.search(pattern, response_text, re.DOTALL)
        if match:
            result['recommendation'] = match.group(1).strip()
            break
    
    # 如果没有提取到标签内容，使用整个响应作为推荐
    if not result['recommendation']:
        cleaned = response_text.strip()
        if cleaned:
            result['recommendation'] = cleaned
    
    return result


def clinical_evidence_summary(
    clinical_question: str,
    retrieved_recommendations: List[Dict],
    question_info: Optional[str] = None,
    model_name: str = DEFAULT_MODEL_NAME,
    max_retries: int = 3
) -> Dict[str, Any]:
    """
    临床证据综合（对应循证版的 evidence_summary）
    
    Args:
        clinical_question: 临床问题
        retrieved_recommendations: 检索到的Recommendation列表
        question_info: 问题的结构化信息（患者特征等）
        model_name: 模型名称
        max_retries: 最大重试次数
    
    Returns:
        {
            "success": bool,
            "key_findings": str,      # 关键发现（用于SSE输出）
            "evidence_summary": str,  # 完整证据综合
            "conflicts": str,         # 意见冲突分析
            "uncertainties": str,     # 不确定性说明
            "error_message": str      # 错误信息（如有）
        }
    """
    t_start = time.perf_counter()
    
    try:
        client = _create_llm_client(model_name)
    except Exception as e:
        logger.error(f"创建LLM客户端失败: {e}")
        return {"success": False, "error_message": f"无法创建LLM客户端: {e}"}
    
    # 加载提示词
    prompt_template = _load_prompt(PROMPT_SYNTHESIS_FILE_PATH)
    if not prompt_template:
        return {"success": False, "error_message": f"提示词文件加载失败: {PROMPT_SYNTHESIS_FILE_PATH}"}
    
    # 格式化Recommendation列表
    t_format_start = time.perf_counter()
    rec_text = _format_recommendations_for_prompt(retrieved_recommendations)
    t_format = time.perf_counter() - t_format_start
    logger.debug(f"[耗时统计] 格式化推荐列表: {t_format:.3f}s (count={len(retrieved_recommendations)})")
    
    # 构建患者信息部分
    patient_info_section = question_info if question_info else "未提供具体患者信息"
    
    # 构建完整提示词
    prompt = prompt_template.format(
        clinical_question=clinical_question,
        patient_info=patient_info_section,
        recommendations=rec_text,
        recommendation_count=len(retrieved_recommendations)
    )
    
    # 调用LLM
    for attempt in range(max_retries):
        try:
            t_llm_start = time.perf_counter()
            logger.info(f"开始临床证据综合，第 {attempt + 1} 次尝试...")
            response_text = client.simple_chat(
                message=prompt,
                temperature=0.3,
                max_tokens=4096
            )
            t_llm = time.perf_counter() - t_llm_start
            logger.info(f"[耗时统计] 证据综合LLM调用: {t_llm:.3f}s (attempt={attempt + 1}, model={model_name})")
            
            if not response_text:
                logger.warning(f"LLM返回为空，第 {attempt + 1} 次尝试")
                continue
            
            # 提取结果
            synthesis_result = _extract_synthesis_from_response(response_text)
            
            # 如果没有提取到结构化内容，使用整个响应作为summary
            if not synthesis_result['evidence_summary']:
                synthesis_result['evidence_summary'] = response_text.strip()
            
            # 提取关键发现
            key_findings = synthesis_result.get('key_findings') or _extract_key_findings_from_response(response_text)
            
            t_total = time.perf_counter() - t_start
            logger.info(f"[耗时统计] 证据综合总耗时: {t_total:.3f}s")
            
            return {
                "success": True,
                "key_findings": key_findings,
                "evidence_summary": synthesis_result.get('evidence_summary', ''),
                "conflicts": synthesis_result.get('conflicts', ''),
                "uncertainties": synthesis_result.get('uncertainties', ''),
                "raw_response": response_text
            }
            
        except Exception as e:
            logger.error(f"临床证据综合第 {attempt + 1} 次尝试失败: {e}")
            if attempt < max_retries - 1:
                logger.info(f"准备进行第 {attempt + 2} 次重试...")
    
    t_total = time.perf_counter() - t_start
    logger.info(f"[耗时统计] 证据综合失败，总耗时: {t_total:.3f}s")
    
    return {
        "success": False,
        "error_message": f"临床证据综合经过 {max_retries} 次重试后仍失败"
    }


def clinical_recommend(
    clinical_question: str,
    evidence_summary_result: Dict[str, Any],
    model_name: str = DEFAULT_MODEL_NAME,
    max_retries: int = 3
) -> Dict[str, Any]:
    """
    临床推荐意见生成（对应循证版的 evidence_recommend）
    
    Args:
        clinical_question: 临床问题
        evidence_summary_result: 证据综合结果
        model_name: 模型名称
        max_retries: 最大重试次数
    
    Returns:
        {
            "success": bool,
            "recommendation": str,           # 推荐意见
            "recommendation_strength": str,  # 推荐强度
            "reasoning": str,                # 推荐理由
            "error_message": str             # 错误信息（如有）
        }
    """
    t_start = time.perf_counter()
    
    # 验证输入
    if not evidence_summary_result.get('success'):
        return {
            "success": False, 
            "error_message": "证据综合未成功完成，无法生成推荐意见"
        }
    
    try:
        client = _create_llm_client(model_name)
    except Exception as e:
        logger.error(f"创建LLM客户端失败: {e}")
        return {"success": False, "error_message": f"无法创建LLM客户端: {e}"}
    
    # 加载提示词
    prompt_template = _load_prompt(PROMPT_RECOMMEND_FILE_PATH)
    if not prompt_template:
        return {"success": False, "error_message": f"提示词文件加载失败: {PROMPT_RECOMMEND_FILE_PATH}"}
    
    # 构建完整提示词
    evidence_summary = evidence_summary_result.get('evidence_summary', '')
    key_findings = evidence_summary_result.get('key_findings', '')
    conflicts = evidence_summary_result.get('conflicts', '')
    uncertainties = evidence_summary_result.get('uncertainties', '')
    
    prompt = prompt_template.format(
        clinical_question=clinical_question,
        evidence_summary=evidence_summary,
        key_findings=key_findings,
        conflicts=conflicts if conflicts else "无明显冲突",
        uncertainties=uncertainties if uncertainties else "无特殊不确定性"
    )
    
    # 调用LLM
    for attempt in range(max_retries):
        try:
            t_llm_start = time.perf_counter()
            logger.info(f"开始生成临床推荐意见，第 {attempt + 1} 次尝试...")
            response_text = client.simple_chat(
                message=prompt,
                temperature=0.3,
                max_tokens=4096
            )
            t_llm = time.perf_counter() - t_llm_start
            logger.info(f"[耗时统计] 推荐生成LLM调用: {t_llm:.3f}s (attempt={attempt + 1}, model={model_name})")
            
            if not response_text:
                logger.warning(f"LLM返回为空，第 {attempt + 1} 次尝试")
                continue
            
            # 提取结果
            recommendation_result = _extract_recommendation_from_response(response_text)
            
            # 验证是否成功提取
            if recommendation_result['recommendation']:
                t_total = time.perf_counter() - t_start
                logger.info(f"[耗时统计] 推荐生成总耗时: {t_total:.3f}s")
                
                return {
                    "success": True,
                    "recommendation": recommendation_result.get('recommendation', ''),
                    "recommendation_strength": '',
                    "reasoning": '',
                    "raw_response": response_text
                }
            else:
                logger.warning(f"未能提取推荐意见，第 {attempt + 1} 次尝试")
                
        except Exception as e:
            logger.error(f"生成推荐意见第 {attempt + 1} 次尝试失败: {e}")
            if attempt < max_retries - 1:
                logger.info(f"准备进行第 {attempt + 2} 次重试...")
    
    t_total = time.perf_counter() - t_start
    logger.info(f"[耗时统计] 推荐生成失败，总耗时: {t_total:.3f}s")
    
    return {
        "success": False,
        "error_message": f"生成推荐意见经过 {max_retries} 次重试后仍失败"
    }


# ============================================================
# 合并版：一次 LLM 调用完成证据综合 + 推荐生成
# ============================================================

def _format_recommendations_compact(retrieved_recommendations: List[Dict]) -> str:
    """
    精简格式化，仅保留对推荐生成有直接价值的字段，
    去除 applicability / match_reason / score 等元数据，
    supporting_context 截断到 200 字。
    """
    parts = []

    for idx, rec in enumerate(retrieved_recommendations, 1):
        lines = [f"\n## 推荐{idx}"]

        guideline_title = rec.get('guideline_title', '未知指南')
        lines.append(f"**来源**：{guideline_title}")

        topic = rec.get('topic', '')
        if topic:
            lines.append(f"**话题**：{topic}")

        strength = rec.get('strength', '')
        evidence_level = rec.get('evidence_level', '')
        if strength or evidence_level:
            grade_parts = []
            if strength:
                grade_parts.append(f"推荐等级{strength}")
            if evidence_level:
                grade_parts.append(f"证据等级{evidence_level}")
            lines.append(f"**等级**：{'，'.join(grade_parts)}")

        rec_text = rec.get('rec_text', '')
        if rec_text:
            lines.append(f"**建议**：{rec_text}")

        supporting = rec.get('supporting_context', '')
        if supporting:
            if len(supporting) > 200:
                supporting = supporting[:200] + "..."
            lines.append(f"**依据**：{supporting}")

        parts.append("\n".join(lines))

    return "\n".join(parts)


def clinical_evidence_recommend_merged(
    clinical_question: str,
    retrieved_recommendations: List[Dict],
    question_info: Optional[str] = None,
    model_name: str = DEFAULT_MODEL_NAME,
    max_retries: int = 3
) -> Dict[str, Any]:
    """
    合并版：一次 LLM 调用完成证据综合 + 推荐生成，
    替代原来的 clinical_evidence_summary + clinical_recommend 两步串行调用。

    Returns:
        {
            "success": bool,
            "key_findings": str,       # 关键发现（用于 SSE 思考过程展示）
            "recommendation": str,     # 最终推荐意见
            "error_message": str       # 错误信息（如有）
        }
    """
    t_start = time.perf_counter()

    try:
        client = _create_llm_client(model_name)
    except Exception as e:
        logger.error(f"创建LLM客户端失败: {e}")
        return {"success": False, "error_message": f"无法创建LLM客户端: {e}"}

    prompt_template = _load_prompt(PROMPT_MERGED_FILE_PATH)
    if not prompt_template:
        return {"success": False, "error_message": f"提示词文件加载失败: {PROMPT_MERGED_FILE_PATH}"}

    rec_text = _format_recommendations_compact(retrieved_recommendations)
    patient_info_section = question_info if question_info else "未提供具体患者信息"

    prompt = prompt_template.format(
        clinical_question=clinical_question,
        patient_info=patient_info_section,
        recommendations=rec_text,
        recommendation_count=len(retrieved_recommendations)
    )
    logger.info(
        f"合并版 prompt 长度: {len(prompt)} chars, "
        f"推荐条数: {len(retrieved_recommendations)}"
    )

    for attempt in range(max_retries):
        try:
            t_llm_start = time.perf_counter()
            logger.info(f"开始合并版证据综合+推荐生成，第 {attempt + 1} 次尝试...")
            response_text = client.simple_chat(
                message=prompt,
                temperature=0.3,
                max_tokens=4096
            )
            t_llm = time.perf_counter() - t_llm_start
            logger.info(
                f"[耗时统计] 合并版LLM调用: {t_llm:.3f}s "
                f"(attempt={attempt + 1}, model={model_name})"
            )

            if not response_text:
                logger.warning(f"LLM返回为空，第 {attempt + 1} 次尝试")
                continue

            key_findings = ""
            kf_match = re.search(
                r'<key_findings>(.*?)</key_findings>', response_text, re.DOTALL
            )
            if kf_match:
                key_findings = kf_match.group(1).strip()

            recommendation = ""
            rec_match = re.search(
                r'<recommendation>(.*?)</recommendation>', response_text, re.DOTALL
            )
            if rec_match:
                recommendation = rec_match.group(1).strip()
            else:
                recommendation = response_text.strip()

            if recommendation:
                t_total = time.perf_counter() - t_start
                logger.info(f"[耗时统计] 合并版总耗时: {t_total:.3f}s")
                return {
                    "success": True,
                    "key_findings": key_findings,
                    "recommendation": recommendation,
                }

            logger.warning(f"未能提取推荐意见，第 {attempt + 1} 次尝试")

        except Exception as e:
            logger.error(f"合并版第 {attempt + 1} 次尝试失败: {e}")
            if attempt < max_retries - 1:
                logger.info(f"准备进行第 {attempt + 2} 次重试...")

    t_total = time.perf_counter() - t_start
    logger.info(f"[耗时统计] 合并版失败，总耗时: {t_total:.3f}s")

    return {
        "success": False,
        "error_message": f"合并版经过 {max_retries} 次重试后仍失败"
    }
