from app.utils.logger import get_logger
from app.utils.utils.openai_llm import OpenAICompatibleClient, create_client
from app.utils.llm_config import create_llm_client_from_settings, get_default_llm_model_name
from pathlib import Path
import re
import json
from typing import List, Dict, Any, Optional
from sqlalchemy.orm import Session
from app.models.evidence_entity import Paper, StudyDesign, PaperEntity, PaperBiasDetailEntity, RCTRisk

logger = get_logger(__name__)

PROMPT_SUMMARY_FILE_PATH = Path(__file__).parent / "prompts" / "evidence_summary.txt"
PROMPT_SUMMARY_WITHOUT_GRADE_FILE_PATH = Path(__file__).parent / "prompts" / "evidence_summary_without_grade.txt"
PROMPT_RECOMMENDATION_FILE_PATH = Path(__file__).parent / "prompts" / "evidence_recommend.txt"
PROMPT_RECOMMENDATION_WITHOUT_GRADE_FILE_PATH = Path(__file__).parent / "prompts" / "evidence_recommend_without_grade.txt"

def _load_recommendation_prompt_template() -> str:
    """从 evidence_recommend.txt 加载 prompt 模板"""
    try:
        with open(PROMPT_RECOMMENDATION_FILE_PATH, 'r', encoding='utf-8') as f:
            return f.read()
    except FileNotFoundError:
        logger.error(f"Prompt 文件不存在: {PROMPT_RECOMMENDATION_FILE_PATH}")
        raise
    except Exception as e:
        logger.error(f"读取 Prompt 文件时发生错误: {e}")
        raise

def _load_recommendation_without_grade_prompt_template() -> str:
    """从 evidence_recommend_without_grade.txt 加载 prompt 模板"""
    try:
        with open(PROMPT_RECOMMENDATION_WITHOUT_GRADE_FILE_PATH, 'r', encoding='utf-8') as f:
            return f.read()
    except FileNotFoundError:
        logger.error(f"Prompt 文件不存在: {PROMPT_RECOMMENDATION_WITHOUT_GRADE_FILE_PATH}")
        raise
    except Exception as e:
        logger.error(f"读取 Prompt 文件时发生错误: {e}")
        raise

def _load_summary_prompt_template() -> str:
    """从 evidence_summary.txt 加载 prompt 模板"""
    try:
        with open(PROMPT_SUMMARY_FILE_PATH, 'r', encoding='utf-8') as f:
            return f.read()
    except FileNotFoundError:
        logger.error(f"Prompt 文件不存在: {PROMPT_SUMMARY_FILE_PATH}")
        raise
    except Exception as e:
        logger.error(f"读取 Prompt 文件时发生错误: {e}")
        raise

def _load_summary_without_grade_prompt_template() -> str:
    """从 evidence_summary_without_grade.txt 加载 prompt 模板"""
    try:
        with open(PROMPT_SUMMARY_WITHOUT_GRADE_FILE_PATH, 'r', encoding='utf-8') as f:
            return f.read()
    except FileNotFoundError:
        logger.error(f"Prompt 文件不存在: {PROMPT_SUMMARY_WITHOUT_GRADE_FILE_PATH}")
        raise
    except Exception as e:
        logger.error(f"读取 Prompt 文件时发生错误: {e}")
        raise

def _create_llm_client(model_name: str) -> OpenAICompatibleClient:
    """创建LLM客户端"""
    return create_llm_client_from_settings(model_name=model_name)

def _get_grade_level_order(grade_level: str) -> int:
    """
    获取GRADE等级的排序顺序（数字越小，等级越高）

    Args:
        grade_level: GRADE等级（A, B, C, D）或 N/A（指南类文献）

    Returns:
        排序顺序（A=0, B=1, C=2, D=3, N/A=500, Unknown=999）
        指南排在有 GRADE 的论文之后，但在完全未知的记录之前。
    """
    if not grade_level:
        return 999
    grade_order = {'A': 0, 'B': 1, 'C': 2, 'D': 3, 'N/A': 500}
    return grade_order.get(grade_level.upper(), 999)

def format_pico_extraction(pico_extraction: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    格式化PICO提取结果,将其转换为一个标准的PICO对象，包含的PICO字段类型分别为数组
    """
    # 数组是字典的数组，每一个元素都有P,I,C,O字段,现在需要将其合并为一个PICO，其中PICO分别对数组，同时需要进行去重，将重复的字符串合并为一个字符串
    p_set = set()
    i_set = set()
    c_set = set()
    o_set = set()
    for pico in pico_extraction:
        p_set.add(pico.get('P', ''))
        i_set.add(pico.get('I', ''))
        c_set.add(pico.get('C', ''))
        o_set.add(pico.get('O', ''))
    return {
        'P': list(p_set),
        'I': list(i_set),
        'C': list(c_set),
        'O': list(o_set)
    }

def _format_evidence_by_paper(retrieved_evidence: List[Dict[str, Any]],bias_assessment_results: List[Paper])  -> Dict[str, Any]:
    """
    按论文分组格式化证据，合并评估结果和检索到的证据，两个数组通过对象里面的ID进行匹配

    Args:
        bias_assessment_results: 证据评估结果数组
        retrieved_evidence: 检索到的证据列表

    Returns:
        格式化后的证据字符串，按GRADE等级排序
    """
    paper_info_dict = {}
    for paper_data in bias_assessment_results:
        paper_id = paper_data.paper_id
        study_design = getattr(paper_data, 'study_design', None)
        grade_final_level = getattr(paper_data, 'grade_final_level', None)
        overall_risk = getattr(paper_data, 'overall_risk', None)

        # 指南类文献没有 GRADE，显示为 N/A；其他未知类型降级为 D
        if grade_final_level is None:
            if study_design == StudyDesign.Clinical_Practice_Guideline:
                grade_final_level = 'N/A'
            else:
                grade_final_level = 'D'
        if study_design is None:
            study_design = StudyDesign.Other_Study_Design

        # 获取overall_risk_reasoning（分级原因）
        overall_risk_reasoning = None
        if hasattr(paper_data, 'overall_risk_evidence') and paper_data.overall_risk_evidence:
            overall_risk_reasoning = paper_data.overall_risk_evidence

        paper_info_dict[paper_id] = {
            'paper_id': paper_id,
            'study_design': study_design,
            'grade_final_level': grade_final_level,
            'overall_risk': overall_risk,
            'overall_risk_reasoning': overall_risk_reasoning
        }

    for evidence in retrieved_evidence:
        paper_id = evidence.get('Digital Object Identifier')
        if not paper_id:
            raise ValueError(f"证据记录缺少必需的 'Digital Object Identifier' 字段: {evidence}")
        if paper_id in paper_info_dict:
            # 获取证据上下文
            paper_info_dict[paper_id]['evidence_context'] = evidence['evidence_context']
            # 设置PICO
            paper_info_dict[paper_id]['PICO_extraction'] = evidence['PICO_extraction']
        else:
            raise ValueError(f"论文ID {paper_id} 不存在")

    # GRADE 等级排序
    paper_info_list = sorted(paper_info_dict.values(), key=lambda x: _get_grade_level_order(x['grade_final_level']))

    # 格式化输出
    result_lines = []

    for idx, paper_info in enumerate(paper_info_list):
        paper_id = paper_info['paper_id']
        study_design = paper_info['study_design']
        grade_final_level = paper_info['grade_final_level']
        overall_risk = paper_info['overall_risk']

        evidence_context = paper_info.get('evidence_context', [])
        pico_extraction = paper_info.get('PICO_extraction', [])

        result_lines.append(f"\n## Paper {idx + 1}: {paper_id}")
        result_lines.append(f"### Study Design: {study_design}")
        result_lines.append(f"### Grade Final Level: {grade_final_level}")
        if overall_risk:
            result_lines.append(f"### Overall Risk: {overall_risk.value}")

        # 添加分级原因（overall_risk_reasoning）
        overall_risk_reasoning = paper_info.get('overall_risk_reasoning')
        if overall_risk_reasoning:
            result_lines.append(f"### Grade Downgrade Reasoning: {overall_risk_reasoning}")

        if pico_extraction:
            result_lines.append(f"\n**Paper PICO**:")
            pico_extraction = format_pico_extraction(pico_extraction)
            # 将数组格式化为易读的字符串（用逗号和空格分隔）
            p_str = ', '.join(str(item) for item in pico_extraction['P']) if pico_extraction['P'] else 'Not available'
            i_str = ', '.join(str(item) for item in pico_extraction['I']) if pico_extraction['I'] else 'Not available'
            c_str = ', '.join(str(item) for item in pico_extraction['C']) if pico_extraction['C'] else 'Not available'
            o_str = ', '.join(str(item) for item in pico_extraction['O']) if pico_extraction['O'] else 'Not available'
            result_lines.append(f"    - **P (Population)**: {p_str}")
            result_lines.append(f"    - **I (Intervention)**: {i_str}")
            result_lines.append(f"    - **C (Comparison)**: {c_str}")
            result_lines.append(f"    - **O (Outcome)**: {o_str}")
        else:
            result_lines.append(f"\n**Paper PICO**: Not available")

        result_lines.append(f"\n**Evidence Context**:")
        if evidence_context:
            for idx, evidence in enumerate(evidence_context, 1):
                result_lines.append(f"    - {idx}. {evidence.strip()}")
        else:
            result_lines.append(f"    - Not available")

    return '\n'.join(result_lines)

def _format_evidence_by_paper_without_grade(retrieved_evidence: List[Dict[str, Any]]) -> str:
    """
    按论文分组格式化证据，只包含检索到的证据，不包含评估结果

    Args:
        retrieved_evidence: 检索到的证据列表，每个元素是一个字典，包含：
            - Digital Object Identifier: DOI（必需，唯一标识）
            - doc_name: 文档名称
            - PICO_extraction: 论文的PICO信息数组
            - evidence_context: 证据上下文数组，每个元素是一个证据片段（字符串）

    Returns:
        格式化后的证据字符串，按论文ID分组，只包含检索到的证据信息
    """
    # 按论文ID分组格式化证据
    result_lines = []

    for idx, evidence in enumerate(retrieved_evidence):
        paper_id = evidence.get('Digital Object Identifier')
        if not paper_id:
            raise ValueError(f"证据记录缺少必需的 'Digital Object Identifier' 字段: {evidence}")

        evidence_context = evidence.get('evidence_context', [])
        pico_extraction = evidence.get('PICO_extraction', [])

        result_lines.append(f"\n## Paper {idx + 1}: {paper_id}")

        # 添加PICO信息
        if pico_extraction:
            result_lines.append(f"\n**Paper PICO**:")
            pico_extraction = format_pico_extraction(pico_extraction)
            # 将数组格式化为易读的字符串（用逗号和空格分隔）
            p_str = ', '.join(str(item) for item in pico_extraction['P']) if pico_extraction['P'] else 'Not available'
            i_str = ', '.join(str(item) for item in pico_extraction['I']) if pico_extraction['I'] else 'Not available'
            c_str = ', '.join(str(item) for item in pico_extraction['C']) if pico_extraction['C'] else 'Not available'
            o_str = ', '.join(str(item) for item in pico_extraction['O']) if pico_extraction['O'] else 'Not available'
            result_lines.append(f"    - **P (Population)**: {p_str}")
            result_lines.append(f"    - **I (Intervention)**: {i_str}")
            result_lines.append(f"    - **C (Comparison)**: {c_str}")
            result_lines.append(f"    - **O (Outcome)**: {o_str}")
        else:
            result_lines.append(f"\n**Paper PICO**: Not available")

        # 添加证据上下文
        result_lines.append(f"\n**Evidence Context**:")
        if evidence_context:
            for evidence_idx, evidence_item in enumerate(evidence_context, 1):
                result_lines.append(f"    - {evidence_idx}. {evidence_item.strip()}")
        else:
            result_lines.append(f"    - Not available")

    return '\n'.join(result_lines)

def _parse_included_paper_ids(raw_text: Optional[str]) -> List[str]:
    """
    解析并标准化 LLM 返回的纳入论文 DOI 列表。
    支持 JSON 数组，或以逗号/换行分隔的纯文本。
    """
    if not raw_text:
        return []

    text = raw_text.strip()
    if not text:
        return []

    paper_ids: List[str] = []

    # 优先尝试 JSON 数组格式
    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            paper_ids = [str(item).strip() for item in parsed if str(item).strip()]
    except Exception:
        # 非 JSON 格式时，降级到纯文本分隔解析
        split_items = re.split(r'[\n,;]+', text)
        paper_ids = [item.strip() for item in split_items if item and item.strip()]

    # 去重并保持顺序
    unique_paper_ids: List[str] = []
    seen = set()
    for paper_id in paper_ids:
        if paper_id not in seen:
            seen.add(paper_id)
            unique_paper_ids.append(paper_id)

    return unique_paper_ids


def _extract_summary_from_response(response_text: str) -> Dict[str, Any]:
    """
    从LLM回复中提取总结内容

    Args:
        response_text: LLM的回复文本

    Returns:
        包含各个部分的字典
    """
    result: Dict[str, Any] = {
        'evidence_summary': None,
        'key_findings': None,
        'limitations': None,
        'included_paper_ids': []
    }

    # 提取各个标签的内容
    tags = ['evidence_summary', 'key_findings', 'limitations']
    for tag in tags:
        pattern = rf'<{tag}>(.*?)</{tag}>'
        match = re.search(pattern, response_text, re.DOTALL)
        if match:
            result[tag] = match.group(1).strip()

    # 提取证据综合后保留的论文ID列表（DOI）
    included_paper_ids_match = re.search(r'<included_paper_ids>(.*?)</included_paper_ids>', response_text, re.DOTALL)
    if included_paper_ids_match:
        included_paper_ids_raw = included_paper_ids_match.group(1)
        result['included_paper_ids'] = _parse_included_paper_ids(included_paper_ids_raw)

    return result

def _format_paper_info_by_paper(retrieved_evidence: List[Dict[str, Any]],bias_assessment_results: List[Paper]) -> Dict[str, Any]:
    """
    按论文分组格式化证据评估信息，只包含论文ID、GRADE等级和分级原因(暂时没有分级原因)
    不包含证据上下文，因为证据已经在 evidence_summary 和 key_findings 中列出

    Args:
        bias_assessment_results: 证据评估结果数组
        retrieved_evidence: 检索到的证据列表（用于识别所有论文）

    Returns:
        格式化后的评估信息字符串，按GRADE等级排序，只包含评估信息
    """
    paper_info_dict = {}
    for paper_data in bias_assessment_results:
        paper_id = paper_data.paper_id
        study_design = getattr(paper_data, 'study_design', None)
        grade_final_level = getattr(paper_data, 'grade_final_level', None)
        overall_risk = getattr(paper_data, 'overall_risk', None)

        if grade_final_level is None:
            if study_design == StudyDesign.Clinical_Practice_Guideline:
                grade_final_level = 'N/A'
            else:
                grade_final_level = 'D'
        if study_design is None:
            study_design = StudyDesign.Other_Study_Design

        # 获取overall_risk_reasoning（分级原因）
        overall_risk_reasoning = None
        if hasattr(paper_data, 'overall_risk_evidence') and paper_data.overall_risk_evidence:
            overall_risk_reasoning = paper_data.overall_risk_evidence

        paper_info_dict[paper_id] = {
            'paper_id': paper_id,
            'study_design': study_design,
            'grade_final_level': grade_final_level,
            'overall_risk': overall_risk,
            'overall_risk_reasoning': overall_risk_reasoning
        }

    # GRADE 等级排序
    paper_info_list = sorted(paper_info_dict.values(), key=lambda x: _get_grade_level_order(x['grade_final_level']))
    # 格式化输出（只包含评估信息，不包含证据上下文）
    result_lines = []
    for idx, paper_info in enumerate(paper_info_list):
        paper_id = paper_info['paper_id']
        study_design = paper_info['study_design']
        grade_final_level = paper_info['grade_final_level']
        overall_risk = paper_info['overall_risk']

        result_lines.append(f"\n## Paper {idx + 1}: {paper_id}")
        result_lines.append(f"### Study Design: {study_design}")
        result_lines.append(f"### Grade Final Level: {grade_final_level}")
        if overall_risk:
            result_lines.append(f"### Overall Risk: {overall_risk.value}")

        # 添加分级原因（overall_risk_reasoning）
        overall_risk_reasoning = paper_info.get('overall_risk_reasoning')
        if overall_risk_reasoning:
            result_lines.append(f"### Grade Downgrade Reasoning: {overall_risk_reasoning}")

    return '\n'.join(result_lines)


def _paper_to_dict(paper: Paper) -> Dict[str, Any]:
    """
    将Paper对象转换为字典格式

    Args:
        paper: Paper对象

    Returns:
        包含论文偏倚评估信息的字典
    """
    # 处理study_design
    study_design = None
    if hasattr(paper, 'study_design') and paper.study_design:
        if hasattr(paper.study_design, 'value'):
            study_design = paper.study_design.value
        else:
            study_design = str(paper.study_design)

    # 处理overall_risk
    overall_risk = getattr(paper, 'overall_risk', None)
    if overall_risk and hasattr(overall_risk, 'value'):
        overall_risk = overall_risk.value

    result = {
        'paper_id': paper.paper_id,
        'study_design': study_design,
        'grade_initial_level': getattr(paper, 'grade_initial_level', None),
        'grade_final_level': getattr(paper, 'grade_final_level', None),
        'overall_risk': overall_risk,
    }

    # 添加可选字段
    if hasattr(paper, 'overall_risk_evidence') and paper.overall_risk_evidence:
        result['overall_risk_evidence'] = paper.overall_risk_evidence

    if hasattr(paper, 'bias_detail_result') and paper.bias_detail_result:
        result['bias_detail_result'] = paper.bias_detail_result

    return result


def _query_paper_from_db(db: Session, paper_id: str) -> Paper:
    """
    从数据库查询PaperEntity和PaperBiasDetailEntity，并转换为Paper对象

    Args:
        db: 数据库会话
        paper_id: 论文ID（DOI）

    Returns:
        Paper对象

    Raises:
        ValueError: 如果未找到PaperEntity记录
    """
    try:
        # 查询PaperEntity
        paper_entity = db.query(PaperEntity).filter_by(paper_id=paper_id).first()
        if not paper_entity:
            # Clinical Practice Guideline / Expert Consensus 不会写入 papers_bias_assessment 表，
            # 此处视为指南处理，返回最小 Paper 对象供下游格式化时识别。
            # 注意：Study Protocol 已写入 DB（用于检索阶段过滤），正常情况下不会走到这里。
            logger.warning(
                f"论文 {paper_id} 未在 papers_bias_assessment 表中找到记录，"
                f"视为 Clinical Practice Guideline 处理，跳过 GRADE 分级"
            )
            fallback_paper = Paper(paper_id=paper_id, paper_text="")
            fallback_paper.set_study_design(StudyDesign.Clinical_Practice_Guideline)
            return fallback_paper

        # 创建Paper对象
        paper = Paper(paper_id=paper_entity.paper_id, paper_text="")  # paper_text在数据库中不存在，设为空

        # 设置基本信息
        paper.set_study_design(paper_entity.study_design)
        paper.set_grade_initial_level(paper_entity.grade_initial_level)
        paper.set_grade_final_level(paper_entity.grade_final_level)
        if paper_entity.overall_risk:
            paper.set_overall_risk(paper_entity.overall_risk)
        if paper_entity.overall_risk_reasoning:
            paper.set_overall_risk_evidence(paper_entity.overall_risk_reasoning)

        # 查询PaperBiasDetailEntity（如果存在）
        bias_detail = paper_entity.bias_detail
        if bias_detail:
            # 构建bias_detail_result字典
            bias_detail_result = {}

            # 映射domain名称到数据库字段
            domain_mapping = {
                "randomization_process_question": {
                    "judgement": bias_detail.randomization_process_question_judgement,
                    "reasoning": bias_detail.randomization_process_question_judgement_reasoning
                },
                "intended_intervention": {
                    "judgement": bias_detail.intended_intervention_judgement,
                    "reasoning": bias_detail.intended_intervention_judgement_reasoning
                },
                "missing_outcome": {
                    "judgement": bias_detail.missing_outcome_judgement,
                    "reasoning": bias_detail.missing_outcome_judgement_reasoning
                },
                "measurement_of_the_outcome": {
                    "judgement": bias_detail.measurement_of_the_outcome_judgement,
                    "reasoning": bias_detail.measurement_of_the_outcome_judgement_reasoning
                },
                "selection_of_the_reported_result": {
                    "judgement": bias_detail.selection_of_the_reported_result_judgement,
                    "reasoning": bias_detail.selection_of_the_reported_result_judgement_reasoning
                }
            }

            # 填充各个domain的数据
            for domain, domain_data in domain_mapping.items():
                if domain_data["judgement"]:  # 只包含有judgement的domain
                    bias_detail_result[domain] = {
                        'judgement': domain_data["judgement"],
                        'judgement_reasoning': domain_data["reasoning"] or ''
                    }

            if bias_detail_result:
                paper.set_bias_detail_result(bias_detail_result)

        return paper
    except Exception as e:
        logger.error(f"从数据库查询论文 {paper_id} 时发生错误: {e}")
        return None


def evidence_summary(
    clinical_question: str,
    retrieved_evidence: List[Dict[str, Any]],
    question_pico: Optional[str] = None,
    model_name: str = get_default_llm_model_name(),
    max_retries: int = 3,
    db: Optional[Session] = None
) -> Dict[str, Any]:
    """
    证据总结

    Args:
        clinical_question: 临床问题
        retrieved_evidence: 检索到的证据列表，每个元素是一个字典，包含：
            - Digital Object Identifier: DOI（必需，唯一标识）
            - doc_name: 文档名称
            - PICO_extraction: 论文的PICO信息数组
            - evidence_context: 证据上下文数组，每个元素是一个证据片段（字符串）
        question_pico: 临床问题的PICO信息（可选），格式为字符串，例如：
            "P: [人群描述]; I: [干预措施]; C: [对照措施]; O: [结局指标]"
        max_retries: 最大重试次数，默认3次

    Returns:
        证据总结结果字典，包含：
        - evidence_summary: 综合证据总结（中文）
        - key_findings: 关键发现（中文）
        - limitations: 局限性（中文）
        - evidence_by_paper: 按论文分组的完整证据信息（包含GRADE等级和证据上下文）
        - evidence_assessment_by_paper: 按论文分组的评估信息（只包含ID、GRADE等级和分级原因）
        - bias_assessment_results: 偏倚评估结果列表（每个元素包含论文ID、研究类型、GRADE等级等信息）
        - key_findings_zh: 与 key_findings 相同（下游兼容字段）
        - success: 是否成功
    """
    # 从数据库查询偏倚评估结果
    bias_assessment_results = []
    if db:
        logger.info(f"开始从数据库查询 {len(retrieved_evidence)} 篇论文的偏倚评估结果")
        for evidence in retrieved_evidence:
            # 使用DOI作为唯一标识
            paper_id = evidence.get('Digital Object Identifier')
            if not paper_id:
                error_msg = f"证据记录缺少必需的 'Digital Object Identifier' 字段，无法查询偏倚评估结果: {evidence}"
                logger.error(error_msg)
                raise ValueError(error_msg)

            paper = _query_paper_from_db(db, paper_id)
            bias_assessment_results.append(paper)
            logger.debug(f"成功查询论文 {paper_id} 的偏倚评估结果")
    else:
        error_msg = "未提供数据库会话，无法从数据库查询偏倚评估结果"
        logger.error(error_msg)
        raise ValueError(error_msg)

    # 格式化证据和评估结果
    if bias_assessment_results:
        evidence_by_paper = _format_evidence_by_paper(retrieved_evidence, bias_assessment_results)
        logger.info(f"成功格式化 {len(bias_assessment_results)} 篇论文的证据和评估结果")
    else:
        logger.warning("没有找到任何偏倚评估结果，evidence_by_paper为空")
        evidence_by_paper = ""

    # 获取Prompt模板
    prompt_template = _load_summary_prompt_template()
    # 构建 question_pico 部分
    if question_pico:
        question_pico_section = f"The question's PICO is: {question_pico}"
    else:
        question_pico_section = "Note: The question's PICO information is not provided. Please perform relevance screening based on the paper PICO information available."

    prompt = prompt_template.format(clinical_question=clinical_question, question_pico_section=question_pico_section, evidence_by_paper=evidence_by_paper)

    # 创建LLM客户端
    llm_client = _create_llm_client(model_name=model_name)

    # 调用LLM
    for attempt in range(max_retries):
        try:
            logger.info(f"开始证据总结，第 {attempt + 1} 次尝试...")
            response_text = llm_client.simple_chat(
                message=prompt,
                temperature=0.3,
            )

            # 提取总结内容
            summary_result = _extract_summary_from_response(response_text)

            # 验证是否成功提取
            if summary_result['evidence_summary']:
                if attempt > 0:
                    logger.info(f"证据总结在第 {attempt + 1} 次尝试后成功解析")
                # 格式化评估信息（只包含ID、GRADE等级和分级原因，用于 recommend）
                evidence_assessment_by_paper = ""
                if bias_assessment_results:
                    evidence_assessment_by_paper = _format_paper_info_by_paper(
                        retrieved_evidence,
                        bias_assessment_results
                    )

                # 将偏倚评估结果转换为字典列表
                bias_assessment_dicts = []
                for paper in bias_assessment_results:
                    if paper:  # 确保paper不为None
                        bias_assessment_dicts.append(_paper_to_dict(paper))

                # key_findings 已由主 Prompt 要求直接输出中文；key_findings_zh 与之相同，供下游兼容
                key_findings_zh = summary_result.get('key_findings')

                return {
                    **summary_result,
                    'evidence_by_paper': evidence_by_paper,
                    'evidence_assessment_by_paper': evidence_assessment_by_paper,
                    'bias_assessment_results': bias_assessment_dicts,
                    'key_findings_zh': key_findings_zh,
                    'success': True,
                    'raw_response': response_text
                }
            else:
                logger.warning(
                    f"证据总结第 {attempt + 1} 次尝试解析失败: "
                    f"未找到 evidence_summary 标签"
                )
                if attempt < max_retries - 1:
                    logger.info(f"证据总结准备进行第 {attempt + 2} 次重试...")

        except Exception as e:
            logger.error(f"证据总结第 {attempt + 1} 次尝试时发生错误: {e}")
            if attempt < max_retries - 1:
                logger.info(f"证据总结准备进行第 {attempt + 2} 次重试...")

    # 所有重试都失败
    logger.error(f"证据总结经过 {max_retries} 次重试后仍无法正确解析结果")
    # 即使失败，也返回偏倚评估结果（如果有）
    bias_assessment_dicts = []
    if bias_assessment_results:
        for paper in bias_assessment_results:
            if paper:  # 确保paper不为None
                bias_assessment_dicts.append(_paper_to_dict(paper))

    return {
        'evidence_summary': None,
        'key_findings': None,
        'limitations': None,
        'bias_assessment_results': bias_assessment_dicts,
        'success': False,
        'error_message': "LLM输出内容错误，无法解析证据总结。请检查LLM输出格式是否符合要求。"
    }

def evidence_summary_without_grade(
    clinical_question: str,
    retrieved_evidence: List[Dict[str, Any]],
    question_pico: Optional[str] = None,
    model_name: str = get_default_llm_model_name(),
    max_retries: int = 3,
) -> Dict[str, Any]:
    """
    证据总结，不包含GRADE等级，直接使用召回的数据的证据进行评估

    Args:
        clinical_question: 临床问题
        retrieved_evidence: 检索到的证据列表，每个元素是一个字典，包含：
            - Digital Object Identifier: DOI（必需，唯一标识）
            - doc_name: 文档名称
            - PICO_extraction: 论文的PICO信息数组
            - evidence_context: 证据上下文数组，每个元素是一个证据片段（字符串）
        question_pico: 临床问题的PICO信息（可选），格式为字符串，例如：
            "P: [人群描述]; I: [干预措施]; C: [对照措施]; O: [结局指标]"
        model_name: 模型名称
        max_retries: 最大重试次数，默认3次

    Returns:
        证据总结结果字典，包含：
        - evidence_summary: 综合证据总结
        - key_findings: 关键发现
        - limitations: 局限性
        - evidence_by_paper: 按论文分组的证据信息（不包含GRADE等级）
        - success: 是否成功
    """
    # 格式化证据（不包含评估结果）
    evidence_by_paper = _format_evidence_by_paper_without_grade(retrieved_evidence)
    logger.info(f"成功格式化 {len(retrieved_evidence)} 篇论文的证据")

    # 获取Prompt模板
    prompt_template = _load_summary_without_grade_prompt_template()
    # 构建 question_pico 部分
    if question_pico:
        question_pico_section = f"The question's PICO is: {question_pico}"
    else:
        question_pico_section = "Note: The question's PICO information is not provided. Please perform relevance screening based on the paper PICO information available."

    prompt = prompt_template.format(
        clinical_question=clinical_question,
        question_pico_section=question_pico_section,
        evidence_by_paper=evidence_by_paper
    )

    # 创建LLM客户端
    llm_client = _create_llm_client(model_name=model_name)

    # 调用LLM
    for attempt in range(max_retries):
        try:
            logger.info(f"开始证据总结（无GRADE等级），第 {attempt + 1} 次尝试...")
            response_text = llm_client.simple_chat(
                message=prompt,
                temperature=0.3,
            )

            # 提取总结内容
            summary_result = _extract_summary_from_response(response_text)

            # 验证是否成功提取
            if summary_result['evidence_summary']:
                if attempt > 0:
                    logger.info(f"证据总结（无GRADE等级）在第 {attempt + 1} 次尝试后成功解析")

                return {
                    **summary_result,
                    'evidence_by_paper': evidence_by_paper,
                    'success': True,
                    'raw_response': response_text
                }
            else:
                logger.warning(
                    f"证据总结（无GRADE等级）第 {attempt + 1} 次尝试解析失败: "
                    f"未找到 evidence_summary 标签"
                )
                if attempt < max_retries - 1:
                    logger.info(f"证据总结（无GRADE等级）准备进行第 {attempt + 2} 次重试...")

        except Exception as e:
            logger.error(f"证据总结（无GRADE等级）第 {attempt + 1} 次尝试时发生错误: {e}")
            if attempt < max_retries - 1:
                logger.info(f"证据总结（无GRADE等级）准备进行第 {attempt + 2} 次重试...")

    # 所有重试都失败
    logger.error(f"证据总结（无GRADE等级）经过 {max_retries} 次重试后仍无法正确解析结果")
    return {
        'evidence_summary': None,
        'key_findings': None,
        'limitations': None,
        'evidence_by_paper': evidence_by_paper,
        'success': False,
        'error_message': "LLM输出内容错误，无法解析证据总结。请检查LLM输出格式是否符合要求。"
    }

def _extract_recommendation_from_response(response_text: str) -> Dict[str, str]:
    """
    从LLM回复中提取推荐内容

    Args:
        response_text: LLM的回复文本

    Returns:
        包含各个部分的字典
    """
    result = {
        'recommendation': None,
        'recommendation_strength': None,
        'reasoning': None,
        'citation_xml': None
    }

    # 提取各个标签的内容
    tags = ['recommendation', 'recommendation_strength', 'reasoning']
    for tag in tags:
        pattern = rf'<{tag}>(.*?)</{tag}>'
        match = re.search(pattern, response_text, re.DOTALL)
        if match:
            result[tag] = match.group(1).strip()

    # 提取用于前端跳转的引用 XML
    citation_xml_match = re.search(r'<citation_xml>(.*?)</citation_xml>', response_text, re.DOTALL)
    if citation_xml_match:
        result['citation_xml'] = citation_xml_match.group(1).strip()

    return result


def _extract_paper_sequence_mapping(evidence_assessment_by_paper: str) -> List[Dict[str, str]]:
    """
    从 evidence_assessment_by_paper 文本中提取 Paper 序号到 DOI 的映射。
    """
    mapping: List[Dict[str, str]] = []
    if not evidence_assessment_by_paper:
        return mapping

    matches = re.findall(r'##\s*Paper\s+(\d+):\s*(.+)', evidence_assessment_by_paper)
    for seq, doi in matches:
        seq_str = str(seq).strip()
        doi_str = str(doi).strip()
        if seq_str and doi_str:
            mapping.append({
                "paper_seq": seq_str,
                "doi": doi_str
            })
    return mapping

def _extract_recommendation_without_grade_from_response(response_text: str) -> Dict[str, str]:
    """
    从LLM回复中提取推荐内容（不包含推荐强度）

    Args:
        response_text: LLM的回复文本

    Returns:
        包含推荐意见和理由的字典
    """
    result = {
        'recommendation': None,
        'reasoning': None
    }

    # 提取各个标签的内容
    tags = ['recommendation', 'reasoning']
    for tag in tags:
        pattern = rf'<{tag}>(.*?)</{tag}>'
        match = re.search(pattern, response_text, re.DOTALL)
        if match:
            result[tag] = match.group(1).strip()

    return result

def recommendation_to_chinese(recommendation_result: dict, model_name: str = get_default_llm_model_name()) -> dict:
    """
    将推荐结果整理为面向展示的字段：推荐意见与理由已由主 Prompt 直接输出中文；
    此处仅将 recommendation_strength 从英文枚举映射为中文展示文案。

    Args:
        recommendation_result: 推荐意见结果字典，包含：
            - recommendation: 推荐意见（中文）
            - recommendation_strength: 推荐强度（Strong For, Strong Against, Weak For, Weak Against）
            - reasoning: 推荐理由（中文）
        model_name: 保留参数以兼容旧调用，不再使用

    Returns:
        转换后的推荐意见结果字典：
            - recommendation / reasoning: 与输入相同（中文）
            - recommendation_strength: 中文强度标签
            - recommendation_en / reasoning_en: 空字符串（已不再单独产出英文版）
    """
    _ = model_name
    chinese_result = recommendation_result.copy()

    strength_mapping = {
        'Strong For': '强推荐',
        'Strong Against': '强不推荐',
        'Weak For': '弱推荐',
        'Weak Against': '弱不推荐'
    }
    original_strength = recommendation_result.get('recommendation_strength', '')
    chinese_result['recommendation_strength'] = strength_mapping.get(original_strength, original_strength)

    chinese_result['recommendation_en'] = ''
    chinese_result['reasoning_en'] = ''

    return chinese_result

def recommendation_to_chinese_without_strength(recommendation_result: dict, model_name: str = get_default_llm_model_name()) -> dict:
    """
    无 GRADE 强度场景下，推荐意见与理由已由主 Prompt 直接输出中文；本函数仅做字段整理。

    Args:
        recommendation_result: 含 recommendation、reasoning（均为中文）
        model_name: 保留参数以兼容旧调用，不再使用

    Returns:
        含 recommendation、reasoning；recommendation_en、reasoning_en 为空字符串
    """
    _ = model_name
    chinese_result = recommendation_result.copy()
    chinese_result['recommendation_en'] = ''
    chinese_result['reasoning_en'] = ''
    return chinese_result

def evidence_recommend(
    clinical_question: str,
    evidence_summary_result: Dict[str, Any],
    model_name: str = get_default_llm_model_name(),
    max_retries: int = 3
) -> Dict[str, Any]:
    """
    生成推荐意见

    Args:
        clinical_question: 临床问题
        evidence_summary_result: 证据总结结果，包含：
            - evidence_summary: 综合证据总结（中文）
            - key_findings: 关键发现（中文）
            - limitations: 局限性（中文）
        max_retries: 最大重试次数，默认3次

    Returns:
        推荐结果字典，包含：
        - recommendation: 推荐意见（中文）
        - recommendation_strength: 推荐强度（强推荐/强不推荐/弱推荐/弱不推荐）
        - reasoning: 推荐理由（中文）
        - success: 是否成功
    """
    # 验证输入
    if not evidence_summary_result.get('success'):
        raise ValueError("证据总结未成功完成，无法生成推荐意见")

    # 获取 prompt 模板
    prompt_template = _load_recommendation_prompt_template()
    if not prompt_template:
        raise ValueError("未在 prompt.json 中找到 'recommendation_prompt_template' 字段")

    # 获取论文评估信息（只包含ID、GRADE等级和分级原因，不包含证据上下文）
    # 使用 evidence_summary_result 中的 evidence_assessment_by_paper
    evidence_assessment_by_paper = evidence_summary_result.get('evidence_assessment_by_paper', '')
    if not evidence_assessment_by_paper:
        logger.warning("evidence_summary_result 中未找到 evidence_assessment_by_paper，且未提供 retrieved_evidence，将使用空的论文评估信息")
        raise ValueError("evidence_summary_result 中未找到 evidence_assessment_by_paper，且未提供 retrieved_evidence")

    # 提取 Paper 序号与 DOI 映射，供 LLM 按论文序号添加 XML 引用标签
    paper_sequence_mapping = _extract_paper_sequence_mapping(evidence_assessment_by_paper)
    paper_sequence_mapping_json = json.dumps(paper_sequence_mapping, ensure_ascii=False)

    # 构建 prompt
    prompt = prompt_template.format(
        clinical_question=clinical_question,
        evidence_summary=evidence_summary_result.get('evidence_summary', ''),
        key_findings=evidence_summary_result.get('key_findings', ''),
        limitations=evidence_summary_result.get('limitations', ''),
        evidence_assessment_by_paper=evidence_assessment_by_paper,
        paper_sequence_mapping_json=paper_sequence_mapping_json
    )

    # 调用 LLM
    llm_client = _create_llm_client(model_name=model_name)
    for attempt in range(max_retries):
        try:
            logger.info(f"开始生成推荐意见，第 {attempt + 1} 次尝试...")
            response_text = llm_client.simple_chat(
                message=prompt,
                temperature=0.3,
            )

            # 提取推荐内容
            recommendation_result = _extract_recommendation_from_response(response_text)

            # 验证是否成功提取
            if recommendation_result['recommendation'] and recommendation_result['recommendation_strength']:
                # 验证推荐强度是否有效
                valid_strengths = ['Strong For', 'Strong Against', 'Weak For', 'Weak Against']
                if recommendation_result['recommendation_strength'] not in valid_strengths:
                    logger.warning(
                        f"推荐意见第 {attempt + 1} 次尝试：无效的推荐强度 "
                        f"'{recommendation_result['recommendation_strength']}'，应为 {valid_strengths}"
                    )
                    if attempt < max_retries - 1:
                        logger.info(f"推荐意见准备进行第 {attempt + 2} 次重试...")
                        continue

                if attempt > 0:
                    logger.info(f"推荐意见在第 {attempt + 1} 次尝试后成功解析")

                # 将推荐意见转换为中文
                chinese_result = recommendation_to_chinese(recommendation_result, model_name=model_name)

                return {
                    **chinese_result,
                    'success': True,
                    'raw_response': response_text
                }
            else:
                logger.warning(
                    f"推荐意见第 {attempt + 1} 次尝试解析失败: "
                    f"未找到 recommendation 或 recommendation_strength 标签"
                )
                if attempt < max_retries - 1:
                    logger.info(f"推荐意见准备进行第 {attempt + 2} 次重试...")

        except Exception as e:
            logger.error(f"推荐意见第 {attempt + 1} 次尝试时发生错误: {e}")
            if attempt < max_retries - 1:
                logger.info(f"推荐意见准备进行第 {attempt + 2} 次重试...")

    # 所有重试都失败
    logger.error(f"推荐意见经过 {max_retries} 次重试后仍无法正确解析结果")
    return {
        'recommendation': None,
        'recommendation_strength': None,
        'reasoning': None,
        'success': False,
        'error_message': "LLM输出内容错误，无法解析推荐意见。请检查LLM输出格式是否符合要求。"
    }

def evidence_recommend_without_grade(
    clinical_question: str,
    evidence_summary_result: Dict[str, Any],
    model_name: str = get_default_llm_model_name(),
    max_retries: int = 3
) -> Dict[str, Any]:
    """
    生成推荐意见，不包含GRADE等级，直接使用召回的数据的证据进行评估，偏倚风险结果只会作为参考文献的元数据展示而不参与推理过程

    Args:
        clinical_question: 临床问题
        evidence_summary_result: 证据总结结果，包含：
            - evidence_summary: 综合证据总结（中文）
            - key_findings: 关键发现（中文）
            - limitations: 局限性（中文）
        model_name: 模型名称
        max_retries: 最大重试次数，默认3次

    Returns:
        推荐结果字典，包含：
        - recommendation: 推荐意见（中文）
        - reasoning: 推荐理由（中文）
        - success: 是否成功
    """
    # 验证输入
    if not evidence_summary_result.get('success'):
        raise ValueError("证据总结未成功完成，无法生成推荐意见")

    # 获取 prompt 模板
    prompt_template = _load_recommendation_without_grade_prompt_template()
    if not prompt_template:
        raise ValueError("无法加载推荐意见 prompt 模板")

    # 构建 prompt（不包含 GRADE 评估信息）
    prompt = prompt_template.format(
        clinical_question=clinical_question,
        evidence_summary=evidence_summary_result.get('evidence_summary', ''),
        key_findings=evidence_summary_result.get('key_findings', ''),
        limitations=evidence_summary_result.get('limitations', '')
    )

    # 调用 LLM
    llm_client = _create_llm_client(model_name=model_name)
    for attempt in range(max_retries):
        try:
            logger.info(f"开始生成推荐意见（无GRADE等级），第 {attempt + 1} 次尝试...")
            response_text = llm_client.simple_chat(
                message=prompt,
                temperature=0.3,
            )

            # 提取推荐内容（不包含推荐强度）
            recommendation_result = _extract_recommendation_without_grade_from_response(response_text)

            # 验证是否成功提取
            if recommendation_result['recommendation'] and recommendation_result['reasoning']:
                if attempt > 0:
                    logger.info(f"推荐意见（无GRADE等级）在第 {attempt + 1} 次尝试后成功解析")

                # 将推荐意见转换为中文
                chinese_result = recommendation_to_chinese_without_strength(recommendation_result, model_name=model_name)

                return {
                    **chinese_result,
                    'success': True,
                    'raw_response': response_text
                }
            else:
                logger.warning(
                    f"推荐意见（无GRADE等级）第 {attempt + 1} 次尝试解析失败: "
                    f"未找到 recommendation 或 reasoning 标签"
                )
                if attempt < max_retries - 1:
                    logger.info(f"推荐意见（无GRADE等级）准备进行第 {attempt + 2} 次重试...")

        except Exception as e:
            logger.error(f"推荐意见（无GRADE等级）第 {attempt + 1} 次尝试时发生错误: {e}")
            if attempt < max_retries - 1:
                logger.info(f"推荐意见（无GRADE等级）准备进行第 {attempt + 2} 次重试...")

    # 所有重试都失败
    logger.error(f"推荐意见（无GRADE等级）经过 {max_retries} 次重试后仍无法正确解析结果")
    return {
        'recommendation': None,
        'reasoning': None,
        'success': False,
        'error_message': "LLM输出内容错误，无法解析推荐意见。请检查LLM输出格式是否符合要求。"
    }