import re
from pathlib import Path
from typing import Optional, Tuple, Union, Dict, List, Any
from app.utils.logger import get_logger
from app.models.evidence_entity import StudyDesign, Paper, RCTRisk
from app.utils.llm_config import create_llm_client_from_settings, get_default_llm_model_name
from app.utils.utils.openai_llm import OpenAICompatibleClient
from app.services.rct_bias_assessment import assess_rct_bias

logger = get_logger(__name__)

# Prompt 文件路径
PROMPT_FILE_PATH = Path(__file__).parent / "prompts" / "study_design_recognition.txt"
# Domain reasoning prompt 文件路径
DOMAIN_REASONING_PROMPT_PATH = Path(__file__).parent / "prompts" / "domain_reasoning_template.txt"
# Overall risk reasoning prompt 文件路径
OVERALL_RISK_REASONING_PROMPT_PATH = Path(__file__).parent / "prompts" / "overall_risk_reasoning_template.txt"

# Domain到信号问题prompt文件的映射
DOMAIN_SIGNAL_QUESTION_MAP = {
    "randomization_process_question": Path(__file__).parent / "prompts" / "1randomization_process_question.txt",
    "intended_intervention": Path(__file__).parent / "prompts" / "2intended_intervention.txt",
    "missing_outcome": Path(__file__).parent / "prompts" / "3missing_outcome.txt",
    "measurement_of_the_outcome": Path(__file__).parent / "prompts" / "4measurement_of_the_outcome.txt",
    "selection_of_the_reported_result": Path(__file__).parent / "prompts" / "5selection_of_the_reported_result.txt",
}


def _load_prompt_template() -> str:
    """从 study_design_recognition.txt 加载 prompt 模板"""
    try:
        with open(PROMPT_FILE_PATH, 'r', encoding='utf-8') as f:
            return f.read()
    except FileNotFoundError:
        logger.error(f"Prompt 文件不存在: {PROMPT_FILE_PATH}")
        raise
    except Exception as e:
        logger.error(f"读取 Prompt 文件时发生错误: {e}")
        raise


def _create_llm_client(model_name: str) -> OpenAICompatibleClient:
    """创建LLM客户端"""
    return create_llm_client_from_settings(model_name=model_name)

# GRADE初始等级映射，总共分为四个等级，A B C D
# Systematic Review / Meta-Analysis: 汇总多个一次研究，在循证医学中通常代表最高级别的直接证据，初始等级为 A
# 注意：Clinical Practice Guideline 不参与 GRADE 分级体系，在 assess_single_evidence 中单独处理。
# 注意：Study Protocol 在 assess_single_evidence 中会被直接排除，不参与 GRADE 分级。
GRADE_INITIAL_LEVEL_MAP = {
    StudyDesign.RANDOMIZED_CONTROLLED_TRIAL: 'A',
    StudyDesign.Pre_specified_Subgroup_Analysis: 'A',
    StudyDesign.Systematic_Review_Meta_Analysis: 'A',
    StudyDesign.Post_Hoc_Subgroup_Analysis: 'C',
    StudyDesign.Observational_Study: 'C',
    StudyDesign.Other_Study_Design: 'D'
}

# RCT偏倚风险评估的五个domain key
RCT_BIAS_DOMAIN_KEYS = [
    "randomization_process_question",
    "intended_intervention",
    "missing_outcome",
    "measurement_of_the_outcome",
    "selection_of_the_reported_result"
]

def _extract_study_design(response_text: str) -> Tuple[Optional[StudyDesign], Optional[str]]:
    """
    从 LLM 响应中提取研究设计类型和相关内容

    Args:
        response_text: LLM 的响应文本

    Returns:
        (study_design, related_content) 元组
    """
    try:
        # 提取 <study_design> 标签中的内容
        study_design_match = re.search(r'<study_design>(.*?)</study_design>', response_text, re.DOTALL)
        # 提取 <related_content> 标签中的内容
        related_content_match = re.search(r'<related_content>(.*?)</related_content>', response_text, re.DOTALL)

        study_design_str = study_design_match.group(1).strip() if study_design_match else None
        related_content = related_content_match.group(1).strip() if related_content_match else None

        # 将字符串映射到 StudyDesign 枚举
        study_design = None
        if study_design_str:
            # 尝试匹配枚举值
            for design in StudyDesign:
                if design.value == study_design_str:
                    study_design = design
                    break

        return study_design, related_content
    except Exception as e:
        logger.error(f"解析研究设计时发生错误: {e}")
        return None, None


def _validate_study_design(study_design: Optional[StudyDesign]) -> bool:
    """
    验证研究设计是否有效

    Args:
        study_design: 研究设计枚举值

    Returns:
        是否有效
    """
    return study_design is not None and study_design in StudyDesign


def classify_paper_type(
    context: str,
    model_name: str = get_default_llm_model_name(),
    max_retries: int = 3
) -> dict:
    """
    根据论文类型进行分类

    Args:
        context: 论文片段（需要分类的文本内容）
        model_name: 使用的模型名称，默认为环境变量 LLM_MODEL_NAME
        max_retries: 最大重试次数，默认3次

    Returns:
        分类结果字典，包含：
        - study_design: 研究设计类型(StudyDesign枚举类型)
        - related_content: 支持该结论的相关内容
        - success: 是否成功分类
    """
    # 从文件加载 prompt 模板
    prompt_template = _load_prompt_template()
    if not prompt_template:
        raise ValueError(f"无法加载 prompt 模板: {PROMPT_FILE_PATH}")

    # 格式化 prompt
    prompt = prompt_template.format(context=context)

    # 创建 LLM 客户端
    llm_client = _create_llm_client(model_name)

    # 保存最后一次尝试的原始响应，用于调试
    last_response_text = None
    last_exception = None

    for attempt in range(max_retries):
        try:
            response_text = llm_client.simple_chat(
                message=prompt,
                temperature=0.3,
                max_tokens=2000
            )
            # 保存最后一次的响应
            last_response_text = response_text
            study_design, related_content = _extract_study_design(response_text)

            # 验证研究设计是否有效
            if _validate_study_design(study_design):
                if attempt > 0:
                    logger.info(f"论文分类在第 {attempt + 1} 次尝试后成功解析")
                return {
                    'study_design': study_design,  # 返回枚举类型
                    'related_content': related_content,
                    'success': True
                }
            else:
                logger.warning(
                    f"论文分类第 {attempt + 1} 次尝试解析失败: "
                    f"study_design={study_design.value if study_design else None}, related_content={'存在' if related_content else '缺失'}"
                )
                if attempt < max_retries - 1:
                    logger.info(f"论文分类准备进行第 {attempt + 2} 次重试...")

        except Exception as e:
            last_exception = e
            logger.error(f"论文分类第 {attempt + 1} 次尝试时发生错误: {e}")
            if attempt < max_retries - 1:
                logger.info(f"论文分类准备进行第 {attempt + 2} 次重试...")

    # 所有重试都失败
    logger.error(
        f"论文分类经过 {max_retries} 次重试后仍无法正确解析结果，"
        f"返回失败状态"
    )

    result = {
        'study_design': None,
        'related_content': None,
        'success': False,
        'error_message': "LLM输出内容错误，无法解析研究设计类型。请检查LLM输出格式是否符合要求（应包含<study_design>和<related_content>标签）。"
    }

    # 添加最后一次的原始响应和异常信息，用于调试
    if last_response_text:
        result['last_response'] = last_response_text
        logger.info(f"最后一次LLM响应已保存到结果中，长度: {len(last_response_text)} 字符")

    if last_exception:
        result['last_exception'] = str(last_exception)
        logger.info(f"最后一次异常信息已保存到结果中: {last_exception}")

    return result


def _rct_downgrade_grade(rct_bias_result: dict) -> str:
    """
    证据降级规则，因为只对RCT进行评估，所以目前只需要考虑RCT的降级规则，目前规则：
    1. 检查overall 风险评定结果，对于Low risk of bias，不进行降级（保持A级）
    2. 对于 Some concerns：如果五个域中，有两个或两个以上为Some concerns，则降1级（A -> B），否则保持A级
    3. 对于 High risk of bias：如果五个域中存在两个或者两个以上的 High risk of bias 或者 Some concerns，则降2级（A -> C），否则降1级（A -> B）

    Args:
        rct_bias_result: assess_rct_bias返回的结果字典，包含五个domain的judgement结果和overall_risk

    Returns:
        降级后的证据等级，字符串类型：'A', 'B', 'C', 'D'
    """
    # RCT初始等级为A
    initial_grade = 'A'

    # 从rct_bias_result中获取overall_risk（已经在assess_single_evidence中设置）
    overall_risk = rct_bias_result.get('overall_risk')
    if overall_risk is None:
        logger.warning("rct_bias_result中没有overall_risk字段，无法进行降级，返回初始等级A")
        raise ValueError("rct_bias_result中没有overall_risk字段，无法进行降级，返回初始等级A")

    # 如果overall_risk是字符串，转换为枚举
    if isinstance(overall_risk, str):
        overall_risk = _string_to_rct_risk(overall_risk)

    # 收集所有domain的judgement结果
    judgements = []
    for domain_key in RCT_BIAS_DOMAIN_KEYS:
        domain_result = rct_bias_result.get(domain_key, {})
        judgement = domain_result.get("judgement")
        if judgement:
            # 如果judgement是字符串，转换为枚举
            if isinstance(judgement, str):
                judgement = _string_to_rct_risk(judgement)
            judgements.append(judgement)
        else:
            logger.warning(f"Domain {domain_key} 没有judgement结果，跳过该domain")
            raise ValueError(f"Domain {domain_key} 没有judgement结果，跳过该domain")

    # 统计各个风险等级的数量
    high_risk_count = sum(1 for j in judgements if j == RCTRisk.HIGH_RISK)
    moderate_risk_count = sum(1 for j in judgements if j == RCTRisk.MODERATE_RISK)
    low_risk_count = sum(1 for j in judgements if j == RCTRisk.LOW_RISK)

    # 根据overall_risk和统计结果进行降级
    if overall_risk == RCTRisk.LOW_RISK:
        # Low risk of bias，不进行降级
        return initial_grade  # A

    elif overall_risk == RCTRisk.MODERATE_RISK:
        # Some concerns
        # 如果五个域中，有两个或两个以上为Some concerns，则降1级（A -> C）
        # 否则降1级（A -> B）
        if moderate_risk_count >= 2:
            logger.info(f"Some concerns: {moderate_risk_count}个域为Some concerns，降1级（A -> B）")
            return 'B'
        else:
            logger.info(f"Some concerns: {moderate_risk_count}个域为Some concerns，保持初始等级A")
            return 'A'

    elif overall_risk == RCTRisk.HIGH_RISK:
        # High risk of bias
        # 如果五个域中存在两个或者两个以上的 High risk of bias 或者 Some concerns，则降2级（A -> C）
        # 否则降1级（A -> B）
        high_or_moderate_count = high_risk_count + moderate_risk_count
        if high_or_moderate_count >= 2:
            logger.info(f"High risk of bias: {high_or_moderate_count}个域为High risk或Some concerns，降2级（A -> C）")
            return 'C'
        else:
            logger.info(f"High risk of bias: {high_or_moderate_count}个域为High risk或Some concerns，降1级（A -> B）")
            return 'B'

    else:
        # 未知的风险等级，不降级
        logger.warning(f"未知的overall_risk: {overall_risk}，返回初始等级A")
        raise ValueError(f"未知的overall_risk: {overall_risk}，返回初始等级A")

def _overall_risk_assessment(rct_bias_result: dict) -> RCTRisk:
    """
    最终overall 风险评定

    根据五个domain的偏倚风险评估结果计算整体评估：
    1. 如果五个domain都是Low risk of bias，那么整体返回Low risk of bias
    2. 如果至少有一个High risk of bias，那么整体返回High risk of bias
    3. 如果至少有一个Some concerns但不存在High risk of bias，那么整体返回Some concerns

    Args:
        rct_bias_result: assess_rct_bias返回的结果字典，包含五个domain的judgement结果

    Returns:
        整体偏倚风险评估结果，RCTRisk枚举类型
    """
    # 收集所有domain的judgement结果
    judgements = []
    for domain_key in RCT_BIAS_DOMAIN_KEYS:
        domain_result = rct_bias_result.get(domain_key, {})
        judgement = domain_result.get("judgement")
        if judgement:
            # 如果judgement是字符串，转换为枚举
            if isinstance(judgement, str):
                judgement = _string_to_rct_risk(judgement)
            judgements.append(judgement)
        else:
            logger.warning(f"Domain {domain_key} 没有judgement结果，跳过该domain")
            raise ValueError(f"Domain {domain_key} 没有judgement结果，跳过该domain")

    # 如果没有有效的judgement结果，返回Some concerns（保守估计）
    if not judgements:
        logger.warning("所有domain都没有有效的judgement结果，返回Some concerns")
        raise ValueError("所有domain都没有有效的judgement结果，返回Some concerns")

    # 检查是否有High risk of bias
    has_high_risk = any(judgement == RCTRisk.HIGH_RISK for judgement in judgements)

    # 检查是否所有都是Low risk of bias
    all_low_risk = all(judgement == RCTRisk.LOW_RISK for judgement in judgements)

    # 检查是否有Some concerns
    has_some_concerns = any(judgement == RCTRisk.MODERATE_RISK for judgement in judgements)

    # 根据规则进行判断
    if has_high_risk:
        # 如果至少有一个High risk of bias，整体返回High risk of bias
        logger.info(f"检测到High risk of bias，整体评估为High risk of bias")
        return RCTRisk.HIGH_RISK
    elif all_low_risk:
        # 如果所有都是Low risk of bias，整体返回Low risk of bias
        logger.info(f"所有domain都是Low risk of bias，整体评估为Low risk of bias")
        return RCTRisk.LOW_RISK
    elif has_some_concerns:
        # 如果至少有一个Some concerns但不存在High risk of bias，整体返回Some concerns
        logger.info(f"检测到Some concerns且无High risk of bias，整体评估为Some concerns")
        return RCTRisk.MODERATE_RISK
    else:
        # 默认返回Some concerns（保守估计）
        logger.warning(f"无法确定整体评估结果，默认返回Some concerns。Judgements: {judgements}")
        return RCTRisk.MODERATE_RISK


def _string_to_rct_risk(risk_str: str) -> RCTRisk:
    """
    将字符串转换为RCTRisk枚举

    Args:
        risk_str: 风险字符串

    Returns:
        RCTRisk枚举值

    Raises:
        ValueError: 如果字符串无法匹配任何枚举值
    """
    risk_str = risk_str.strip()
    for risk in RCTRisk:
        if risk.value.lower() == risk_str.lower():
            return risk
    raise ValueError(f"无法将字符串 '{risk_str}' 转换为 RCTRisk 枚举")


def _load_reasoning_prompt_template(prompt_path: Path) -> str:
    """
    加载reasoning prompt模板

    Args:
        prompt_path: prompt文件路径

    Returns:
        prompt模板字符串
    """
    try:
        with open(prompt_path, 'r', encoding='utf-8') as f:
            return f.read()
    except FileNotFoundError:
        logger.error(f"Prompt文件不存在: {prompt_path}")
        raise
    except Exception as e:
        logger.error(f"读取Prompt文件时发生错误: {e}")
        raise


def _format_signal_questions_and_answers(domain: str, responses: List[Dict[str, Any]], signal_questions: str) -> str:
    """
    格式化信号问题和答案，用于生成reasoning

    Args:
        domain: domain名称
        responses: response列表，包含id, answer_code, evidence_quote
        signal_questions: 信号问题文本

    Returns:
        格式化后的文本
    """
    formatted_text = f"## {domain} Signal Questions and Answers\n\n"

    # 首先显示完整的信号问题文本作为参考
    formatted_text += "### Signal Question Definitions\n"
    formatted_text += signal_questions
    formatted_text += "\n\n"

    # 然后显示每个问题的回答
    formatted_text += "### Specific Answers\n"
    for resp in responses:
        question_id = resp.get('id', '')
        answer_code = resp.get('answer_code', '')
        evidence_quote = resp.get('evidence_quote', '')

        formatted_text += f"**Question {question_id}**:\n"
        formatted_text += f"- **Answer Code**: {answer_code}\n"
        formatted_text += f"- **Evidence Quote**: {evidence_quote}\n\n"

    return formatted_text


def _generate_domain_reasoning(
    domain: str,
    judgement: Union[RCTRisk, str],
    responses: List[Dict[str, Any]],
    client: OpenAICompatibleClient,
    model_name: str = get_default_llm_model_name()
) -> str:
    """
    为domain生成reasoning

    Args:
        domain: domain名称
        judgement: 判断结果（RCTRisk枚举或字符串）
        responses: response列表
        client: LLM客户端
        model_name: 模型名称

    Returns:
        reasoning文本
    """
    # 如果judgement是枚举，转换为字符串
    if isinstance(judgement, RCTRisk):
        judgement_str = judgement.value
    else:
        judgement_str = str(judgement)

    # 如果judgement为"Low risk of bias"，直接返回空字符串
    if judgement_str == "Low risk of bias":
        return ""

    # 加载对应的信号问题文件
    signal_question_file = DOMAIN_SIGNAL_QUESTION_MAP.get(domain)
    if not signal_question_file:
        logger.warning(f"未找到domain {domain} 对应的信号问题文件")
        return ""

    try:
        signal_questions = _load_reasoning_prompt_template(signal_question_file)
    except Exception as e:
        logger.error(f"加载domain {domain} 的信号问题文件失败: {e}")
        return ""

    # 格式化信号问题和答案
    formatted_qa = _format_signal_questions_and_answers(domain, responses, signal_questions)

    # 加载domain reasoning prompt模板
    try:
        prompt_template = _load_reasoning_prompt_template(DOMAIN_REASONING_PROMPT_PATH)
    except Exception as e:
        logger.error(f"加载domain reasoning prompt模板失败: {e}")
        return ""

    # 格式化prompt
    prompt = prompt_template.format(
        domain=domain,
        judgement=judgement_str,
        formatted_qa=formatted_qa
    )

    try:
        response = client.simple_chat(
            message=prompt,
            temperature=0.3,
            max_tokens=2000
        )
        return response.strip()
    except Exception as e:
        logger.error(f"生成domain {domain}的reasoning时发生错误: {e}")
        return ""


def _generate_overall_risk_reasoning(
    overall_risk: Union[RCTRisk, str],
    domain_reasonings: Dict[str, str],
    client: OpenAICompatibleClient,
    model_name: str = get_default_llm_model_name()
) -> str:
    """
    生成overall_risk_reasoning

    Args:
        overall_risk: 总体风险评估结果（RCTRisk枚举或字符串）
        domain_reasonings: 各个domain的reasoning字典（只包含非"Low risk of bias"的domain）
        client: LLM客户端
        model_name: 模型名称

    Returns:
        overall_risk_reasoning文本
    """
    # 如果overall_risk是枚举，转换为字符串
    if isinstance(overall_risk, RCTRisk):
        overall_risk_str = overall_risk.value
    else:
        overall_risk_str = str(overall_risk)

    # 如果overall_risk为"Low risk of bias"，直接返回空字符串
    if overall_risk_str == "Low risk of bias":
        return ""

    # 构建domain reasoning文本
    domain_reasoning_text = ""
    for domain, reasoning in domain_reasonings.items():
        if reasoning:  # 只包含非空的reasoning
            domain_reasoning_text += f"### {domain}\n{reasoning}\n\n"

    if not domain_reasoning_text:
        return ""

    # 加载overall risk reasoning prompt模板
    try:
        prompt_template = _load_reasoning_prompt_template(OVERALL_RISK_REASONING_PROMPT_PATH)
    except Exception as e:
        logger.error(f"加载overall risk reasoning prompt模板失败: {e}")
        return ""

    # 格式化prompt
    prompt = prompt_template.format(
        overall_risk=overall_risk_str,
        domain_reasoning_text=domain_reasoning_text
    )

    try:
        response = client.simple_chat(
            message=prompt,
            temperature=0.3,
            max_tokens=2000
        )
        return response.strip()
    except Exception as e:
        logger.error(f"生成overall_risk_reasoning时发生错误: {e}")
        return ""


def _generate_all_reasonings(
    rct_bias_result: Dict[str, Any],
    model_name: str = get_default_llm_model_name()
) -> Tuple[Dict[str, Dict[str, Any]], str]:
    """
    为所有domain生成reasoning，并生成overall_risk_reasoning

    Args:
        rct_bias_result: assess_rct_bias返回的结果字典
        model_name: 使用的模型名称

    Returns:
        (bias_detail_result字典, overall_risk_reasoning字符串) 元组
        bias_detail_result格式符合set_bias_detail_result期望的格式：
        {
            "randomization_process_question": {
                "judgement": "Low risk of bias",
                "judgement_reasoning": "..."
            },
            ...
        }
    """
    # 创建LLM客户端
    client = _create_llm_client(model_name)

    # 存储各个domain的reasoning（用于生成overall_risk_reasoning）
    domain_reasonings = {}

    # 存储符合set_bias_detail_result格式的字典
    bias_detail_result = {}

    # 处理每个domain
    for domain_key in RCT_BIAS_DOMAIN_KEYS:
        domain_result = rct_bias_result.get(domain_key, {})
        if not domain_result:
            continue

        judgement = domain_result.get("judgement")
        if not judgement:
            logger.warning(f"Domain {domain_key} 没有judgement字段")
            continue

        # 将judgement转换为字符串（如果是枚举）
        if isinstance(judgement, RCTRisk):
            judgement_str = judgement.value
        else:
            judgement_str = str(judgement)

        responses = domain_result.get("response", [])
        if not responses:
            logger.warning(f"Domain {domain_key} 没有response字段")
            # 即使没有response，也保存judgement和空的reasoning
            bias_detail_result[domain_key] = {
                'judgement': judgement_str,
                'judgement_reasoning': ''
            }
            continue

        # 生成reasoning
        logger.info(f"为domain {domain_key} 生成reasoning，judgement={judgement_str}")
        reasoning = _generate_domain_reasoning(domain_key, judgement, responses, client, model_name)

        # 将reasoning保存到domain_result中（用于rct_bias_result）
        domain_result['judgement_reasoning'] = reasoning

        # 保存到bias_detail_result中（符合set_bias_detail_result格式）
        bias_detail_result[domain_key] = {
            'judgement': judgement_str,
            'judgement_reasoning': reasoning
        }

        # 如果reasoning不为空，保存到domain_reasonings中（用于生成overall_risk_reasoning）
        if reasoning:
            domain_reasonings[domain_key] = reasoning

    # 生成overall_risk_reasoning
    overall_risk = rct_bias_result.get('overall_risk')
    overall_risk_reasoning = ""
    if overall_risk is not None:
        logger.info(f"生成overall_risk_reasoning，overall_risk={overall_risk}")
        overall_risk_reasoning = _generate_overall_risk_reasoning(overall_risk, domain_reasonings, client, model_name)
        rct_bias_result['overall_risk_reasoning'] = overall_risk_reasoning

    return bias_detail_result, overall_risk_reasoning

def assess_single_evidence(paper: Paper) -> dict:
    """
    评估证据主要流程：
    1. 根据不同论文类型设定初始等级
    2. 针对论文类型选定特定的评估方法(暂时逐个对论文进行评估，也不进行分组)
    """

    # 首先对论文进行分类
    paper_type_result = classify_paper_type(paper.paper_text)
    if not paper_type_result['success']:
        logger.error(f"论文分类失败: {paper_type_result['error_message']}")
        return {
            'success': False,
            'error_message': paper_type_result['error_message']
        }
    paper.set_study_design(paper_type_result['study_design'])
    paper.set_study_design_evidence(paper_type_result['related_content'])

    # 研究方案（Study Protocol）仅描述试验设计，未报告实验结果，不能作为有效证据，直接排除。
    if paper.study_design == StudyDesign.Study_Protocol:
        logger.info(f"论文 {paper.paper_id} 识别为 Study Protocol，不含实验结果，排除该证据")
        return {
            'success': True,
            'paper': paper,
            'is_excluded': True,
            'exclude_reason': '研究方案（Study Protocol）仅描述试验设计，未报告实验结果，不能作为有效证据',
            'bias_detail_result': None,
        }

    # 指南类文献（含专家共识）不进行 GRADE 分级，也不进行偏倚风险评估。
    # 其正文将直接作为已综合的证据文本传入证据综合阶段供参考。
    if paper.study_design == StudyDesign.Clinical_Practice_Guideline:
        logger.info(f"论文 {paper.paper_id} 识别为 Clinical Practice Guideline，跳过 GRADE 分级和偏倚评估")
        return {
            'success': True,
            'paper': paper,
            'is_guideline': True,
            'bias_detail_result': None,
        }

    # 根据论文类型设定初始等级
    paper.set_grade_initial_level(GRADE_INITIAL_LEVEL_MAP[paper.study_design])

    bias_detail_result = None
    # 只对原始 RCT 和事前亚组分析进行 ROB2 偏倚评估。
    # Systematic Review / Meta-Analysis、Observational Study 等均不适用 ROB2 工具。
    if paper.study_design == StudyDesign.RANDOMIZED_CONTROLLED_TRIAL or paper.study_design == StudyDesign.Pre_specified_Subgroup_Analysis:
        rct_bias_result = assess_rct_bias(paper.paper_text)

        # 检查是否有domain处理失败
        # assess_rct_bias返回的是包含五个domain结果的字典，每个domain有自己的success字段
        failed_domains = []
        for domain_key in RCT_BIAS_DOMAIN_KEYS:
            domain_result = rct_bias_result.get(domain_key, {})
            if not domain_result.get("success"):
                failed_domains.append(domain_key)

        if failed_domains:
            error_msg = f"以下domain的RCT偏倚风险评估失败: {', '.join(failed_domains)}"
            logger.error(error_msg)
            # 抛出异常
            raise ValueError(error_msg)

        # 最终 overall 风险评定
        overall_risk = _overall_risk_assessment(rct_bias_result)
        rct_bias_result['overall_risk'] = overall_risk
        logger.info(f"整体偏倚风险评估结果: {overall_risk.value}")

        # 根据overall_risk进行grade降级处理
        grade_final_level = _rct_downgrade_grade(rct_bias_result)
        paper.set_grade_final_level(grade_final_level)
        paper.set_overall_risk(overall_risk)

        # 生成各个domain的reasoning和overall_risk_reasoning
        try:
            bias_detail_result_dict, overall_risk_reasoning = _generate_all_reasonings(rct_bias_result)
            # 将bias_detail_result按照set_bias_detail_result格式存储到paper对象中
            if bias_detail_result_dict:
                paper.set_bias_detail_result(bias_detail_result_dict)
            # 将overall_risk_reasoning设置到paper对象中
            if overall_risk_reasoning:
                paper.set_overall_risk_evidence(overall_risk_reasoning)
            logger.info("成功生成所有domain的reasoning和overall_risk_reasoning，并存储到paper对象中")
        except Exception as e:
            logger.error(f"生成reasoning时发生错误: {e}")
            # 即使生成reasoning失败，也不影响主要流程，继续执行
            import traceback
            traceback.print_exc()

        bias_detail_result = rct_bias_result

    else:
        paper.set_grade_final_level(paper.grade_initial_level)
        bias_detail_result = None

    # 可以扩展Paper类来存储这些结果
    return {
        'success': True,
        'paper': paper,
        'bias_detail_result': bias_detail_result
    }
