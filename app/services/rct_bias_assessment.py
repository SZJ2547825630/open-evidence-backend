"""
RCT 偏倚风险评估，Prompt中不需要携带outcome，直接对整篇进行评估
"""

import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from app.utils.logger import get_logger
from app.utils.llm_config import create_llm_client_from_settings, get_default_llm_model_name
from app.utils.utils.openai_llm import OpenAICompatibleClient
from app.models.evidence_entity import RCTRisk
from pathlib import Path
from typing import Dict, Any, List, Tuple, Union, Optional

logger = get_logger(__name__)

def _clean_control_characters(text: str) -> str:
    """
    清理JSON字符串中的控制字符

    JSON标准不允许在字符串值中使用未转义的控制字符（ASCII 0-31），
    除了允许的\n, \r, \t等。此函数会清理这些字符。

    Args:
        text: 需要清理的文本

    Returns:
        清理后的文本
    """
    # 保留允许的控制字符：\n (10), \r (13), \t (9)
    # 移除其他控制字符（ASCII 0-31，除了9, 10, 13）
    # 保留已转义的\n, \r, \t等
    result = []
    i = 0
    while i < len(text):
        char = text[i]
        code = ord(char)

        # 如果是反斜杠，检查是否是转义序列
        if char == '\\' and i + 1 < len(text):
            next_char = text[i + 1]
            # 如果是 JSON 允许的转义字符，保留
            if next_char in ['n', 'r', 't', '\\', '"', '/', 'u', 'b', 'f']:
                result.append(char)
                result.append(next_char)
                i += 2
                continue
            # 非法转义（如 \$ \# \& 等），去掉反斜杠，只保留后面的字符
            result.append(next_char)
            i += 2
            continue

        # 如果是控制字符（ASCII 0-31），但不是允许的\n, \r, \t
        if 0 <= code <= 31 and code not in [9, 10, 13]:
            # 移除这个控制字符
            i += 1
            continue

        # 保留其他字符
        result.append(char)
        i += 1

    return ''.join(result)


def _create_llm_client(model_name: str) -> OpenAICompatibleClient:
    """创建LLM客户端"""
    return create_llm_client_from_settings(model_name=model_name)

# Prompt 通用模板文件路径(不携带outcome)
PROMPT_NORMAL_FILE_PATH = Path(__file__).parent / "prompts" / "rct_domain_signal_normal.txt"
RANDOMIZATION_PROCESS_QUESTION_FILE_PATH = Path(__file__).parent / "prompts" / "1randomization_process_question.txt"
INTENDED_INTERVENTION_FILE_PATH = Path(__file__).parent / "prompts" / "2intended_intervention.txt"
MISSING_OUTCOME_FILE_PATH = Path(__file__).parent / "prompts" / "3missing_outcome.txt"
MEASUREMENT_OF_THE_OUTCOME_FILE_PATH = Path(__file__).parent / "prompts" / "4measurement_of_the_outcome.txt"
SELECTION_OF_THE_REPORTED_RESULT_FILE_PATH = Path(__file__).parent / "prompts" / "5selection_of_the_reported_result.txt"


def _load_prompt_template(file_path: Path) -> str:
    """
    加载prompt模板
    """
    with open(file_path, 'r', encoding='utf-8') as f:
        return f.read()


def _assemble_prompts() -> Dict[str, str]:
    """
    组装五个prompt基础模板

    将normal_prompt中的{signal_questions}替换为对应的信号问题，
    将{example_id_1}和{example_id_2}替换为固定的问题ID
    """
    # 首先加载通用模板
    normal_prompt = _load_prompt_template(PROMPT_NORMAL_FILE_PATH)

    # 定义prompt文件路径、对应的key和固定的问题ID
    prompt_configs = [
        ("randomization_process_question", RANDOMIZATION_PROCESS_QUESTION_FILE_PATH, "1.1", "1.2"),
        ("intended_intervention", INTENDED_INTERVENTION_FILE_PATH, "2.1", "2.2"),
        ("missing_outcome", MISSING_OUTCOME_FILE_PATH, "3.1", "3.2"),
        ("measurement_of_the_outcome", MEASUREMENT_OF_THE_OUTCOME_FILE_PATH, "4.1", "4.2"),
        ("selection_of_the_reported_result", SELECTION_OF_THE_REPORTED_RESULT_FILE_PATH, "5.1", "5.2"),
    ]

    prompts = {}

    for key, file_path, first_id, second_id in prompt_configs:
        # 加载信号问题内容
        signal_question_content = _load_prompt_template(file_path)

        # 替换normal_prompt中的占位符
        assembled_prompt = normal_prompt.replace("{signal_questions}", signal_question_content)
        assembled_prompt = assembled_prompt.replace("{example_id_1}", first_id)
        assembled_prompt = assembled_prompt.replace("{example_id_2}", second_id)

        prompts[key] = assembled_prompt

    return prompts


def _parse_json_response(response_text: str, key: str = "") -> Optional[Any]:
    """
    解析JSON响应，提供多层防护措施

    1. 首先尝试直接解析JSON
    2. 如果失败，尝试从markdown代码块中提取JSON
    3. 如果还失败，使用括号匹配算法提取[]数组（正确处理嵌套结构）
    4. 如果都失败，返回None

    Args:
        response_text: LLM的响应文本
        key: prompt的key，用于日志记录

    Returns:
        解析后的JSON对象，如果解析失败返回None
    """
    # 预处理：清理响应文本
    # 去除BOM字符和前后空白
    response_text = response_text.lstrip('\ufeff').strip()

    # 方法1: 直接尝试解析JSON
    try:
        return json.loads(response_text)
    except json.JSONDecodeError as e:
        # 如果错误是控制字符相关，尝试清理后重新解析
        error_msg = str(e)
        if 'control character' in error_msg.lower() or 'Invalid' in error_msg:
            response_text_cleaned = _clean_control_characters(response_text)
            try:
                return json.loads(response_text_cleaned)
            except json.JSONDecodeError:
                pass

    # 方法2: 尝试从markdown代码块中提取JSON
    # 匹配 ```json ... ``` 或 ``` ... ```
    markdown_patterns = [
        r'```json\s*(\[.*?\]|\{.*?\})\s*```',  # ```json ... ```
        r'```\s*(\[.*?\]|\{.*?\})\s*```',      # ``` ... ```
    ]

    for pattern in markdown_patterns:
        match = re.search(pattern, response_text, re.DOTALL)
        if match:
            try:
                json_str = match.group(1)
                return json.loads(json_str)
            except json.JSONDecodeError as e:
                # 如果错误是控制字符相关，尝试清理后重新解析
                error_msg = str(e)
                if 'control character' in error_msg.lower() or 'Invalid' in error_msg:
                    json_str_cleaned = _clean_control_characters(json_str)
                    try:
                        return json.loads(json_str_cleaned)
                    except json.JSONDecodeError:
                        continue
                continue

    # 方法3: 使用括号匹配算法提取[]之间的内容（数组格式）
    # 查找最外层的 [] 对，正确处理嵌套的JSON结构
    bracket_start = response_text.find('[')
    if bracket_start != -1:
        # 使用计数器匹配最外层的 ]
        bracket_count = 0
        in_string = False
        escape_next = False

        for i in range(bracket_start, len(response_text)):
            char = response_text[i]

            # 处理转义字符
            if escape_next:
                escape_next = False
                continue

            if char == '\\':
                escape_next = True
                continue

            # 处理字符串内的内容
            if char == '"' and not escape_next:
                in_string = not in_string
                continue

            # 只在字符串外处理括号
            if not in_string:
                if char == '[':
                    bracket_count += 1
                elif char == ']':
                    bracket_count -= 1
                    if bracket_count == 0:
                        # 找到匹配的 ]
                        json_str = response_text[bracket_start:i+1]
                        # 清理前后空白字符
                        json_str = json_str.strip()
                        try:
                            return json.loads(json_str)
                        except json.JSONDecodeError as e:
                            # 如果错误是控制字符相关，尝试清理后重新解析
                            error_msg = str(e)
                            if 'control character' in error_msg.lower() or 'Invalid' in error_msg:
                                # 清理控制字符后重试
                                json_str_cleaned = _clean_control_characters(json_str)
                                try:
                                    return json.loads(json_str_cleaned)
                                except json.JSONDecodeError:
                                    pass

                            # 记录详细的错误信息以便调试
                            logger.warning(
                                f"{key} 方法3提取的JSON解析失败: {error_msg}。"
                                f"提取的JSON长度: {len(json_str)}, "
                                f"前200字符: {json_str[:200]}"
                            )
                            # 尝试清理可能的BOM和不可见字符
                            json_str_cleaned = json_str.lstrip('\ufeff').strip()
                            if json_str_cleaned != json_str:
                                try:
                                    return json.loads(json_str_cleaned)
                                except json.JSONDecodeError:
                                    pass
                            break

    # 所有方法都失败
    logger.error(f"{key} JSON解析失败，已尝试所有方法。响应文本长度: {len(response_text)}")
    if len(response_text) < 500:  # 如果响应较短，打印出来便于调试
        logger.error(f"响应内容: {response_text}")
    else:
        # 如果响应较长，打印前500和后200字符
        logger.error(f"响应内容前500字符: {response_text[:500]}")
        logger.error(f"响应内容后200字符: {response_text[-200:]}")
    return None


def _process_single_prompt(
    key: str,
    prompt_template: str,
    context: str,
    model_name: str = get_default_llm_model_name()
) -> Tuple[str, Dict[str, Any]]:
    """
    处理单个prompt并返回结果

    Args:
        key: prompt的key
        prompt_template: prompt模板
        context: 上下文内容
        model_name: 模型名称

    Returns:
        (key, result_dict) 元组
    """
    try:
        # 为每个prompt创建独立的client
        client = _create_llm_client(model_name)

        # 使用 replace 替换 {context}，避免 JSON 中的花括号导致 format() 报错
        prompt = prompt_template.replace("{context}", context)

        # 调用LLM
        logger.info(f"开始处理 {key}...")
        response = client.simple_chat(
            message=prompt,
            temperature=0.3,
        )

        # 尝试解析JSON响应（多层防护）
        parsed_response = _parse_json_response(response, key)

        if parsed_response is not None:
            result = {
                "success": True,
                "success_answer": True,
                "success_parse": True,
                "response": parsed_response,
                "raw_response": response
            }
        else:
            # 解析失败，返回原始响应
            logger.warning(f"{key} 的响应无法解析为JSON，返回原始响应")
            logger.warning(f"原始响应: {response}")
            result = {
                "success": False,
                "success_parse": False,
                "response": None,
                "raw_response": response
            }

        logger.info(f"{key} 处理完成")
        return key, result

    except Exception as e:
        logger.error(f"处理 {key} 时发生错误: {e}")
        return key, {
            "success": False,
            "success_answer": False,
            "success_parse": False,
            "error": str(e),
            "response": None
        }

def rct_1_randomization_process_judgement(answers: list[dict]) -> RCTRisk:
    """
    answers: list[dict]，包含字段 id，answer_code，evidence_quote，其中id为信号问题的id，answer_code为答案代码(NA/Y/PY/PN/N/NI)，evidence_quote为证据引用。
    返回值为偏倚风险评估结果，RCTRisk枚举类型。
    """

    # 判断答案是否合法
    for answer in answers:
        if answer['id'] not in ['1.1', '1.2', '1.3']:
            raise ValueError(f"Invalid answer id: {answer['id']}")
        if answer['answer_code'] not in ['NA', 'Y', 'PY', 'PN', 'N', 'NI']:
            raise ValueError(f"Invalid answer code: {answer['answer_code']}")

    # 创建答案字典，方便查找
    answer_dict = {ans['id']: ans['answer_code'] for ans in answers}

    # 获取各个问题的答案
    q11 = answer_dict.get('1.1', 'NI')  # 分配序列是否随机
    q12 = answer_dict.get('1.2', 'NI')  # 分配序列是否被充分隐藏
    q13 = answer_dict.get('1.3', 'NI')  # 基线差异是否表明随机化过程存在问题

    # 辅助函数：判断答案是否为"是"（Y或PY）
    def is_yes(code):
        return code in ['Y', 'PY']

    # 辅助函数：判断答案是否为"否"（N或PN）
    def is_no(code):
        return code in ['N', 'PN']

    # 判断分配序列是否随机
    # 1.1 = Y/PY 表示随机，N/PN 表示不随机，NI 表示没有信息
    sequence_random = is_yes(q11)
    sequence_not_random = is_no(q11)
    no_info_sequence = q11 == 'NI'

    # 判断分配序列是否被充分隐藏
    # 1.2 = Y/PY 表示充分隐藏，N/PN 表示没有充分隐藏，NI 表示没有信息
    sequence_adequately_concealed = is_yes(q12)
    sequence_not_adequately_concealed = is_no(q12)
    no_info_concealment = q12 == 'NI'

    # 判断基线差异是否表明随机化过程存在问题
    # 1.3 = Y/PY 表示存在问题，N/PN 表示与随机误差兼容（没有问题），NI 表示没有信息
    baseline_suggests_problem = is_yes(q13)
    baseline_compatible_with_chance = is_no(q13)
    no_info_baseline = q13 == 'NI'

    # 判断是否所有问题都没有信息
    all_no_info = (q11 == 'NI' and q12 == 'NI' and q13 == 'NI')

    # 根据算法进行判断（按优先级：High risk > Low risk > Some concerns）

    # ========== High risk of bias 判断 ==========
    # 条件1：分配序列没有被充分隐藏
    # 对应算法：The allocation sequence was not adequately concealed
    high_risk_condition1 = sequence_not_adequately_concealed

    # 条件2：没有关于分配序列隐藏的信息 AND 基线差异表明随机化过程存在问题
    # 对应算法：There is no information about concealment of the allocation sequence
    #          AND Baseline differences between intervention groups suggest a problem with the randomization process
    high_risk_condition2 = (
        no_info_concealment and
        baseline_suggests_problem
    )

    if high_risk_condition1 or high_risk_condition2:
        return RCTRisk.HIGH_RISK

    # ========== Low risk of bias 判断 ==========
    # 条件1：分配序列被充分隐藏
    # 条件2：基线差异与随机误差兼容 OR 没有关于基线不平衡的信息
    # 条件3：分配序列是随机的 OR 没有关于分配序列是否随机的信息
    # 对应算法：The allocation sequence was adequately concealed
    #          AND (Any baseline differences observed between intervention groups appear to be compatible with chance
    #              OR There is no information about baseline imbalances)
    #          AND (The allocation sequence was random
    #              OR There is no information about whether the allocation sequence was random)
    low_risk_condition = (
        sequence_adequately_concealed and
        (baseline_compatible_with_chance or no_info_baseline) and
        (sequence_random or no_info_sequence)
    )

    if low_risk_condition:
        return RCTRisk.LOW_RISK

    # ========== Some concerns 判断 ==========
    # 条件组1：
    # 分配序列被充分隐藏 AND (分配序列不是随机的 OR 基线差异表明随机化过程存在问题)
    # 对应算法：The allocation sequence was adequately concealed
    #          AND (The allocation sequence was not random
    #              OR Baseline differences between intervention groups suggest a problem with the randomization process)
    some_concerns_condition1 = (
        sequence_adequately_concealed and
        (sequence_not_random or baseline_suggests_problem)
    )

    # 条件组2：
    # 没有关于分配序列隐藏的信息 AND 基线差异与随机误差兼容
    # 对应算法：There is no information about concealment of the allocation sequence
    #          AND Any baseline differences observed between intervention groups appear to be compatible with chance
    some_concerns_condition2 = (
        no_info_concealment and
        baseline_compatible_with_chance
    )

    # 条件组3：
    # 没有信息回答任何信号问题
    # 对应算法：There is no information to answer any of the signaling questions
    some_concerns_condition3 = all_no_info

    if some_concerns_condition1 or some_concerns_condition2 or some_concerns_condition3:
        return RCTRisk.MODERATE_RISK

    # 如果以上条件都不满足，默认返回 Some concerns（保守估计，避免遗漏风险）
    return RCTRisk.MODERATE_RISK

def rct_2_intended_intervention_judgement(answers: list[dict]) -> RCTRisk:
    """
    answers: list[dict]，包含字段 id，answer_code，evidence_quote，其中id为信号问题的id，answer_code为答案代码(NA/Y/PY/PN/N/NI)，evidence_quote为证据引用。
    返回值为偏倚风险评估结果，RCTRisk枚举类型。
    """

    # 判断答案是否合法
    for answer in answers:
        if answer['id'] not in ['2.1', '2.2', '2.3', '2.4', '2.5', '2.6', '2.7']:
            raise ValueError(f"Invalid answer id: {answer['id']}")
        if answer['answer_code'] not in ['NA', 'Y', 'PY', 'PN', 'N', 'NI']:
            raise ValueError(f"Invalid answer code: {answer['answer_code']}")

    # 创建答案字典，方便查找
    answer_dict = {ans['id']: ans['answer_code'] for ans in answers}

    # 获取各个问题的答案
    q21 = answer_dict.get('2.1', 'NI')  # 参与者是否知道分组
    q22 = answer_dict.get('2.2', 'NI')  # 护理者和干预实施者是否知道分组
    q23 = answer_dict.get('2.3', 'NI')  # 是否有因试验背景导致的偏离
    q24 = answer_dict.get('2.4', 'NI')  # 这些偏离是否可能影响结果
    q25 = answer_dict.get('2.5', 'NI')  # 偏离是否在组间平衡
    q26 = answer_dict.get('2.6', 'NI')  # 是否使用了适当的分析
    q27 = answer_dict.get('2.7', 'NI')  # 分析失败是否有实质性影响

    # 辅助函数：判断答案是否为"是"（Y或PY）
    def is_yes(code):
        return code in ['Y', 'PY']

    # 辅助函数：判断答案是否为"否"（N或PN）
    def is_no(code):
        return code in ['N', 'PN']

    # 辅助函数：判断是否有信息（不是NI和NA）
    def has_info(code):
        return code not in ['NI', 'NA']

    # 判断参与者、护理者或干预实施者是否知道分组
    # 如果2.1或2.2中任何一个为Y/PY，则认为有人知道分组
    aware_of_groups = is_yes(q21) or is_yes(q22)

    # 判断是否不知道分组（2.1和2.2都是N）
    unaware_of_groups = is_no(q21) and is_no(q22)

    # 判断是否有因试验背景导致的偏离
    # 如果2.3是Y/PY，则有偏离；如果是N/PN或NA，则没有偏离；如果是NI，则没有信息
    # 注意：当2.1和2.2都是N时，2.3应该是NA（不适用），表示没有偏离
    has_deviations = is_yes(q23)
    no_deviations = is_no(q23) or q23 == 'NA'  # NA表示不适用，即没有偏离
    no_info_deviations = q23 == 'NI'  # NI表示没有信息

    # 判断偏离是否可能影响结果
    deviations_affect_outcome = is_yes(q24)
    deviations_not_affect_outcome = is_no(q24) or q24 == 'NA'

    # 判断偏离是否在组间不平衡
    deviations_unbalanced = is_yes(q25)
    deviations_balanced = is_no(q25) or q25 == 'NA'

    # 判断是否使用了适当的分析
    appropriate_analysis = is_yes(q26)
    inappropriate_analysis = is_no(q26) or q26 == 'NI'

    # 判断分析失败是否有实质性影响
    substantial_impact = is_yes(q27)
    not_substantial_impact = is_no(q27) or q27 == 'NA'

    # 根据算法进行判断（按优先级：High risk > Low risk > Some concerns）

    # ========== High risk of bias 判断 ==========
    # 条件1：知道分组 AND 有偏离 AND 影响结果 AND 组间不平衡
    # 对应算法：Participants, carers or people delivering the interventions were aware of intervention groups
    #          AND There were deviations from intended interventions that arose because of the trial context
    #          AND These deviations were likely to have affected the outcome
    #          AND These deviations were unbalanced between the intervention groups
    high_risk_condition1 = (
        aware_of_groups and
        has_deviations and
        deviations_affect_outcome and
        deviations_unbalanced
    )

    # 条件2：分析不当 AND 有实质性影响
    # 对应算法：An appropriate analysis was not used to estimate the effect of assignment to intervention
    #          AND The potential impact of the failure to analyse participants in the group to which they were randomized was substantial
    high_risk_condition2 = (
        inappropriate_analysis and
        substantial_impact
    )

    if high_risk_condition1 or high_risk_condition2:
        return RCTRisk.HIGH_RISK

    # ========== Low risk of bias 判断 ==========
    # 条件1：不知道分组 OR (知道分组 AND 没有偏离)
    # 对应算法：(Participants, carers and people delivering the interventions were unaware of intervention groups during the trial)
    #          OR (Participants, carers or people delivering the interventions were aware of intervention groups during the trial
    #              AND No deviations from intended intervention arose because of the trial context)
    low_risk_condition1 = (
        unaware_of_groups or
        (aware_of_groups and no_deviations)
    )

    # 条件2：使用了适当的分析
    # 对应算法：An appropriate analysis was used to estimate the effect of assignment to intervention
    low_risk_condition2 = appropriate_analysis

    if low_risk_condition1 and low_risk_condition2:
        return RCTRisk.LOW_RISK

    # ========== Some concerns 判断 ==========
    # 条件1：知道分组 AND (没有信息 OR (有偏离 AND (不影响结果 OR 组间平衡)))
    # 对应算法：Participants, carers or people delivering the interventions were aware of intervention groups during the trial
    #          AND (There is no information on whether there were deviations from intended intervention because of the trial context
    #              OR (There were deviations from intended interventions that arose because of the trial context
    #                  AND (These deviations were not likely to have affected the outcome
    #                      OR These deviations were balanced between the intervention groups)))
    some_concerns_condition1 = (
        aware_of_groups and
        (
            no_info_deviations or
            (has_deviations and (deviations_not_affect_outcome or deviations_balanced))
        )
    )

    # 条件2：分析不当 AND 影响不大
    # 对应算法：An appropriate analysis was not used to estimate the effect of assignment to intervention
    #          AND The potential impact of the failure to analyse participants in the group to which they were randomized was not substantial
    some_concerns_condition2 = (
        inappropriate_analysis and
        not_substantial_impact
    )

    if some_concerns_condition1 or some_concerns_condition2:
        return RCTRisk.MODERATE_RISK

    # 如果以上条件都不满足，默认返回 Some concerns（保守估计，避免遗漏风险）
    return RCTRisk.MODERATE_RISK

def rct_3_missing_outcome_judgement(answers: list[dict]) -> RCTRisk:
    """
    answers: list[dict]，包含字段 id，answer_code，evidence_quote，其中id为信号问题的id，answer_code为答案代码(NA/Y/PY/PN/N/NI)，evidence_quote为证据引用。
    返回值为偏倚风险评估结果，RCTRisk枚举类型。
    """

    # 判断答案是否合法
    for answer in answers:
        if answer['id'] not in ['3.1', '3.2', '3.3', '3.4']:
            raise ValueError(f"Invalid answer id: {answer['id']}")
        if answer['answer_code'] not in ['NA', 'Y', 'PY', 'PN', 'N', 'NI']:
            raise ValueError(f"Invalid answer code: {answer['answer_code']}")

    # 创建答案字典，方便查找
    answer_dict = {ans['id']: ans['answer_code'] for ans in answers}

    # 获取各个问题的答案
    q31 = answer_dict.get('3.1', 'NI')  # 数据是否可用于所有或几乎所有随机参与者
    q32 = answer_dict.get('3.2', 'NI')  # 是否有证据表明结果没有被缺失数据偏倚
    q33 = answer_dict.get('3.3', 'NI')  # 缺失是否可能依赖于真实值
    q34 = answer_dict.get('3.4', 'NI')  # 缺失是否很可能依赖于真实值

    # 辅助函数：判断答案是否为"是"（Y或PY）
    def is_yes(code):
        return code in ['Y', 'PY']

    # 辅助函数：判断答案是否为"否"（N或PN）
    def is_no(code):
        return code in ['N', 'PN']

    # 判断数据是否可用于所有或几乎所有参与者
    # 3.1 = Y/PY 表示有数据，N/PN/NI 表示没有数据或没有信息
    data_available = is_yes(q31)
    data_not_available = is_no(q31) or q31 == 'NI'

    # 判断是否有证据表明结果没有被缺失数据偏倚
    # 3.2 = Y/PY 表示有证据，N/PN/NI 表示没有证据或没有信息
    # 注意：如果3.1是Y/PY，则3.2应该是NA（不适用）
    has_evidence_not_biased = is_yes(q32)
    no_evidence_not_biased = is_no(q32) or q32 == 'NI'

    # 判断缺失是否可能依赖于真实值
    # 3.3 = Y/PY/NI 表示可能依赖，N/PN 表示不可能依赖
    # 注意：如果3.2是Y/PY或NA，则3.3应该是NA（不适用）
    could_depend_on_true_value = is_yes(q33) or q33 == 'NI'
    could_not_depend_on_true_value = is_no(q33)

    # 判断缺失是否很可能依赖于真实值
    # 3.4 = Y/PY 表示很可能依赖，N/PN 表示不太可能依赖
    # 注意：如果3.3是N/PN或NA，则3.4应该是NA（不适用）
    likely_depend_on_true_value = is_yes(q34)
    not_likely_depend_on_true_value = is_no(q34)

    # 根据算法进行判断（按优先级：Low risk > High risk > Some concerns）
    # 注意：这里Low risk优先级最高，因为它是"OR"条件，只要满足一个即可

    # ========== Low risk of bias 判断 ==========
    # 条件1：数据可用于所有或几乎所有参与者
    # 对应算法：outcome data were available for all, or nearly all, randomized participants
    low_risk_condition1 = data_available

    # 条件2：有证据表明结果没有被缺失数据偏倚
    # 对应算法：There is evidence that the result was not biased by missing outcome data
    low_risk_condition2 = has_evidence_not_biased

    # 条件3：缺失不可能依赖于真实值
    # 对应算法：Missingness in the outcome could not depend on its true value
    low_risk_condition3 = could_not_depend_on_true_value

    # 满足任一条件即为Low risk
    if low_risk_condition1 or low_risk_condition2 or low_risk_condition3:
        return RCTRisk.LOW_RISK

    # ========== High risk of bias 判断 ==========
    # 条件1：数据不可用于所有或几乎所有参与者
    # 条件2：没有证据表明结果没有被缺失数据偏倚
    # 条件3：缺失可能依赖于真实值
    # 条件4：缺失很可能依赖于真实值
    # 对应算法：outcome data were not available for all, or nearly all, randomized participants
    #          AND There is not evidence that the result was not biased by missing outcome data
    #          AND Missingness in the outcome could depend on its true value
    #          AND It is likely that missingness in the outcome depended on its true value
    high_risk_condition = (
        data_not_available and
        no_evidence_not_biased and
        could_depend_on_true_value and
        likely_depend_on_true_value
    )

    if high_risk_condition:
        return RCTRisk.HIGH_RISK

    # ========== Some concerns 判断 ==========
    # 条件1：数据不可用于所有或几乎所有参与者
    # 条件2：没有证据表明结果没有被缺失数据偏倚
    # 条件3：缺失可能依赖于真实值
    # 条件4：缺失不太可能依赖于真实值
    # 对应算法：outcome data were not available for all, or nearly all, randomized participants
    #          AND There is not evidence that the result was not biased by missing outcome data
    #          AND Missingness in the outcome could depend on its true value
    #          AND It is not likely that missingness in the outcome depended on its true value
    some_concerns_condition = (
        data_not_available and
        no_evidence_not_biased and
        could_depend_on_true_value and
        not_likely_depend_on_true_value
    )

    if some_concerns_condition:
        return RCTRisk.MODERATE_RISK

    # 如果以上条件都不满足，默认返回 Some concerns（保守估计，避免遗漏风险）
    return RCTRisk.MODERATE_RISK


def rct_4_measurement_of_the_outcome_judgement(answers: list[dict]) -> RCTRisk:
    """
    answers: list[dict]，包含字段 id，answer_code，evidence_quote，其中id为信号问题的id，answer_code为答案代码(NA/Y/PY/PN/N/NI)，evidence_quote为证据引用。
    返回值为偏倚风险评估结果，RCTRisk枚举类型。
    """

    # 判断答案是否合法
    for answer in answers:
        if answer['id'] not in ['4.1', '4.2', '4.3', '4.4', '4.5']:
            raise ValueError(f"Invalid answer id: {answer['id']}")
        if answer['answer_code'] not in ['NA', 'Y', 'PY', 'PN', 'N', 'NI']:
            raise ValueError(f"Invalid answer code: {answer['answer_code']}")

    # 创建答案字典，方便查找
    answer_dict = {ans['id']: ans['answer_code'] for ans in answers}

    # 获取各个问题的答案
    q41 = answer_dict.get('4.1', 'NI')  # 测量方法是否不适当
    q42 = answer_dict.get('4.2', 'NI')  # 测量或确定结果是否可能在干预组之间不同
    q43 = answer_dict.get('4.3', 'NI')  # 结果评估者是否知道参与者接受的干预
    q44 = answer_dict.get('4.4', 'NI')  # 结果评估是否可能受到对接受的干预的了解的影响
    q45 = answer_dict.get('4.5', 'NI')  # 结果评估是否很可能受到对接受的干预的了解的影响

    # 辅助函数：判断答案是否为"是"（Y或PY）
    def is_yes(code):
        return code in ['Y', 'PY']

    # 辅助函数：判断答案是否为"否"（N或PN）
    def is_no(code):
        return code in ['N', 'PN']

    # 判断测量方法是否不适当
    # 4.1 = Y/PY 表示不适当，N/PN 表示适当，NI 表示没有信息
    method_inappropriate = is_yes(q41)
    method_not_inappropriate = is_no(q41)

    # 判断测量或确定结果是否可能在干预组之间不同
    # 4.2 = Y/PY 表示可能不同，N/PN 表示没有不同，NI 表示没有信息
    measurement_differed = is_yes(q42)
    measurement_not_differed = is_no(q42)
    no_info_measurement = q42 == 'NI'

    # 判断结果评估者是否知道参与者接受的干预
    # 4.3 = Y/PY/NI 表示知道或没有信息，N/PN 表示不知道
    # 注意：如果4.1和4.2不是N/PN/NI，则4.3应该是NA（不适用）
    assessors_aware = is_yes(q43) or q43 == 'NI'
    assessors_unaware = is_no(q43)

    # 判断结果评估是否可能受到对接受的干预的了解的影响
    # 4.4 = Y/PY/NI 表示可能受影响，N/PN 表示不可能受影响
    # 注意：如果4.3不是Y/PY/NI，则4.4应该是NA（不适用）
    could_be_influenced = is_yes(q44) or q44 == 'NI'
    could_not_be_influenced = is_no(q44)

    # 判断结果评估是否很可能受到对接受的干预的了解的影响
    # 4.5 = Y/PY 表示很可能受影响，N/PN 表示不太可能受影响
    # 注意：如果4.4不是Y/PY/NI，则4.5应该是NA（不适用）
    likely_influenced = is_yes(q45)
    unlikely_influenced = is_no(q45)

    # 根据算法进行判断（按优先级：High risk > Low risk > Some concerns）

    # ========== High risk of bias 判断 ==========
    # 条件1：测量方法不适当
    # 对应算法：the method of measuring the outcome was inappropriate
    high_risk_condition1 = method_inappropriate

    # 条件2：测量或确定结果可能在干预组之间不同
    # 对应算法：The measurement or ascertainment of the outcome could have differed between intervention groups
    high_risk_condition2 = measurement_differed

    # 条件3：结果评估很可能受到对接受的干预的了解的影响
    # 对应算法：It is likely that assessment of the outcome was influenced by knowledge of the intervention received
    high_risk_condition3 = likely_influenced

    # 满足任一条件即为High risk
    if high_risk_condition1 or high_risk_condition2 or high_risk_condition3:
        return RCTRisk.HIGH_RISK

    # ========== Low risk of bias 判断 ==========
    # 条件1：测量方法不是不适当的
    # 条件2：测量或确定结果在干预组之间没有差异
    # 条件3：结果评估者不知道参与者接受的干预 OR 结果评估不可能受到对接受的干预的了解的影响
    # 对应算法：the method of measuring the outcome was not inappropriate
    #          AND The measurement or ascertainment of the outcome did not differ between intervention groups
    #          AND (The outcome assessors were unaware of the intervention received by study participants
    #              OR The assessment of the outcome could not have been influenced by knowledge of the intervention received)
    low_risk_condition = (
        method_not_inappropriate and
        measurement_not_differed and
        (assessors_unaware or could_not_be_influenced)
    )

    if low_risk_condition:
        return RCTRisk.LOW_RISK

    # ========== Some concerns 判断 ==========
    # 条件组1：
    # 测量方法不是不适当的 AND 测量或确定结果在干预组之间没有差异
    # AND 结果评估可能受到对接受的干预的了解的影响 AND 结果评估不太可能受到对接受的干预的了解的影响
    # 对应算法：the method of measuring the outcome was not inappropriate
    #          AND The measurement or ascertainment of the outcome did not differ between intervention groups
    #          AND The assessment of the outcome could have been influenced by knowledge of the intervention received
    #          AND It is unlikely that assessment of the outcome was influenced by knowledge of intervention received
    some_concerns_condition1 = (
        method_not_inappropriate and
        measurement_not_differed and
        could_be_influenced and
        unlikely_influenced
    )

    # 条件组2：
    # 测量方法不是不适当的 AND 没有关于测量或确定结果是否可能在干预组之间不同的信息
    # AND (结果评估者不知道参与者接受的干预 OR 结果评估不可能受到对接受的干预的了解的影响)
    # 对应算法：The method of measuring the outcome was not inappropriate
    #          AND There is no information on whether the measurement or ascertainment of the outcome could have differed between intervention groups
    #          AND (The outcome assessors were unaware of the intervention received by study participants
    #              OR The assessment of the outcome could not have been influenced by knowledge of the intervention received)
    some_concerns_condition2 = (
        method_not_inappropriate and
        no_info_measurement and
        (assessors_unaware or could_not_be_influenced)
    )

    if some_concerns_condition1 or some_concerns_condition2:
        return RCTRisk.MODERATE_RISK

    # 如果以上条件都不满足，默认返回 Some concerns（保守估计，避免遗漏风险）
    return RCTRisk.MODERATE_RISK


def rct_5_selection_of_the_reported_result_judgement(answers: list[dict]) -> RCTRisk:
    """
    answers: list[dict]，包含字段 id，answer_code，evidence_quote，其中id为信号问题的id，answer_code为答案代码(NA/Y/PY/PN/N/NI)，evidence_quote为证据引用。
    返回值为偏倚风险评估结果，RCTRisk枚举类型。
    """

    # 判断答案是否合法
    for answer in answers:
        if answer['id'] not in ['5.1', '5.2', '5.3']:
            raise ValueError(f"Invalid answer id: {answer['id']}")
        if answer['answer_code'] not in ['NA', 'Y', 'PY', 'PN', 'N', 'NI']:
            raise ValueError(f"Invalid answer code: {answer['answer_code']}")

    # 创建答案字典，方便查找
    answer_dict = {ans['id']: ans['answer_code'] for ans in answers}

    # 获取各个问题的答案
    q51 = answer_dict.get('5.1', 'NI')  # 数据是否按照预先指定的计划分析
    q52 = answer_dict.get('5.2', 'NI')  # 结果是否可能从多个合格的结果测量中选择
    q53 = answer_dict.get('5.3', 'NI')  # 结果是否可能从多个合格的数据分析中选择

    # 辅助函数：判断答案是否为"是"（Y或PY）
    def is_yes(code):
        return code in ['Y', 'PY']

    # 辅助函数：判断答案是否为"否"（N或PN）
    def is_no(code):
        return code in ['N', 'PN']

    # 判断数据是否按照预先指定的计划分析
    # 5.1 = Y/PY 表示按照计划分析，N/PN/NI 表示未按照计划分析或没有信息
    analysed_according_to_plan = is_yes(q51)
    not_analysed_according_to_plan = is_no(q51) or q51 == 'NI'

    # 判断结果是否可能从多个合格的结果测量中选择
    # 5.2 = Y/PY 表示很可能被选择，N/PN 表示不太可能被选择，NI 表示没有信息
    likely_selected_from_measurements = is_yes(q52)
    unlikely_selected_from_measurements = is_no(q52)
    no_info_measurements = q52 == 'NI'

    # 判断结果是否可能从多个合格的数据分析中选择
    # 5.3 = Y/PY 表示很可能被选择，N/PN 表示不太可能被选择，NI 表示没有信息
    likely_selected_from_analyses = is_yes(q53)
    unlikely_selected_from_analyses = is_no(q53)
    no_info_analyses = q53 == 'NI'

    # 根据算法进行判断（按优先级：High risk > Low risk > Some concerns）

    # ========== High risk of bias 判断 ==========
    # 条件1：结果很可能从多个合格的结果测量中选择
    # 对应算法：The result being assessed is likely to have been selected, on the basis of the results,
    #          from multiple eligible outcome measurements (e.g. scales, definitions, time points) within the outcome domain
    high_risk_condition1 = likely_selected_from_measurements

    # 条件2：结果很可能从多个合格的数据分析中选择
    # 对应算法：The result being assessed is likely to have been selected, on the basis of the results,
    #          from multiple eligible analyses of the data
    high_risk_condition2 = likely_selected_from_analyses

    # 满足任一条件即为High risk
    if high_risk_condition1 or high_risk_condition2:
        return RCTRisk.HIGH_RISK

    # ========== Low risk of bias 判断 ==========
    # 条件1：数据按照预先指定的计划分析，该计划在未盲结果数据可用之前完成
    # 条件2：结果不太可能从多个合格的结果测量中选择
    # 条件3：报告的结果数据不太可能从多个合格的数据分析中选择
    # 对应算法：the data were analysed in accordance with a pre-specified plan that was finalised before unblinded outcome data were available for analysis
    #          AND The result being assessed is unlikely to have been selected, on the basis of the results,
    #          from multiple eligible outcome measurements (e.g. scales, definitions, time points) within the outcome domain
    #          AND Reported outcome data are unlikely to have been selected, on the basis of the results,
    #          from multiple eligible analyses of the data
    low_risk_condition = (
        analysed_according_to_plan and
        unlikely_selected_from_measurements and
        unlikely_selected_from_analyses
    )

    if low_risk_condition:
        return RCTRisk.LOW_RISK

    # ========== Some concerns 判断 ==========
    # 条件组1：
    # 数据未按照预先指定的计划分析 AND 结果不太可能从多个合格的结果测量中选择
    # AND 结果不太可能从多个合格的数据分析中选择
    # 对应算法：The data were not analysed in accordance with a pre-specified plan that was finalised before unblinded outcome data were available for analysis
    #          AND The result being assessed is unlikely to have been selected, on the basis of the results,
    #          from multiple eligible outcome measurements (e.g. scales, definitions, time points) within the outcome domain
    #          AND The result being assessed is unlikely to have been selected, on the basis of the results,
    #          from multiple eligible analyses of the data
    some_concerns_condition1 = (
        not_analysed_according_to_plan and
        unlikely_selected_from_measurements and
        unlikely_selected_from_analyses
    )

    # 条件组2：
    # 没有关于结果是否可能从多个合格的结果测量和数据分析中选择的信息
    # 对应算法：There is no information on whether the result being assessed is likely to have been selected,
    #          on the basis of the results, from multiple eligible outcome measurements (e.g. scales, definitions, time points)
    #          within the outcome domain AND from multiple eligible analyses of the data
    some_concerns_condition2 = (
        no_info_measurements or no_info_analyses
    )

    if some_concerns_condition1 or some_concerns_condition2:
        return RCTRisk.MODERATE_RISK

    # 如果以上条件都不满足，默认返回 Some concerns（保守估计，避免遗漏风险）
    return RCTRisk.MODERATE_RISK


def assess_rct_bias(context: str, model_name: str = get_default_llm_model_name()) -> Dict[str, Any]:
    """
    RCT 偏倚风险评估（并行处理五个prompt）

    Args:
        context: 论文上下文内容
        model_name: 使用的模型名称，默认为环境变量 LLM_MODEL_NAME

    Returns:
        包含五个评估域结果的字典
    """
    # 组装所有prompt
    prompts = _assemble_prompts()

    # 使用线程池并行处理
    results = {}

    with ThreadPoolExecutor(max_workers=5) as executor:
        # 提交所有任务
        future_to_key = {
            executor.submit(
                _process_single_prompt,
                key,
                prompt_template,
                context,
                model_name
            ): key
            for key, prompt_template in prompts.items()
        }

        # 收集结果
        for future in as_completed(future_to_key):
            key = future_to_key[future]
            try:
                result_key, result = future.result()
                results[result_key] = result
            except Exception as e:
                logger.error(f"获取 {key} 的结果时发生错误: {e}")
                results[key] = {
                    "success": False,
                    "error": str(e),
                    "response": None
                }

    logger.info(f"所有prompt处理完成，成功: {sum(1 for r in results.values() if r.get('success'))}/5")

    # 根据不同的domain调用相应的判断函数
    domain_judgement_map = {
        "randomization_process_question": rct_1_randomization_process_judgement,
        "intended_intervention": rct_2_intended_intervention_judgement,
        "missing_outcome": rct_3_missing_outcome_judgement,
        "measurement_of_the_outcome": rct_4_measurement_of_the_outcome_judgement,
        "selection_of_the_reported_result": rct_5_selection_of_the_reported_result_judgement,
    }

    # 为每个domain计算偏倚风险评估结果
    for domain_key, result in results.items():
        if result.get("success_parse") and result.get("response"):
            try:
                # 提取answers列表
                answers = result.get("response")

                # 确保answers是列表格式
                if isinstance(answers, list):
                    # 调用对应的判断函数
                    judgement_func = domain_judgement_map.get(domain_key)
                    if judgement_func:
                        judgement_result = judgement_func(answers)
                        result["judgement"] = judgement_result
                        logger.info(f"{domain_key} 偏倚风险评估结果: {judgement_result.value}")
                    else:
                        logger.warning(f"未找到 {domain_key} 对应的判断函数")
                        result["judgement"] = None
                else:
                    logger.warning(f"{domain_key} 的响应不是列表格式，无法进行判断")
                    result["judgement"] = None
            except Exception as e:
                logger.error(f"计算 {domain_key} 偏倚风险评估结果时发生错误: {e}")
                result["judgement"] = None
                result["judgement_error"] = str(e)
        else:
            logger.warning(f"{domain_key} 的响应解析失败，无法进行偏倚风险评估")
            result["judgement"] = None

    return results