#!/usr/bin/env python3
"""
为bias_assessment_results.json中的bias_detail_result补充reasoning字段

逻辑：
1. 对于domain中judgement为"Low risk of bias"的，直接添加judgement_reasoning为空
2. 对于judgement不为"Low risk of bias"的，调用LLM进行详细判断，根据domain从对应的prompt文件读取信号问题
3. 最后进行overall_risk_reasoning的编写
"""

import json
import sys
from pathlib import Path
from typing import Dict, Any, List, Optional

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from app.utils.utils.openai_llm import create_client, OpenAICompatibleClient
from app.utils.logger import get_logger

logger = get_logger(__name__)

# 配置文件路径
SCRIPT_DIR = Path(__file__).parent
RESULTS_FILE = SCRIPT_DIR / "data" / "bias_assessment_results.json"
MODEL_CONFIG_PATH = Path(__file__).parent.parent / "app" / "services" / "model_config.json"

# Domain到prompt文件的映射
DOMAIN_PROMPT_MAP = {
    "randomization_process_question": Path(__file__).parent.parent / "app" / "services" / "prompts" / "1randomization_process_question.txt",
    "intended_intervention": Path(__file__).parent.parent / "app" / "services" / "prompts" / "2intended_intervention.txt",
    "missing_outcome": Path(__file__).parent.parent / "app" / "services" / "prompts" / "3missing_outcome.txt",
    "measurement_of_the_outcome": Path(__file__).parent.parent / "app" / "services" / "prompts" / "4measurement_of_the_outcome.txt",
    "selection_of_the_reported_result": Path(__file__).parent.parent / "app" / "services" / "prompts" / "5selection_of_the_reported_result.txt",
}

# 五个domain列表
RCT_BIAS_DOMAINS = [
    "randomization_process_question",
    "intended_intervention",
    "missing_outcome",
    "measurement_of_the_outcome",
    "selection_of_the_reported_result"
]


def load_model_config() -> dict:
    """从model_config.json加载配置"""
    try:
        with open(MODEL_CONFIG_PATH, 'r', encoding='utf-8') as f:
            return json.load(f)
    except FileNotFoundError:
        logger.error(f"模型配置文件不存在: {MODEL_CONFIG_PATH}")
        raise
    except json.JSONDecodeError as e:
        logger.error(f"模型配置文件格式错误: {e}")
        raise


def create_llm_client(model_name: str = "qwen3-max") -> OpenAICompatibleClient:
    """创建LLM客户端"""
    model_config = load_model_config()
    models = model_config.get('models', {})
    if model_name not in models:
        raise ValueError(f"未在model_config.json中找到模型配置: {model_name}")
    config = models[model_name]
    return create_client(
        api_key=config['api_key'],
        base_url=config['base_url'],
        model=config['model']
    )


def load_prompt_template(file_path: Path) -> str:
    """加载prompt模板文件"""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return f.read()
    except FileNotFoundError:
        logger.error(f"Prompt文件不存在: {file_path}")
        raise


def format_signal_questions_and_answers(domain: str, responses: List[Dict[str, Any]], signal_questions: str) -> str:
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


def generate_domain_reasoning(
    domain: str,
    judgement: str,
    responses: List[Dict[str, Any]],
    client: OpenAICompatibleClient
) -> str:
    """
    为domain生成reasoning

    Args:
        domain: domain名称
        judgement: 判断结果（如"Low risk of bias", "Some concerns", "High risk of bias"）
        responses: response列表
        client: LLM客户端

    Returns:
        reasoning文本
    """
    # 如果judgement为"Low risk of bias"，直接返回空字符串
    if judgement == "Low risk of bias":
        return ""

    # 加载对应的信号问题文件
    prompt_file = DOMAIN_PROMPT_MAP.get(domain)
    if not prompt_file:
        logger.warning(f"未找到domain {domain} 对应的prompt文件")
        return ""

    signal_questions = load_prompt_template(prompt_file)

    # 格式化信号问题和答案
    formatted_qa = format_signal_questions_and_answers(domain, responses, signal_questions)

    # NOTE: 构建prompt，这个为了方便展示，要求强制使用中文，如果是数据集构建则指定为英文
    prompt = f"""You are an expert in clinical trial bias risk assessment. Please generate a detailed reasoning explanation for the bias risk assessment result of this domain based on the following information.

## Domain Information
Domain name: {domain}
Assessment result: {judgement}

## Signal Questions and Answers
{formatted_qa}

## Task Requirements
Please explain in detail why the assessment result for this domain is "{judgement}" based on the answers to the signal questions and evidence quotes above.

Requirements:
1. The reasoning explanation should be clear, professional, and accurate
2. Need to cite specific signal question answers and evidence
3. Explain why these answers led to the "{judgement}" assessment result
4. If the assessment result is "Some concerns", need to specify what concerns exist
5. If the assessment result is "High risk of bias", need to specify what high-risk issues exist
6. Use Chinese for the response
7. The reasoning explanation should be concise but complete, controlled between 200-500 words

Please output the reasoning explanation directly without additional formatting markers."""

    try:
        response = client.simple_chat(
            message=prompt,
            temperature=0.3,
        )
        return response.strip()
    except Exception as e:
        logger.error(f"生成domain {domain}的reasoning时发生错误: {e}")
        return f"生成reasoning时发生错误: {str(e)}"


def generate_overall_risk_reasoning(
    overall_risk: str,
    domain_reasonings: Dict[str, str],
    client: OpenAICompatibleClient
) -> str:
    """
    生成overall_risk_reasoning

    Args:
        overall_risk: 总体风险评估结果
        domain_reasonings: 各个domain的reasoning字典（只包含非"Low risk of bias"的domain）
        client: LLM客户端

    Returns:
        overall_risk_reasoning文本
    """
    # 如果overall_risk为"Low risk of bias"，直接返回空字符串
    if overall_risk == "Low risk of bias":
        return ""

    # 构建prompt
    domain_reasoning_text = ""
    for domain, reasoning in domain_reasonings.items():
        if reasoning:  # 只包含非空的reasoning
            domain_reasoning_text += f"### {domain}\n{reasoning}\n\n"

    if not domain_reasoning_text:
        return ""

    # NOTE: 构建prompt，这个为了方便展示，要求强制使用中文，如果是数据集构建则指定为英文
    prompt = f"""You are an expert in clinical trial bias risk assessment. Please generate an overall risk assessment reasoning explanation (overall_risk_reasoning) based on the bias risk assessment reasoning from each domain below.

## Overall Risk Assessment Result
{overall_risk}

## Assessment Reasoning from Each Domain
{domain_reasoning_text}

## Task Requirements
Please summarize and explain why the overall risk assessment result is "{overall_risk}" based on the assessment reasoning from each domain above.

Requirements:
1. The reasoning explanation should be clear, professional, and accurate
2. Need to synthesize the assessment results from each domain
3. Explain why these domain assessment results led to the "{overall_risk}" overall assessment
4. If the overall assessment is "Some concerns", need to specify which domains the main concerns come from
5. If the overall assessment is "High risk of bias", need to specify which domains the main high-risk issues come from
6. Use Chinese for the response
7. The reasoning explanation should be concise but complete, controlled between 200-400 words

Please output the reasoning explanation directly without additional formatting markers."""

    try:
        response = client.simple_chat(
            message=prompt,
            temperature=0.3,
        )
        return response.strip()
    except Exception as e:
        logger.error(f"生成overall_risk_reasoning时发生错误: {e}")
        return f"生成overall_risk_reasoning时发生错误: {str(e)}"


def process_single_record(record: Dict[str, Any], client: OpenAICompatibleClient) -> Dict[str, Any]:
    """
    处理单条记录，补充reasoning字段

    Args:
        record: 单条评估结果记录
        client: LLM客户端

    Returns:
        更新后的记录
    """
    paper_id = record.get('paper_id', 'unknown')
    logger.info(f"处理记录: {paper_id}")

    bias_detail_result = record.get('bias_detail_result')
    if not bias_detail_result:
        logger.info(f"记录 {paper_id} 没有bias_detail_result，跳过")
        return record

    # 存储各个domain的reasoning
    domain_reasonings = {}

    # 处理每个domain
    for domain in RCT_BIAS_DOMAINS:
        domain_result = bias_detail_result.get(domain)
        if not domain_result:
            continue

        # 检查是否已经有judgement_reasoning字段
        if 'judgement_reasoning' in domain_result:
            logger.info(f"记录 {paper_id} 的domain {domain} 已有judgement_reasoning，跳过")
            # 如果已有reasoning且不为空，保存到domain_reasonings中
            if domain_result.get('judgement_reasoning'):
                domain_reasonings[domain] = domain_result['judgement_reasoning']
            continue

        judgement = domain_result.get('judgement')
        if not judgement:
            logger.warning(f"记录 {paper_id} 的domain {domain} 没有judgement字段")
            continue

        responses = domain_result.get('response', [])
        if not responses:
            logger.warning(f"记录 {paper_id} 的domain {domain} 没有response字段")
            continue

        # 生成reasoning
        logger.info(f"为记录 {paper_id} 的domain {domain} 生成reasoning，judgement={judgement}")
        reasoning = generate_domain_reasoning(domain, judgement, responses, client)
        domain_result['judgement_reasoning'] = reasoning

        # 如果reasoning不为空，保存到domain_reasonings中（用于生成overall_risk_reasoning）
        if reasoning:
            domain_reasonings[domain] = reasoning

    # 生成overall_risk_reasoning
    overall_risk = record.get('overall_risk')
    if overall_risk is not None and 'overall_risk_reasoning' not in record:
        if overall_risk == "Low risk of bias":
            # 对于"Low risk of bias"，直接设置为空字符串
            record['overall_risk_reasoning'] = ""
            logger.info(f"记录 {paper_id} 的overall_risk为Low risk of bias，设置overall_risk_reasoning为空")
        else:
            logger.info(f"为记录 {paper_id} 生成overall_risk_reasoning，overall_risk={overall_risk}")
            overall_risk_reasoning = generate_overall_risk_reasoning(overall_risk, domain_reasonings, client)
            record['overall_risk_reasoning'] = overall_risk_reasoning
    elif 'overall_risk_reasoning' in record:
        logger.info(f"记录 {paper_id} 已有overall_risk_reasoning，跳过")

    return record


def main():
    """主函数"""
    logger.info("=" * 80)
    logger.info("开始为bias_assessment_results.json补充reasoning字段")
    logger.info("=" * 80)

    # 检查文件是否存在
    if not RESULTS_FILE.exists():
        logger.error(f"结果文件不存在: {RESULTS_FILE}")
        return 1

    # 加载结果文件
    logger.info(f"加载结果文件: {RESULTS_FILE}")
    try:
        with open(RESULTS_FILE, 'r', encoding='utf-8') as f:
            all_results = json.load(f)
    except Exception as e:
        logger.error(f"加载结果文件失败: {e}")
        return 1

    if not isinstance(all_results, list):
        logger.error("结果文件格式错误，期望是数组")
        return 1

    logger.info(f"共加载 {len(all_results)} 条记录")

    # 创建LLM客户端
    try:
        client = create_llm_client()
        logger.info("LLM客户端创建成功")
    except Exception as e:
        logger.error(f"创建LLM客户端失败: {e}")
        return 1

    # 处理每条记录
    processed_count = 0
    skipped_count = 0
    error_count = 0

    for i, record in enumerate(all_results):
        try:
            paper_id = record.get('paper_id', f'record_{i}')
            logger.info(f"\n处理第 {i+1}/{len(all_results)} 条记录: {paper_id}")

            updated_record = process_single_record(record, client)
            all_results[i] = updated_record
            processed_count += 1

            # 每处理10条记录保存一次（防止数据丢失）
            if (i + 1) % 10 == 0:
                logger.info(f"已处理 {i+1} 条记录，保存中间结果...")
                with open(RESULTS_FILE, 'w', encoding='utf-8') as f:
                    json.dump(all_results, f, ensure_ascii=False, indent=2)
                logger.info("中间结果已保存")

        except Exception as e:
            logger.error(f"处理记录 {paper_id} 时发生错误: {e}")
            import traceback
            traceback.print_exc()
            error_count += 1
            continue

    # 保存最终结果
    logger.info(f"\n保存最终结果到: {RESULTS_FILE}")
    try:
        with open(RESULTS_FILE, 'w', encoding='utf-8') as f:
            json.dump(all_results, f, ensure_ascii=False, indent=2)
        logger.info("最终结果已保存")
    except Exception as e:
        logger.error(f"保存最终结果失败: {e}")
        return 1

    # 打印统计信息
    logger.info("\n" + "=" * 80)
    logger.info("处理完成！")
    logger.info("=" * 80)
    logger.info(f"总记录数: {len(all_results)}")
    logger.info(f"成功处理: {processed_count}")
    logger.info(f"跳过记录: {skipped_count}")
    logger.info(f"错误记录: {error_count}")

    return 0


if __name__ == "__main__":
    sys.exit(main())

