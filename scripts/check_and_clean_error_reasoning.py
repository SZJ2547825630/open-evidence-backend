#!/usr/bin/env python3
"""
检查并清理 bias_assessment_results.json 文件中包含"错误"的 reasoning 字段

功能：
1. 检查各domain下的 judgement_reasoning 字段，如果字符串不为空且包含"错误"，则删除该字段
2. 检查 overall_risk_reasoning 字段，如果字符串不为空且包含"错误"，则删除该字段
3. 统计错误数量

删除这些字段是为了方便再次调用 generate_reasoning.py 重新生成。
"""

import json
import sys
import logging
from pathlib import Path
from typing import Dict, Any, List, Tuple

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# 配置文件路径
SCRIPT_DIR = Path(__file__).parent
RESULTS_FILE = SCRIPT_DIR / "data" / "bias_assessment_results.json"

# 五个domain列表
RCT_BIAS_DOMAINS = [
    "randomization_process_question",
    "intended_intervention",
    "missing_outcome",
    "measurement_of_the_outcome",
    "selection_of_the_reported_result"
]


def is_error_reasoning(value: Any) -> bool:
    """
    判断一个值是否为错误的reasoning字段

    Args:
        value: 要检查的值

    Returns:
        True 如果是错误的reasoning（字符串不为空且包含"错误"），False 否则
    """
    if value is None:
        return False

    if not isinstance(value, str):
        return False

    # 去除空白字符后检查
    value = value.strip()

    # 如果为空字符串，返回False
    if not value:
        return False

    # 只匹配明显的错误信息模式，排除医学术语中正常使用"错误"的情况
    error_patterns = [
        "生成reasoning时发生错误",
        "调用LLM失败",
        "无法生成",
        "API错误",
        "请求失败",
        "解析错误",
    ]
    return any(p in value for p in error_patterns)


def check_and_clean_record(record: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, int]]:
    """
    检查并清理单条记录中的错误reasoning字段

    Args:
        record: 单条评估结果记录

    Returns:
        (更新后的记录, 统计信息字典)
    """
    paper_id = record.get('paper_id', 'unknown')
    stats = {
        'judgement_reasoning_errors': 0,
        'overall_risk_reasoning_errors': 0,
        'domains_cleaned': []
    }

    # 检查各domain下的 judgement_reasoning 字段
    bias_detail_result = record.get('bias_detail_result')
    if bias_detail_result and isinstance(bias_detail_result, dict):
        for domain in RCT_BIAS_DOMAINS:
            domain_result = bias_detail_result.get(domain)
            if domain_result and isinstance(domain_result, dict):
                judgement_reasoning = domain_result.get('judgement_reasoning')
                if is_error_reasoning(judgement_reasoning):
                    # 删除该字段
                    del domain_result['judgement_reasoning']
                    stats['judgement_reasoning_errors'] += 1
                    stats['domains_cleaned'].append(f"{paper_id}:{domain}")
                    logger.info(f"删除记录 {paper_id} 的domain {domain} 的错误judgement_reasoning字段")

    # 检查 overall_risk_reasoning 字段
    overall_risk_reasoning = record.get('overall_risk_reasoning')
    if is_error_reasoning(overall_risk_reasoning):
        # 删除该字段
        del record['overall_risk_reasoning']
        stats['overall_risk_reasoning_errors'] += 1
        logger.info(f"删除记录 {paper_id} 的错误overall_risk_reasoning字段")

    return record, stats


def main():
    """主函数"""
    logger.info("=" * 80)
    logger.info("开始检查并清理bias_assessment_results.json中的错误reasoning字段")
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

    # 处理每条记录
    total_stats = {
        'judgement_reasoning_errors': 0,
        'overall_risk_reasoning_errors': 0,
        'total_records_processed': 0,
        'records_with_errors': 0
    }

    for i, record in enumerate(all_results):
        try:
            paper_id = record.get('paper_id', f'record_{i}')
            logger.debug(f"处理第 {i+1}/{len(all_results)} 条记录: {paper_id}")

            updated_record, record_stats = check_and_clean_record(record)
            all_results[i] = updated_record

            # 更新总统计
            total_stats['judgement_reasoning_errors'] += record_stats['judgement_reasoning_errors']
            total_stats['overall_risk_reasoning_errors'] += record_stats['overall_risk_reasoning_errors']
            total_stats['total_records_processed'] += 1

            if record_stats['judgement_reasoning_errors'] > 0 or record_stats['overall_risk_reasoning_errors'] > 0:
                total_stats['records_with_errors'] += 1

        except Exception as e:
            logger.error(f"处理记录 {paper_id} 时发生错误: {e}")
            import traceback
            traceback.print_exc()
            continue

    # 保存更新后的结果
    logger.info(f"\n保存更新后的结果到: {RESULTS_FILE}")
    try:
        with open(RESULTS_FILE, 'w', encoding='utf-8') as f:
            json.dump(all_results, f, ensure_ascii=False, indent=2)
        logger.info("结果已保存")
    except Exception as e:
        logger.error(f"保存结果失败: {e}")
        return 1

    # 打印统计信息
    logger.info("\n" + "=" * 80)
    logger.info("处理完成！")
    logger.info("=" * 80)
    logger.info(f"总记录数: {len(all_results)}")
    logger.info(f"处理的记录数: {total_stats['total_records_processed']}")
    logger.info(f"包含错误的记录数: {total_stats['records_with_errors']}")
    logger.info(f"删除的judgement_reasoning错误字段数: {total_stats['judgement_reasoning_errors']}")
    logger.info(f"删除的overall_risk_reasoning错误字段数: {total_stats['overall_risk_reasoning_errors']}")
    logger.info(f"总计删除的错误字段数: {total_stats['judgement_reasoning_errors'] + total_stats['overall_risk_reasoning_errors']}")

    # 打印到控制台
    print("\n" + "=" * 80)
    print("处理完成！")
    print("=" * 80)
    print(f"总记录数: {len(all_results)}")
    print(f"处理的记录数: {total_stats['total_records_processed']}")
    print(f"包含错误的记录数: {total_stats['records_with_errors']}")
    print(f"删除的judgement_reasoning错误字段数: {total_stats['judgement_reasoning_errors']}")
    print(f"删除的overall_risk_reasoning错误字段数: {total_stats['overall_risk_reasoning_errors']}")
    print(f"总计删除的错误字段数: {total_stats['judgement_reasoning_errors'] + total_stats['overall_risk_reasoning_errors']}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
