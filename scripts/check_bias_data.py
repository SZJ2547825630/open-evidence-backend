#!/usr/bin/env python3
"""
统计和筛选偏倚风险评估结果中的失败项目

成功的项目需要满足：
1. 不包含 error 字段
2. study_design 不为空
3. grade_initial_level 不为空
4. grade_final_level 不为空

对于 grade_initial_level 为 A 或 B 的项目，还需要进行严格审核：
- 检查 bias_detail_result 字段中五个 domain 下的 success, success_answer, success_parse 是否都是 true

不满足上述条件的项目将被视为失败项目并保存到单独的文件中。
"""

import json
from pathlib import Path
from typing import Dict, List, Any, Tuple, Optional

# 五个 RCT 偏倚评估 domain
RCT_BIAS_DOMAINS = [
    "randomization_process_question",
    "intended_intervention",
    "missing_outcome",
    "measurement_of_the_outcome",
    "selection_of_the_reported_result"
]

# 配置文件路径
SCRIPT_DIR = Path(__file__).parent
METADATA_FILE = SCRIPT_DIR / "data" / "all_papers_metadata.json"
RESULTS_FILE = SCRIPT_DIR / "data" / "bias_assessment_results.json"
FAILED_RESULTS_FILE = SCRIPT_DIR / "data" / "bias_assessment_results_failed.json"
UNPROCESSED_FILE = SCRIPT_DIR / "data" / "bias_assessment_results_unprocessed.json"


# 不参与 GRADE 分级的研究类型：指南/专家共识不需要 GRADE，Study Protocol 被排除
SKIP_GRADE_STUDY_DESIGNS = {'Clinical Practice Guideline', 'Study Protocol'}


def is_successful(result: Dict[str, Any]) -> bool:
    """
    判断一个结果是否为成功项目（基础检查）

    Args:
        result: 单个评估结果字典

    Returns:
        True 如果成功，False 如果失败
    """
    # 检查是否包含 error 字段
    if 'error' in result:
        return False

    # 检查 study_design 是否为空
    study_design = result.get('study_design')
    if not study_design or (isinstance(study_design, str) and not study_design.strip()):
        return False

    # 指南和 Study Protocol 不需要 GRADE 字段，只要有 study_design 即视为成功
    if isinstance(study_design, str) and study_design.strip() in SKIP_GRADE_STUDY_DESIGNS:
        return True

    # 检查 grade_initial_level 是否为空
    grade_initial_level = result.get('grade_initial_level')
    if grade_initial_level is None or (isinstance(grade_initial_level, str) and not grade_initial_level.strip()):
        return False

    # 检查 grade_final_level 是否为空
    grade_final_level = result.get('grade_final_level')
    if grade_final_level is None or (isinstance(grade_final_level, str) and not grade_final_level.strip()):
        return False

    return True


def strictly_validate_bias_detail(result: Dict[str, Any]) -> Tuple[bool, Optional[str]]:
    """
    严格审核 bias_detail_result 字段

    对于 grade_initial_level 为 C 或 D 的级别可以直接跳过。
    对于其他初始等级（A 或 B），需要检查 bias_detail_result 字段中五个 domain 下的
    success, success_answer, success_parse 是否都是 true。

    Args:
        result: 单个评估结果字典

    Returns:
        (是否通过审核, 失败原因描述)
    """
    # 指南和 Study Protocol 不需要偏倚评估，直接跳过（优先于 grade 检查）
    study_design = result.get('study_design', '')
    if isinstance(study_design, str) and study_design.strip() in SKIP_GRADE_STUDY_DESIGNS:
        return True, None

    grade_initial_level = result.get('grade_initial_level')
    if not grade_initial_level:
        return False, "grade_initial_level 为空，无法进行审核"

    # 标准化 grade_initial_level
    if isinstance(grade_initial_level, str):
        grade_initial_level = grade_initial_level.strip().upper()

    # 对于 C、D 或 N/A 级别，直接跳过审核
    if grade_initial_level in ['C', 'D', 'N/A']:
        return True, None

    # 只有 RCT 才需要 5 domain 偏倚评估，其他类型（SR/MA、Subgroup 等）没有 bias_detail 是正常的
    study_design = result.get('study_design', '')
    if isinstance(study_design, str) and study_design.strip() != 'Randomized Controlled Trial':
        return True, None

    # 对于 RCT，需要检查 bias_detail_result
    bias_detail_result = result.get('bias_detail_result')

    if not bias_detail_result:
        return False, f"RCT 的 bias_detail_result 为空"

    if not isinstance(bias_detail_result, dict):
        return False, f"RCT 的 bias_detail_result 不是字典类型"

    # 检查五个 domain
    failed_domains = []
    for domain in RCT_BIAS_DOMAINS:
        domain_result = bias_detail_result.get(domain)

        if not domain_result:
            failed_domains.append(f"{domain} (缺失)")
            continue

        if not isinstance(domain_result, dict):
            failed_domains.append(f"{domain} (类型错误)")
            continue

        # 检查三个字段是否都是 true
        success = domain_result.get('success')
        success_answer = domain_result.get('success_answer')
        success_parse = domain_result.get('success_parse')

        # 收集该 domain 的所有失败字段
        domain_failures = []
        if success is not True:
            domain_failures.append(f"success={success}")
        if success_answer is not True:
            domain_failures.append(f"success_answer={success_answer}")
        if success_parse is not True:
            domain_failures.append(f"success_parse={success_parse}")

        if domain_failures:
            failed_domains.append(f"{domain} ({', '.join(domain_failures)})")

    if failed_domains:
        return False, f"以下 domain 未通过审核: {', '.join(failed_domains)}"

    return True, None


def analyze_results() -> tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, int]]:
    """
    分析结果文件，分离成功和失败的项目

    对于基础检查通过的项目，还会进行严格审核：
    - grade_initial_level 为 C 或 D 的，直接跳过严格审核
    - grade_initial_level 为 A 或 B 的，需要检查 bias_detail_result 字段

    Returns:
        (成功项目列表, 失败项目列表, 统计信息字典)
    """
    # 加载结果文件
    if not RESULTS_FILE.exists():
        raise FileNotFoundError(f"结果文件不存在: {RESULTS_FILE}")

    with open(RESULTS_FILE, 'r', encoding='utf-8') as f:
        all_results = json.load(f)

    if not isinstance(all_results, list):
        raise ValueError(f"结果文件格式错误，期望是数组，实际是: {type(all_results)}")

    # 分离成功和失败的项目
    successful_results = []
    failed_results = []
    strict_validation_failed = []  # 严格审核失败的项目

    for result in all_results:
        # 首先进行基础检查
        if not is_successful(result):
            failed_results.append(result)
            continue

        # 基础检查通过，进行严格审核
        is_valid, validation_reason = strictly_validate_bias_detail(result)
        if not is_valid:
            # 严格审核失败，添加到失败列表，并记录失败原因
            result['error'] = f"严格审核失败: {validation_reason}"
            failed_results.append(result)
            strict_validation_failed.append(result)
        else:
            successful_results.append(result)

    # 统计信息
    stats = {
        'total': len(all_results),
        'successful': len(successful_results),
        'failed': len(failed_results),
        'success_rate': len(successful_results) / len(all_results) * 100 if all_results else 0,
        'strict_validation_failed': len(strict_validation_failed)
    }

    return successful_results, failed_results, stats


def get_failure_reason(result: Dict[str, Any]) -> str:
    """
    获取失败原因

    Args:
        result: 失败的结果字典

    Returns:
        失败原因描述
    """
    reasons = []

    if 'error' in result:
        reasons.append(f"包含错误: {result['error']}")

    study_design = result.get('study_design')
    if not study_design or (isinstance(study_design, str) and not study_design.strip()):
        reasons.append("study_design 为空")

    grade_initial_level = result.get('grade_initial_level')
    if grade_initial_level is None or (isinstance(grade_initial_level, str) and not grade_initial_level.strip()):
        reasons.append("grade_initial_level 为空")

    grade_final_level = result.get('grade_final_level')
    if grade_final_level is None or (isinstance(grade_final_level, str) and not grade_final_level.strip()):
        reasons.append("grade_final_level 为空")

    return "; ".join(reasons) if reasons else "未知原因"


def normalize_value(value: Any) -> Any:
    """
    标准化值用于比较（处理 None 和空字符串）

    Args:
        value: 要标准化的值

    Returns:
        标准化后的值
    """
    if value is None:
        return None
    if isinstance(value, str):
        return value.strip() if value.strip() else None
    return value


def matches_failed_item(result: Dict[str, Any], failed_item: Dict[str, Any]) -> bool:
    """
    判断结果项是否匹配失败项

    Args:
        result: 结果文件中的项目
        failed_item: 失败文件中的项目

    Returns:
        True 如果匹配，False 如果不匹配
    """
    # 标准化值
    result_paper_id = normalize_value(result.get('paper_id'))
    result_title = normalize_value(result.get('title'))
    failed_paper_id = normalize_value(failed_item.get('paper_id'))
    failed_title = normalize_value(failed_item.get('title'))
    failed_error = normalize_value(failed_item.get('error'))

    # 比较 paper_id 和 title
    if result_paper_id != failed_paper_id or result_title != failed_title:
        return False

    # 如果有 error 字段，需要比较 error
    if 'error' in failed_item:
        result_error = normalize_value(result.get('error'))
        if result_error != failed_error:
            return False

    return True


def remove_failed_items_from_results() -> Dict[str, int]:
    """
    从结果文件中删除失败的项目

    Returns:
        统计信息字典，包含删除的项目数量等信息
    """
    # 加载失败结果文件
    if not FAILED_RESULTS_FILE.exists():
        raise FileNotFoundError(f"失败结果文件不存在: {FAILED_RESULTS_FILE}")

    with open(FAILED_RESULTS_FILE, 'r', encoding='utf-8') as f:
        failed_results = json.load(f)

    if not isinstance(failed_results, list):
        raise ValueError(f"失败结果文件格式错误，期望是数组，实际是: {type(failed_results)}")

    # 加载原始结果文件
    if not RESULTS_FILE.exists():
        raise FileNotFoundError(f"结果文件不存在: {RESULTS_FILE}")

    with open(RESULTS_FILE, 'r', encoding='utf-8') as f:
        all_results = json.load(f)

    if not isinstance(all_results, list):
        raise ValueError(f"结果文件格式错误，期望是数组，实际是: {type(all_results)}")

    # 按 paper_id 删除匹配的项目
    failed_paper_ids = {normalize_value(item.get('paper_id')) for item in failed_results}
    original_count = len(all_results)
    remaining_results = []
    removed_count = 0

    for result in all_results:
        if normalize_value(result.get('paper_id')) in failed_paper_ids:
            removed_count += 1
        else:
            remaining_results.append(result)

    # 保存更新后的结果文件
    with open(RESULTS_FILE, 'w', encoding='utf-8') as f:
        json.dump(remaining_results, f, ensure_ascii=False, indent=2)

    stats = {
        'original_count': original_count,
        'removed_count': removed_count,
        'remaining_count': len(remaining_results)
    }

    return stats


def find_unprocessed_papers() -> List[Dict[str, Any]]:
    """
    对比原文件和结果文件，找出未处理的论文

    Returns:
        未处理的论文列表
    """
    # 加载原文件
    if not METADATA_FILE.exists():
        raise FileNotFoundError(f"元数据文件不存在: {METADATA_FILE}")

    with open(METADATA_FILE, 'r', encoding='utf-8') as f:
        all_metadata = json.load(f)

    if not isinstance(all_metadata, list):
        raise ValueError(f"元数据文件格式错误，期望是数组，实际是: {type(all_metadata)}")

    # 加载结果文件，获取所有已处理的 paper_id
    processed_paper_ids = set()
    if RESULTS_FILE.exists():
        with open(RESULTS_FILE, 'r', encoding='utf-8') as f:
            all_results = json.load(f)
        if isinstance(all_results, list):
            for result in all_results:
                paper_id = result.get('paper_id')
                if paper_id:
                    processed_paper_ids.add(paper_id.strip())

    # 找出未处理的论文
    unprocessed_papers = []
    for paper in all_metadata:
        paper_id = paper.get("Digital Object Identifier")
        # 如果论文没有 Digital Object Identifier，或者不在已处理的列表中，则视为未处理
        if not paper_id or not paper_id.strip() or paper_id.strip() not in processed_paper_ids:
            unprocessed_papers.append(paper)

    return unprocessed_papers


def remove_empty_doi_from_metadata() -> Dict[str, int]:
    """
    从元数据文件中删除 Digital Object Identifier 字段为空的元素

    Returns:
        统计信息字典，包含删除的项目数量等信息
    """
    # 加载元数据文件
    if not METADATA_FILE.exists():
        raise FileNotFoundError(f"元数据文件不存在: {METADATA_FILE}")

    with open(METADATA_FILE, 'r', encoding='utf-8') as f:
        all_metadata = json.load(f)

    if not isinstance(all_metadata, list):
        raise ValueError(f"元数据文件格式错误，期望是数组，实际是: {type(all_metadata)}")

    # 过滤掉 Digital Object Identifier 为空的元素
    original_count = len(all_metadata)
    filtered_metadata = []
    removed_count = 0

    for paper in all_metadata:
        doi = paper.get("Digital Object Identifier")
        # 如果 DOI 存在且不为空（去除空白字符后），则保留
        if doi and isinstance(doi, str) and doi.strip():
            filtered_metadata.append(paper)
        else:
            removed_count += 1

    # 保存更新后的元数据文件
    with open(METADATA_FILE, 'w', encoding='utf-8') as f:
        json.dump(filtered_metadata, f, ensure_ascii=False, indent=2)

    stats = {
        'original_count': original_count,
        'removed_count': removed_count,
        'remaining_count': len(filtered_metadata)
    }

    return stats


def remove_duplicate_paper_ids() -> Dict[str, int]:
    """
    检查并移除结果文件中重复的 paper_id，只保留第一个出现的

    Returns:
        统计信息字典，包含原始项目数、删除的重复项目数、剩余项目数等信息
    """
    # 加载结果文件
    if not RESULTS_FILE.exists():
        raise FileNotFoundError(f"结果文件不存在: {RESULTS_FILE}")

    with open(RESULTS_FILE, 'r', encoding='utf-8') as f:
        all_results = json.load(f)

    if not isinstance(all_results, list):
        raise ValueError(f"结果文件格式错误，期望是数组，实际是: {type(all_results)}")

    # 用于跟踪已见过的 paper_id
    seen_paper_ids = set()
    deduplicated_results = []
    removed_count = 0
    duplicate_paper_ids = []

    for result in all_results:
        paper_id = result.get('paper_id')

        # 标准化 paper_id（去除空白字符）
        if paper_id is not None:
            if isinstance(paper_id, str):
                normalized_paper_id = paper_id.strip()
            else:
                normalized_paper_id = str(paper_id).strip()
        else:
            normalized_paper_id = None

        # 如果 paper_id 为空或 None，直接保留（不视为重复）
        if not normalized_paper_id:
            deduplicated_results.append(result)
            continue

        # 检查是否已见过该 paper_id
        if normalized_paper_id in seen_paper_ids:
            removed_count += 1
            duplicate_paper_ids.append(normalized_paper_id)
        else:
            seen_paper_ids.add(normalized_paper_id)
            deduplicated_results.append(result)

    # 保存更新后的结果文件
    with open(RESULTS_FILE, 'w', encoding='utf-8') as f:
        json.dump(deduplicated_results, f, ensure_ascii=False, indent=2)

    stats = {
        'original_count': len(all_results),
        'removed_count': removed_count,
        'remaining_count': len(deduplicated_results),
        'unique_paper_ids': len(seen_paper_ids),
        'duplicate_paper_ids': list(set(duplicate_paper_ids))  # 去重后的重复 paper_id 列表
    }

    return stats


def main():
    """主函数"""
    print("=" * 80)
    print("开始分析偏倚风险评估结果...")
    print("=" * 80)

    try:
        # 分析结果
        successful_results, failed_results, stats = analyze_results()

        # 打印统计信息
        print(f"\n统计结果:")
        print(f"  总计: {stats['total']} 个项目")
        print(f"  成功: {stats['successful']} 个项目 ({stats['success_rate']:.2f}%)")
        print(f"  失败: {stats['failed']} 个项目 ({100 - stats['success_rate']:.2f}%)")
        if stats.get('strict_validation_failed', 0) > 0:
            print(f"  其中严格审核失败: {stats['strict_validation_failed']} 个项目")

        # 保存失败的项目
        if failed_results:
            with open(FAILED_RESULTS_FILE, 'w', encoding='utf-8') as f:
                json.dump(failed_results, f, ensure_ascii=False, indent=2)
            print(f"\n失败项目已保存到: {FAILED_RESULTS_FILE}")

            # 打印失败原因统计
            print("\n失败原因统计:")
            failure_reasons = {}
            for result in failed_results:
                reason = get_failure_reason(result)
                failure_reasons[reason] = failure_reasons.get(reason, 0) + 1

            for reason, count in sorted(failure_reasons.items(), key=lambda x: x[1], reverse=True):
                print(f"  {reason}: {count} 个项目")

            # 从结果文件中删除失败的项目
            print("\n" + "-" * 80)
            print("从结果文件中删除失败的项目...")
            print("-" * 80)
            try:
                removal_stats = remove_failed_items_from_results()
                print(f"\n删除操作完成:")
                print(f"  原始项目数: {removal_stats['original_count']}")
                print(f"  删除项目数: {removal_stats['removed_count']}")
                print(f"  剩余项目数: {removal_stats['remaining_count']}")
                print(f"结果文件已更新: {RESULTS_FILE}")
            except Exception as e:
                print(f"\n删除操作失败: {e}")
                import traceback
                traceback.print_exc()
        else:
            print("\n没有失败的项目！")

        # 检查并移除重复的 paper_id
        print("\n" + "-" * 80)
        print("检查并移除重复的 paper_id...")
        print("-" * 80)
        try:
            deduplication_stats = remove_duplicate_paper_ids()
            print(f"\n去重操作完成:")
            print(f"  原始项目数: {deduplication_stats['original_count']}")
            print(f"  删除重复项目数: {deduplication_stats['removed_count']}")
            print(f"  剩余项目数: {deduplication_stats['remaining_count']}")
            print(f"  唯一 paper_id 数: {deduplication_stats['unique_paper_ids']}")
            if deduplication_stats['duplicate_paper_ids']:
                print(f"  重复的 paper_id 数量: {len(deduplication_stats['duplicate_paper_ids'])}")
                print(f"  重复的 paper_id 示例（前10个）: {deduplication_stats['duplicate_paper_ids'][:10]}")
            print(f"结果文件已更新: {RESULTS_FILE}")
        except Exception as e:
            print(f"\n去重操作失败: {e}")
            import traceback
            traceback.print_exc()

        # 对比原文件，找出未处理的项目
        print("\n" + "-" * 80)
        print("对比原文件，查找未处理的项目...")
        print("-" * 80)
        unprocessed_papers = find_unprocessed_papers()

        if unprocessed_papers:
            with open(UNPROCESSED_FILE, 'w', encoding='utf-8') as f:
                json.dump(unprocessed_papers, f, ensure_ascii=False, indent=2)
            print(f"\n未处理项目统计:")
            print(f"  未处理: {len(unprocessed_papers)} 个项目")
            print(f"未处理项目已保存到: {UNPROCESSED_FILE}")

            # 统计未处理的原因
            no_doi_count = sum(1 for p in unprocessed_papers if not p.get("Digital Object Identifier") or not p.get("Digital Object Identifier").strip())
            has_doi_count = len(unprocessed_papers) - no_doi_count
            print(f"  其中没有 DOI: {no_doi_count} 个项目")
            print(f"  有 DOI 但未处理: {has_doi_count} 个项目")
        else:
            print("\n所有项目都已处理！")

        print("\n" + "=" * 80)
        print("分析完成！")
        print("=" * 80)

    except Exception as e:
        print(f"\n错误: {e}")
        import traceback
        traceback.print_exc()
        return 1

    return 0


if __name__ == "__main__":
    exit(main())
