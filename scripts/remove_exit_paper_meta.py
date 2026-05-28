#!/usr/bin/env python3
"""
读取 reliable_research.json 和 summary_of_evidence.json 两个文件，查看有哪些论文已经在articles_metadata_1111_output.json中出现过了，
将已经存在的直接去除掉，保留没有处理过的数据
"""

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import List, Dict, Any, Set, Tuple


def load_json_file(file_path: Path) -> List[Dict[str, Any]]:
    """加载JSON文件"""
    if not file_path.exists():
        print(f"❌ 错误: 文件 {file_path} 不存在")
        return []

    print(f"📖 正在读取文件: {file_path}")
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        print(f"✅ 成功读取 {len(data)} 条记录")
        return data
    except json.JSONDecodeError as e:
        print(f"❌ JSON解析错误: {e}")
        return []
    except Exception as e:
        print(f"❌ 读取文件时出错: {e}")
        return []


def save_json_file(data: List[Dict[str, Any]], file_path: Path):
    """保存JSON文件"""
    print(f"💾 正在保存文件: {file_path}")
    try:
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print(f"✅ 成功保存 {len(data)} 条记录到 {file_path}")
    except Exception as e:
        print(f"❌ 保存文件时出错: {e}")


def get_dois(articles: List[Dict[str, Any]]) -> Set[str]:
    """从文章列表中提取所有Digital Object Identifier (DOI)的集合"""
    dois = set()
    for article in articles:
        doi = article.get("Digital Object Identifier")
        if doi:
            # 转换为字符串并去除首尾空格以确保一致性
            doi_str = str(doi).strip()
            if doi_str:  # 确保不是空字符串
                dois.add(doi_str)
    return dois


def find_missing_dois(articles: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    查找缺失 Digital Object Identifier (DOI) 的文章

    Args:
        articles: 文章列表

    Returns:
        缺失 DOI 的文章列表
    """
    missing_dois = []
    for article in articles:
        doi = article.get("Digital Object Identifier")
        if not doi or not str(doi).strip():
            missing_dois.append(article)
    return missing_dois


def find_duplicated_dois(articles: List[Dict[str, Any]]) -> Dict[str, int]:
    """
    查找文章列表中重复的 Digital Object Identifier (DOI) 并统计每个重复 DOI 出现的次数

    Args:
        articles: 文章列表

    Returns:
        字典，键为重复的 DOI，值为出现次数
    """
    # 提取所有 DOI
    dois = []
    for article in articles:
        doi = article.get("Digital Object Identifier")
        if doi:
            doi_str = str(doi).strip()
            if doi_str:  # 确保不是空字符串
                dois.append(doi_str)

    # 统计每个 DOI 出现的次数
    doi_counter = Counter(dois)

    # 找出出现不止一次的 DOI
    duplicated_dois = {doi: count for doi, count in doi_counter.items() if count > 1}

    return duplicated_dois


def remove_internal_duplicates(articles: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], int]:
    """
    移除文章列表内部重复的 Digital Object Identifier (DOI)，对于每个重复的 DOI 保留第一条记录

    Args:
        articles: 文章列表

    Returns:
        (去重后的文章列表, 移除的重复记录数量)
    """
    # 按 DOI 分组文章
    doi_groups = defaultdict(list)
    articles_without_doi = []

    for idx, article in enumerate(articles):
        doi = article.get("Digital Object Identifier")
        if doi:
            doi_str = str(doi).strip()
            if doi_str:  # 确保不是空字符串
                doi_groups[doi_str].append((idx, article))
            else:
                # DOI 为空字符串，视为缺失
                articles_without_doi.append(article)
        else:
            # 没有 DOI 的文章也保留
            articles_without_doi.append(article)

    # 统计重复情况
    duplicated_count = 0
    kept_articles = []

    # 对于每个 DOI，保留第一条记录
    for doi, group in doi_groups.items():
        if len(group) > 1:
            # 有重复，保留第一条
            duplicated_count += len(group) - 1
            kept_articles.append(group[0][1])  # 保留第一条
        else:
            # 没有重复，直接保留
            kept_articles.append(group[0][1])

    # 合并没有 DOI 的文章
    kept_articles.extend(articles_without_doi)

    return kept_articles, duplicated_count


def filter_new_articles(
    updated_articles: List[Dict[str, Any]],
    existing_dois: Set[str]
) -> Tuple[List[Dict[str, Any]], int]:
    """过滤出不在已处理列表中的新文章（基于 DOI）"""
    new_articles = []
    removed_count = 0

    for article in updated_articles:
        doi = article.get("Digital Object Identifier")
        if doi:
            doi_str = str(doi).strip()
            if doi_str and doi_str in existing_dois:
                removed_count += 1
                continue

        new_articles.append(article)

    return new_articles, removed_count


def main():
    """主函数"""
    # 获取脚本所在目录
    script_dir = Path(__file__).parent
    data_dir = script_dir / "data"

    # 文件路径
    reliable_research_file = data_dir / "guideline_reference_classified" / "reliable_research.json"
    summary_of_evidence_file = data_dir / "guideline_reference_classified" / "summary_of_evidence.json"
    existing_file = data_dir / "articles_metadata_1111_output.json"
    output_file = data_dir / "articles_metadata_updated_filtered.json"

    print("=" * 80)
    print("开始处理论文去重任务")
    print("=" * 80)
    print()

    # 1. 读取已处理的文章列表
    print("步骤 1: 读取已处理的文章列表")
    existing_articles = load_json_file(existing_file)
    if not existing_articles:
        print("❌ 无法读取已处理文章列表，程序退出")
        return

    existing_dois = get_dois(existing_articles)
    print(f"📊 已处理文章数量: {len(existing_articles)}")
    print(f"📊 已处理DOI数量: {len(existing_dois)}")
    print()

    # 2. 读取待处理的新文章列表（从两个文件读取并合并）
    print("步骤 2: 读取待处理的新文章列表")
    print("  2.1: 读取 reliable_research.json")
    reliable_research_articles = load_json_file(reliable_research_file)
    if not reliable_research_articles:
        print("⚠️  警告: reliable_research.json 文件为空或无法读取")

    print("  2.2: 读取 summary_of_evidence.json")
    summary_of_evidence_articles = load_json_file(summary_of_evidence_file)
    if not summary_of_evidence_articles:
        print("⚠️  警告: summary_of_evidence.json 文件为空或无法读取")

    # 合并两个文件的数据
    updated_articles = reliable_research_articles + summary_of_evidence_articles

    if not updated_articles:
        print("❌ 无法读取待处理文章列表（两个文件都为空或无法读取），程序退出")
        return

    original_count = len(updated_articles)  # 保存原始数量
    print(f"📊 reliable_research.json 文章数量: {len(reliable_research_articles)}")
    print(f"📊 summary_of_evidence.json 文章数量: {len(summary_of_evidence_articles)}")
    print(f"📊 合并后待处理文章数量: {original_count}")
    print()

    # 2.5. 检测缺失 DOI 的项目
    print("步骤 2.5: 检测缺失 Digital Object Identifier (DOI) 的项目")
    missing_dois_articles = find_missing_dois(updated_articles)

    if missing_dois_articles:
        print(f"⚠️  发现 {len(missing_dois_articles)} 篇缺失 DOI 的文章:")
        print("-" * 80)
        print(f"{'序号':<6} {'Paper_Index':<20} {'Title':<50}")
        print("-" * 80)

        for idx, article in enumerate(missing_dois_articles, 1):
            paper_index = article.get("Paper_Index", "N/A")
            title = article.get("Title", "N/A")
            # 截断过长的标题
            title_display = title[:47] + "..." if len(title) > 50 else title
            print(f"{idx:<6} {str(paper_index):<20} {title_display:<50}")

        print("-" * 80)
        print(f"总计: {len(missing_dois_articles)} 篇缺失 DOI 的文章")
        print()
    else:
        print("✅ 所有文章都包含 DOI")
        print()

    # 2.6. 检测新文件内部的重复项
    print("步骤 2.6: 检测新文件内部的重复 DOI")
    duplicated_dois = find_duplicated_dois(updated_articles)
    internal_removed = 0  # 初始化内部去重计数

    if duplicated_dois:
        print(f"⚠️  发现 {len(duplicated_dois)} 个重复的 DOI:")
        print("-" * 80)
        print(f"{'DOI':<60} {'出现次数':<10}")
        print("-" * 80)

        # 按出现次数降序排序
        sorted_duplicated = sorted(duplicated_dois.items(), key=lambda x: x[1], reverse=True)
        for doi, count in sorted_duplicated:
            print(f"{doi:<60} {count:<10}")

        print("-" * 80)
        total_duplicates = sum(duplicated_dois.values()) - len(duplicated_dois)
        print(f"总计: {len(duplicated_dois)} 个重复的 DOI")
        print(f"重复记录总数: {total_duplicates} 条")
        print()

        # 自动去重新文件内部的重复项
        print("🔄 正在移除新文件内部的重复项（保留第一条记录）...")
        updated_articles, internal_removed = remove_internal_duplicates(updated_articles)
        print(f"✅ 已移除 {internal_removed} 条内部重复记录")
        print(f"📊 去重后新文件文章数量: {len(updated_articles)}")
        print()
    else:
        print("✅ 新文件内部没有发现重复的 DOI")
        print()

    # 3. 过滤出新的文章（与已处理文件对比）
    print("步骤 3: 过滤与已处理文件重复的文章（基于 DOI）")
    new_articles, removed_count = filter_new_articles(updated_articles, existing_dois)

    print(f"📊 统计结果:")
    print(f"   - 原始文章数量: {original_count}")
    if missing_dois_articles:
        print(f"   - 缺失 DOI 的文章数量: {len(missing_dois_articles)}")
    if duplicated_dois:
        print(f"   - 内部重复 DOI 的文章数量: {internal_removed}")
        print(f"   - 内部去重后文章数量: {len(updated_articles)}")
    print(f"   - 与已处理文件重复数量: {removed_count}")
    print(f"   - 最终新文章数量: {len(new_articles)}")
    print()

    # 4. 保存结果
    if new_articles:
        print("步骤 4: 保存过滤后的文章")
        save_json_file(new_articles, output_file)
        print()
        print("=" * 80)
        print(f"✅ 处理完成！")
        if missing_dois_articles:
            print(f"   - 缺失 DOI 的文章: {len(missing_dois_articles)} 篇（已保留）")
        if duplicated_dois:
            print(f"   - 移除内部重复: {internal_removed} 篇")
        print(f"   - 移除与已处理文件重复: {removed_count} 篇")
        print(f"   - 保留新文章: {len(new_articles)} 篇")
        print(f"   - 结果已保存到: {output_file}")
        print("=" * 80)
    else:
        print("⚠️  所有文章都已在已处理列表中，没有新文章需要保存")


if __name__ == "__main__":
    main()
