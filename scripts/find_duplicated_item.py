#!/usr/bin/env python3
"""
查找 articles_metadata_1111_output.json 文件中重复的 Digital Object Identifier (DOI)
并统计每个重复 DOI 出现的次数
"""

import json
import random
from collections import Counter, defaultdict
from pathlib import Path


def find_duplicated_dois(json_file_path: str):
    """
    查找 JSON 文件中重复的 DOI

    Args:
        json_file_path: JSON 文件路径
    """
    # 读取 JSON 文件
    file_path = Path(json_file_path)
    if not file_path.exists():
        print(f"错误: 文件 {json_file_path} 不存在")
        return

    print(f"正在读取文件: {json_file_path}")
    with open(file_path, 'r', encoding='utf-8') as f:
        articles = json.load(f)

    print(f"总共读取了 {len(articles)} 条记录\n")

    # 提取所有 DOI
    dois = []
    for article in articles:
        doi = article.get("Digital Object Identifier")
        if doi:
            dois.append(doi)

    # 统计每个 DOI 出现的次数
    doi_counter = Counter(dois)

    # 找出出现不止一次的 DOI
    duplicated_dois = {doi: count for doi, count in doi_counter.items() if count > 1}

    if not duplicated_dois:
        print("未发现重复的 DOI")
        return

    # 按出现次数降序排序
    sorted_duplicated = sorted(duplicated_dois.items(), key=lambda x: x[1], reverse=True)

    print(f"发现 {len(duplicated_dois)} 个重复的 DOI:\n")
    print("-" * 80)
    print(f"{'DOI':<60} {'出现次数':<10}")
    print("-" * 80)

    for doi, count in sorted_duplicated:
        print(f"{doi:<60} {count:<10}")

    print("-" * 80)
    print(f"\n总计: {len(duplicated_dois)} 个重复的 DOI")
    print(f"重复记录总数: {sum(duplicated_dois.values()) - len(duplicated_dois)} 条")


def remove_duplicated_dois(json_file_path: str, output_file_path: str = None):
    """
    移除 JSON 文件中重复的 DOI，对于每个重复的 DOI 随机保留一条记录

    Args:
        json_file_path: 输入的 JSON 文件路径
        output_file_path: 输出的 JSON 文件路径，如果为 None 则覆盖原文件
    """
    # 读取 JSON 文件
    file_path = Path(json_file_path)
    if not file_path.exists():
        print(f"错误: 文件 {json_file_path} 不存在")
        return

    print(f"正在读取文件: {json_file_path}")
    with open(file_path, 'r', encoding='utf-8') as f:
        articles = json.load(f)

    print(f"总共读取了 {len(articles)} 条记录\n")

    # 按 DOI 分组文章
    doi_groups = defaultdict(list)
    articles_without_doi = []

    for idx, article in enumerate(articles):
        doi = article.get("Digital Object Identifier")
        if doi:
            doi_groups[doi].append((idx, article))
        else:
            # 没有 DOI 的文章也保留
            articles_without_doi.append(article)

    # 统计重复情况
    duplicated_count = 0
    kept_articles = []

    # 对于每个 DOI，随机保留一条记录
    for doi, group in doi_groups.items():
        if len(group) > 1:
            # 有重复，随机选择一条保留
            duplicated_count += len(group) - 1
            random.shuffle(group)
            kept_articles.append(group[0][1])  # 保留第一条（已随机打乱）
        else:
            # 没有重复，直接保留
            kept_articles.append(group[0][1])

    # 合并没有 DOI 的文章
    kept_articles.extend(articles_without_doi)

    print(f"发现 {len(doi_groups)} 个不同的 DOI")
    print(f"移除了 {duplicated_count} 条重复记录")
    print(f"保留 {len(kept_articles)} 条记录\n")

    # 确定输出文件路径
    if output_file_path is None:
        output_file_path = json_file_path
    else:
        output_file_path = Path(output_file_path)

    # 保存去重后的数据
    print(f"正在保存到: {output_file_path}")
    with open(output_file_path, 'w', encoding='utf-8') as f:
        json.dump(kept_articles, f, ensure_ascii=False, indent=2)

    print("去重完成！")


if __name__ == "__main__":
    # JSON 文件路径
    json_file = Path(__file__).parent / "data" / "articles_metadata_1111_output.json"

    # 查找重复的 DOI
    find_duplicated_dois(str(json_file))

    # 移除重复的 DOI，覆盖原文件
    print("\n" + "=" * 80)
    print("开始去重处理...")
    print("=" * 80 + "\n")
    remove_duplicated_dois(str(json_file))

