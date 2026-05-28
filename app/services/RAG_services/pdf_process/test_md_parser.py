#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MD解析器测试脚本
用于测试MDParser对指定MD文件的解析结果
"""

import sys
import os
import json
import logging
from pathlib import Path

# 添加项目路径到sys.path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

# 导入MD解析器
from data_process.file_process.pdf_process.md_parser import MDParser

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)


def test_md_parser(md_file_path: str, output_json: bool = False):
    """
    测试MD解析器
    
    Args:
        md_file_path: MD文件路径
        output_json: 是否输出JSON格式结果
    """
    print("=" * 80)
    print("MD解析器测试")
    print("=" * 80)
    print(f"测试文件: {md_file_path}")
    print()
    
    # 检查文件是否存在
    if not os.path.exists(md_file_path):
        print(f"❌ 错误: 文件不存在: {md_file_path}")
        return
    
    # 创建解析器实例
    parser = MDParser()
    
    # 解析MD文件
    print("开始解析...")
    print("-" * 80)
    chunks = parser.parse_md_file(md_file_path)
    
    # 输出统计信息
    print()
    print("=" * 80)
    print("解析结果统计")
    print("=" * 80)
    print(f"总区块数: {len(chunks)}")
    print()
    
    # 统计每个标题下的区块数
    title_counts = {}
    for chunk in chunks:
        title = chunk.get('title', 'Unknown')
        title_counts[title] = title_counts.get(title, 0) + 1
    
    print("各标题下的区块数:")
    for title, count in sorted(title_counts.items()):
        print(f"  - {title}: {count} 个区块")
    print()
    
    # 输出详细结果
    print("=" * 80)
    print("详细解析结果")
    print("=" * 80)
    
    for idx, chunk in enumerate(chunks, 1):
        print(f"\n【区块 {idx}】")
        print(f"区块索引 (chunk_index): {chunk.get('chunk_index', 'N/A')}")
        print(f"标题 (title): {chunk.get('title', 'N/A')}")
        print(f"文本长度: {len(chunk.get('text', ''))} 字符")
        print(f"文本内容:")
        print("-" * 80)
        text = chunk.get('text', '')
        # 如果文本太长，只显示前500字符
        if len(text) > 500:
            print(text[:500])
            print(f"... (省略 {len(text) - 500} 字符)")
        else:
            print(text)
        print("-" * 80)
    
    # 如果请求，输出JSON格式
    if output_json:
        output_file = md_file_path.replace('.md', '_parsed.json')
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(chunks, f, indent=2, ensure_ascii=False)
        print()
        print(f"✅ JSON结果已保存到: {output_file}")
    
    print()
    print("=" * 80)
    print("测试完成")
    print("=" * 80)


if __name__ == "__main__":
    # 默认测试文件路径
    default_file = "/Users/pppsy/code/python/NewOpenEvidence/data/output/2/markdown/2.md"
    
    # 从命令行参数获取文件路径，如果没有则使用默认路径
    if len(sys.argv) > 1:
        md_file_path = sys.argv[1]
    else:
        md_file_path = default_file
    
    # 检查是否要输出JSON
    output_json = "--json" in sys.argv or "-j" in sys.argv
    
    # 运行测试
    test_md_parser(md_file_path, output_json=output_json)

