#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
从 debug.json 文件中提取指定字段并保存到新文件

提取字段：
- doi
- doc_title
- score
- paragraph_text
- doc_type
"""
import json
import os
from pathlib import Path
from typing import List, Dict, Any


def extract_fields(input_file: str, output_file: str):
    """
    从输入JSON文件中提取指定字段并保存到输出文件
    
    Args:
        input_file: 输入JSON文件路径
        output_file: 输出JSON文件路径
    """
    # 读取输入文件
    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # 提取指定字段
    extracted_documents = []
    
    if 'documents' in data:
        documents = data['documents']
    elif isinstance(data, list):
        documents = data
    else:
        print(f"警告：无法识别JSON格式，期望包含'documents'字段或为列表格式")
        return
    
    for doc in documents:
        extracted_doc = {
            'doi': doc.get('doi', ''),
            'doc_title': doc.get('doc_title', ''),
            'score': doc.get('score', 0.0),
            'paragraph_text': doc.get('paragraph_text', ''),
            'doc_type': doc.get('doc_type', '')
        }
        extracted_documents.append(extracted_doc)
    
    # 构建输出数据结构
    output_data = {
        'documents': extracted_documents
    }
    
    # 保存到输出文件
    output_dir = os.path.dirname(output_file)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)
    
    print(f"成功提取 {len(extracted_documents)} 个文档的字段")
    print(f"输出文件: {output_file}")


def main():
    """主函数"""
    # 获取项目根目录
    script_dir = Path(__file__).parent
    project_root = script_dir.parent
    
    # 输入文件路径
    input_file = project_root / 'app' / 'api' / 'v1' / 'endpoints' / 'debug.json'
    
    # 输出文件路径（保存在scripts目录下）
    output_file = script_dir / 'debug_extracted.json'
    
    # 检查输入文件是否存在
    if not input_file.exists():
        print(f"错误：输入文件不存在: {input_file}")
        return
    
    # 提取字段
    extract_fields(str(input_file), str(output_file))
    
    print("\n提取完成！")


if __name__ == '__main__':
    main()

