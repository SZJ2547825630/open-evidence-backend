#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PICO处理脚本测试
"""

import os
import sys

# 添加当前目录到Python路径
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)

from app.utils.file_process.pico_process.old.pico_process import PICOProcessor

def test_pico_processor(output_path):
    """测试PICO处理器"""
    print("测试PICO处理器...")
    
    # 创建处理器
    processor = PICOProcessor()
    
    # 测试模型配置加载
    print(f"加载的模型数量: {len(processor.model_config.get('models', {}))}")
    print("可用模型:")
    for model_name in processor.model_config.get('models', {}):
        print(f"  - {model_name}")
    
    # 测试MD文件扫描
    print("\n测试MD文件扫描...")
    md_files = processor.get_md_files(output_path)
    print(f"找到 {len(md_files)} 个MD文件")
    
    if md_files:
        doc_name, md_path = md_files[0]
        print(f"示例文件: {doc_name} -> {md_path}")
        
        # 测试MD文件读取
        print("\n测试MD文件读取...")
        content = processor.read_md_file(md_path)
        print(f"文件内容长度: {len(content)} 字符")
        print(f"内容预览: {content[:200]}...")
        
        # 测试prompt构建
        print("\n测试prompt构建...")
        try:
            prompt = processor.prompt_builder.build_prompt(content[:1000], num_examples=2, random_seed=42)
            print(f"Prompt长度: {len(prompt)} 字符")
            print(f"Prompt预览: {prompt[:300]}...")
        except Exception as e:
            print(f"Prompt构建失败: {e}")
    
    print("\n测试完成！")

if __name__ == "__main__":
    output_path="/Users/pppsy/code/python/NewOpenEvidence/data_process/file_process/pdf_process/output"
    test_pico_processor(output_path)
