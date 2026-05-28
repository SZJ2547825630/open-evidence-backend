#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
批量处理PDF文件的脚本
用于读取data/11路径下的所有PDF文件并依次调用handle_pdf_with_folder_structure函数进行处理

输出文件夹结构：
output/
├── {文档名1}/
│   ├── markdown/
│   │   └── {文档名1}.md
│   ├── pdf/
│   │   └── {文档名1}_model.pdf
│   └── images/
│       └── (提取的图片文件)
├── {文档名2}/
│   ├── markdown/
│   ├── pdf/
│   └── images/
└── ...
"""

import os
import sys
import logging
import time
import argparse
from pathlib import Path
from typing import List, Tuple

from tqdm import tqdm

# 添加当前目录到Python路径，以便导入use_api模块
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)

from use_api import handle_pdf_with_folder_structure

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('../batch_process.log', encoding='utf-8'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)


def get_pdf_files(data_dir: str) -> List[str]:
    """
    获取指定目录下的所有PDF文件
    
    Args:
        data_dir: PDF文件所在目录
        
    Returns:
        PDF文件路径列表
    """
    pdf_files = []
    data_path = Path(data_dir)
    
    if not data_path.exists():
        logger.error(f"目录不存在: {data_dir}")
        return pdf_files
    
    # 查找所有PDF文件
    for file_path in data_path.glob("*.pdf"):
        pdf_files.append(str(file_path))
    
    logger.info(f"找到 {len(pdf_files)} 个PDF文件")
    return sorted(pdf_files)


def process_single_pdf(pdf_path: str, index: int, total: int, output_dir: str = "output") -> Tuple[bool, str]:
    """
    处理单个PDF文件
    
    Args:
        pdf_path: PDF文件路径
        index: 当前文件索引（从1开始）
        total: 总文件数
        output_dir: 输出目录
        
    Returns:
        (是否成功, 结果信息)
    """
    try:
        logger.info(f"[{index}/{total}] 开始处理: {os.path.basename(pdf_path)}")
        start_time = time.time()
        
        # 调用新的handle_pdf_with_folder_structure函数
        result_file = handle_pdf_with_folder_structure(pdf_path, output_dir)
        
        end_time = time.time()
        processing_time = end_time - start_time
        
        logger.info(f"[{index}/{total}] 处理完成: {os.path.basename(pdf_path)} -> {result_file} (耗时: {processing_time:.2f}秒)")
        return True, f"成功处理 {os.path.basename(pdf_path)}"
        
    except Exception as e:
        logger.error(f"[{index}/{total}] 处理失败: {os.path.basename(pdf_path)} - 错误: {str(e)}")
        return False, f"处理失败 {os.path.basename(pdf_path)}: {str(e)}"


def batch_process_pdfs(data_dir: str = "data/11", output_dir: str = "output") -> None:
    """
    批量处理PDF文件
    
    Args:
        data_dir: PDF文件所在目录
        output_dir: 输出目录
    """
    logger.info("=" * 60)
    logger.info("开始批量处理PDF文件")
    logger.info("=" * 60)
    
    # 获取所有PDF文件
    pdf_files = get_pdf_files(data_dir)
    
    if not pdf_files:
        logger.warning("未找到任何PDF文件")
        return
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 统计信息
    success_count = 0
    failed_count = 0
    failed_files = []
    total_start_time = time.time()
    
    # 处理每个PDF文件
    for i, pdf_path in tqdm(enumerate(pdf_files, 1)):
        success, message = process_single_pdf(pdf_path, i, len(pdf_files), output_dir)
        
        if success:
            success_count += 1
        else:
            failed_count += 1
            failed_files.append(os.path.basename(pdf_path))
    
    # 输出处理结果统计
    total_end_time = time.time()
    total_time = total_end_time - total_start_time
    
    logger.info("=" * 60)
    logger.info("批量处理完成")
    logger.info("=" * 60)
    logger.info(f"总文件数: {len(pdf_files)}")
    logger.info(f"成功处理: {success_count}")
    logger.info(f"处理失败: {failed_count}")
    logger.info(f"总耗时: {total_time:.2f}秒")
    logger.info(f"平均每个文件: {total_time/len(pdf_files):.2f}秒")
    
    if failed_files:
        logger.warning("处理失败的文件:")
        for failed_file in failed_files:
            logger.warning(f"  - {failed_file}")


def main():
    """主函数"""
    # 设置命令行参数解析
    parser = argparse.ArgumentParser(
        description="批量处理PDF文件的脚本",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法:
  python batch_process.py -i data/11 -o output
  python batch_process.py --input /path/to/pdfs --output /path/to/output
  python batch_process.py -i data/11_tmp_file
        """
    )
    parser.add_argument(
        "-i", "--input",
        type=str,
        help="输入目录路径（包含PDF文件的目录）"
    )
    parser.add_argument(
        "-o", "--output",
        type=str,
        help="输出目录路径（处理结果的保存目录，默认为输入目录同级下的output目录）"
    )
    
    args = parser.parse_args()
    
    # 获取项目根目录
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    
    # 处理输入目录
    if args.input:
        # 如果输入是绝对路径，直接使用；否则相对于项目根目录
        if os.path.isabs(args.input):
            data_dir = args.input
        else:
            data_dir = os.path.join(project_root, args.input)
    else:
        # 使用默认值
        data_dir = os.path.join(project_root, "data", "11_tmp_file")
    
    # 处理输出目录
    if args.output:
        # 如果输出是绝对路径，直接使用；否则相对于项目根目录
        if os.path.isabs(args.output):
            output_dir = args.output
        else:
            output_dir = os.path.join(project_root, args.output)
    else:
        # 如果没有指定输出目录，默认使用输入目录名称
        input_dir_name = os.path.basename(os.path.normpath(data_dir))
        output_dir = os.path.join(project_root, "output", input_dir_name)
    
    logger.info(f"项目根目录: {project_root}")
    logger.info(f"输入目录: {data_dir}")
    logger.info(f"输出目录: {output_dir}")
    
    # 检查数据目录是否存在
    if not os.path.exists(data_dir):
        logger.error(f"输入目录不存在: {data_dir}")
        logger.info("请确保指定的输入目录存在且包含PDF文件")
        return
    
    # 开始批量处理
    try:
        batch_process_pdfs(data_dir, output_dir=output_dir)
    except KeyboardInterrupt:
        logger.info("用户中断了处理过程")
    except Exception as e:
        logger.error(f"批量处理过程中发生错误: {str(e)}")
        raise


if __name__ == "__main__":
    main()
    # nohup python batch_process.py > PDF_process_1103.log 2>&1 &
    # nohup python batch_process.py --input /home/pengshiyao/RAG_X/RAG_platfrom/paper/NewOpenEvidence/data/add_1103 --output /home/pengshiyao/RAG_X/RAG_platfrom/paper/NewOpenEvidence/output/add_1103 > PDF_process_add_1103.log 2>&1 &
    # nohup python batch_process.py --input /home/pengshiyao/RAG_X/RAG_platfrom/paper/NewOpenEvidence/data/11_tmp_file --output /home/pengshiyao/RAG_X/RAG_platfrom/paper/NewOpenEvidence/output/11_tmp_file > PDF_process_11_tmp_file.log 2>&1 &
    # nohup python batch_process.py --input /home/pengshiyao/RAG_X/RAG_platfrom/paper/NewOpenEvidence/data/local --output /home/pengshiyao/RAG_X/RAG_platfrom/paper/NewOpenEvidence/output/local > PDF_process_local.log 2>&1 &

    # nohup python batch_process.py --input /home/pengshiyao/RAG_X/RAG_platfrom/paper/NewOpenEvidence/data/test --output /home/pengshiyao/RAG_X/RAG_platfrom/paper/NewOpenEvidence/output/test_addllm > PDF_process_test_addllm.log 2>&1 &


