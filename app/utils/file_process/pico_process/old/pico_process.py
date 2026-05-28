#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PICO提取处理脚本
用于读取output文件夹中的MD文件，构建PICO prompt并调用多个LLM模型进行处理
"""

import os
import sys
import json
import logging
import time
import argparse
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime

# 添加当前目录到Python路径
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)

# 导入必要的模块
from app.utils.utils.openai_llm import OpenAICompatibleClient, create_client
from app.utils.prompts.old.pico_extract import PICOExtractionPromptBuilder

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('pico_process.log', encoding='utf-8'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)


class PICOProcessor:
    """PICO提取处理器"""
    
    def __init__(self, model_config_path: str = "model_config.json", gold_standard_path: str = "data_process/prompts/gold_standard.json"):
        """
        初始化PICO处理器
        
        Args:
            model_config_path: 模型配置文件路径
            gold_standard_path: 金标准数据文件路径
        """
        self.model_config_path = model_config_path
        self.gold_standard_path = gold_standard_path
        self.model_config = self._load_model_config()
        self.prompt_builder = PICOExtractionPromptBuilder(gold_standard_path)
        
        logger.info(f"初始化PICO处理器，加载了 {len(self.model_config.get('models', {}))} 个模型配置")
    
    def _load_model_config(self) -> Dict[str, Any]:
        """加载模型配置"""
        try:
            with open(self.model_config_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except FileNotFoundError:
            logger.error(f"未找到模型配置文件: {self.model_config_path}")
            return {"models": {}}
        except json.JSONDecodeError as e:
            logger.error(f"模型配置文件JSON解析失败: {e}")
            return {"models": {}}
    
    def get_md_files(self, output_dir: str, skip_folders: Optional[List[str]] = None) -> List[Tuple[str, str]]:
        """
        获取output目录下所有子文件夹中的MD文件
        
        Args:
            output_dir: output目录路径
            skip_folders: 要跳过的文件夹名称列表
            
        Returns:
            (文档名, MD文件路径) 的列表
        """
        md_files = []
        output_path = Path(output_dir)
        
        if not output_path.exists():
            logger.error(f"输出目录不存在: {output_dir}")
            return md_files
        
        if skip_folders is None:
            skip_folders = []
        
        logger.info(f"跳过文件夹列表: {skip_folders}")
        
        # 遍历所有子文件夹
        for subfolder in output_path.iterdir():
            if subfolder.is_dir():
                doc_name = subfolder.name
                
                # 检查是否在跳过列表中
                if doc_name in skip_folders:
                    logger.info(f"跳过文件夹: {doc_name} (在跳过列表中)")
                    continue
                
                markdown_dir = subfolder / "markdown"
                if markdown_dir.exists():
                    # 查找MD文件
                    for md_file in markdown_dir.glob("*.md"):
                        md_files.append((doc_name, str(md_file)))
                        logger.info(f"找到MD文件: {doc_name} -> {md_file.name}")
        
        logger.info(f"总共找到 {len(md_files)} 个MD文件")
        return md_files
    
    def read_md_file(self, md_file_path: str) -> str:
        """
        读取MD文件内容
        
        Args:
            md_file_path: MD文件路径
            
        Returns:
            MD文件内容
        """
        try:
            with open(md_file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            logger.info(f"成功读取MD文件: {md_file_path} (长度: {len(content)} 字符)")
            return content
        except Exception as e:
            logger.error(f"读取MD文件失败: {md_file_path} - {e}")
            return ""
    
    def create_pico_client(self, model_name: str) -> Optional[OpenAICompatibleClient]:
        """
        为指定模型创建客户端
        
        Args:
            model_name: 模型名称
            
        Returns:
            OpenAI兼容客户端实例
        """
        models = self.model_config.get('models', {})
        if model_name not in models:
            logger.error(f"未找到模型配置: {model_name}")
            return None
        
        model_config = models[model_name]
        try:
            client = create_client(
                api_key=model_config['api_key'],
                base_url=model_config['base_url'],
                model=model_config['model']
            )
            logger.info(f"成功创建客户端: {model_name}")
            return client
        except Exception as e:
            logger.error(f"创建客户端失败: {model_name} - {e}")
            return None
    
    def process_with_model(self, text: str, model_name: str) -> Tuple[bool, str]:
        """
        使用指定模型处理文本
        
        Args:
            text: 待处理的文本
            model_name: 模型名称
            
        Returns:
            (是否成功, 结果内容)
        """
        try:
            # 创建客户端
            client = self.create_pico_client(model_name)
            if not client:
                return False, f"无法创建客户端: {model_name}"
            
            # 构建prompt
            prompt = self.prompt_builder.build_prompt(text, num_examples=3, random_seed=42)
            
            # 调用LLM
            logger.info(f"开始使用模型 {model_name} 处理文本...")
            start_time = time.time()
            
            response = client.simple_chat(
                message=prompt,
                temperature=0.3,  # 使用较低的温度以获得更稳定的结果
                max_tokens=2000
            )
            
            end_time = time.time()
            processing_time = end_time - start_time
            
            logger.info(f"模型 {model_name} 处理完成 (耗时: {processing_time:.2f}秒)")
            return True, response
            
        except Exception as e:
            logger.error(f"模型 {model_name} 处理失败: {e}")
            return False, str(e)
    
    def save_result(self, doc_name: str, model_name: str, result: str, success: bool, output_dir: str = "output") -> str:
        """
        保存处理结果
        
        Args:
            doc_name: 文档名称
            model_name: 模型名称
            result: 处理结果
            success: 是否成功
            output_dir: 输出目录
            
        Returns:
            保存的文件路径
        """
        # 创建PICO目录
        pico_dir = Path(output_dir) / doc_name / "PICO"
        pico_dir.mkdir(parents=True, exist_ok=True)
        
        # 生成文件名（包含模型名称）
        safe_model_name = model_name.replace("/", "_").replace(":", "_")
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{doc_name}_{safe_model_name}_{timestamp}.json"
        
        # 构建结果数据
        result_data = {
            "doc_name": doc_name,
            "model_name": model_name,
            "timestamp": datetime.now().isoformat(),
            "success": success,
            "result": result,
            "prompt_info": {
                "num_examples": 3,
                "random_seed": 42,
                "language": "en"
            }
        }
        
        # 保存文件
        result_file_path = pico_dir / filename
        try:
            with open(result_file_path, 'w', encoding='utf-8') as f:
                json.dump(result_data, f, ensure_ascii=False, indent=2)
            
            logger.info(f"结果已保存: {result_file_path}")
            return str(result_file_path)
            
        except Exception as e:
            logger.error(f"保存结果失败: {result_file_path} - {e}")
            return ""
    
    def process_all_documents(self, output_dir: str = "output", models: Optional[List[str]] = None, skip_folders: Optional[List[str]] = None) -> None:
        """
        处理所有文档
        
        Args:
            output_dir: 输出目录
            models: 要使用的模型列表，如果为None则使用所有配置的模型
            skip_folders: 要跳过的文件夹名称列表
        """
        logger.info("=" * 80)
        logger.info("开始PICO提取处理")
        logger.info("=" * 80)
        
        # 获取要使用的模型列表
        if models is None:
            models = list(self.model_config.get('models', {}).keys())
        
        logger.info(f"将使用以下模型: {models}")
        
        # 获取所有MD文件
        md_files = self.get_md_files(output_dir, skip_folders)
        if not md_files:
            logger.warning("未找到任何MD文件")
            return
        
        # 统计信息
        total_docs = len(md_files)
        total_tasks = total_docs * len(models)
        completed_tasks = 0
        successful_tasks = 0
        failed_tasks = 0
        
        start_time = time.time()
        
        # 处理每个文档
        for doc_name, md_file_path in md_files:
            logger.info(f"处理文档: {doc_name}")
            
            # 读取MD文件内容
            text = self.read_md_file(md_file_path)
            if not text:
                logger.warning(f"跳过文档 {doc_name}：无法读取MD文件")
                continue
            
            # 使用每个模型处理
            for model_name in models:
                completed_tasks += 1
                logger.info(f"[{completed_tasks}/{total_tasks}] 使用模型 {model_name} 处理文档 {doc_name}")
                
                # 处理文本
                success, result = self.process_with_model(text, model_name)
                
                # 保存结果
                result_file = self.save_result(doc_name, model_name, result, success, output_dir)
                
                if success:
                    successful_tasks += 1
                    logger.info(f"✓ 成功处理: {doc_name} + {model_name}")
                else:
                    failed_tasks += 1
                    logger.error(f"✗ 处理失败: {doc_name} + {model_name}")
                
                # 添加延迟避免API限制
                time.sleep(1)
        
        # 输出统计信息
        end_time = time.time()
        total_time = end_time - start_time
        
        logger.info("=" * 80)
        logger.info("PICO提取处理完成")
        logger.info("=" * 80)
        logger.info(f"总文档数: {total_docs}")
        logger.info(f"总任务数: {total_tasks}")
        logger.info(f"成功任务: {successful_tasks}")
        logger.info(f"失败任务: {failed_tasks}")
        logger.info(f"总耗时: {total_time:.2f}秒")
        logger.info(f"平均每个任务: {total_time/total_tasks:.2f}秒")
        
        # 生成汇总报告
        self.generate_summary_report(output_dir)
    
    def generate_summary_report(self, output_dir: str) -> None:
        """
        生成PICO提取结果的汇总报告
        
        Args:
            output_dir: 输出目录
        """
        logger.info("=" * 80)
        logger.info("生成PICO提取汇总报告")
        logger.info("=" * 80)
        
        output_path = Path(output_dir)
        if not output_path.exists():
            logger.error(f"输出目录不存在: {output_dir}")
            return
        
        # 收集所有PICO结果
        all_results = []
        doc_results = {}
        
        for subfolder in output_path.iterdir():
            if subfolder.is_dir():
                pico_dir = subfolder / "PICO"
                if pico_dir.exists():
                    doc_name = subfolder.name
                    doc_results[doc_name] = []
                    
                    # 读取该文档的所有PICO结果
                    for json_file in pico_dir.glob("*.json"):
                        try:
                            with open(json_file, 'r', encoding='utf-8') as f:
                                result_data = json.load(f)
                            all_results.append(result_data)
                            doc_results[doc_name].append(result_data)
                        except Exception as e:
                            logger.error(f"读取结果文件失败: {json_file} - {e}")
        
        if not all_results:
            logger.warning("未找到任何PICO结果文件")
            return
        
        # 生成汇总报告
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        summary_file = output_path / f"PICO_Summary_Report_{timestamp}.txt"
        
        try:
            with open(summary_file, 'w', encoding='utf-8') as f:
                f.write("PICO提取结果汇总报告\n")
                f.write("=" * 80 + "\n")
                f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"总文档数: {len(doc_results)}\n")
                f.write(f"总结果数: {len(all_results)}\n\n")
                
                # 按文档分组显示结果
                for doc_name, results in doc_results.items():
                    f.write(f"文档: {doc_name}\n")
                    f.write("-" * 40 + "\n")
                    
                    for result in results:
                        model_name = result.get('model_name', 'Unknown')
                        success = result.get('success', False)
                        timestamp = result.get('timestamp', 'Unknown')
                        result_content = result.get('result', '')
                        
                        f.write(f"模型: {model_name}\n")
                        f.write(f"状态: {'成功' if success else '失败'}\n")
                        f.write(f"时间: {timestamp}\n")
                        f.write(f"结果:\n{result_content}\n")
                        f.write("-" * 40 + "\n")
                    
                    f.write("\n")
                
                # 统计信息
                successful_results = [r for r in all_results if r.get('success', False)]
                failed_results = [r for r in all_results if not r.get('success', False)]
                
                f.write("统计信息\n")
                f.write("-" * 40 + "\n")
                f.write(f"成功结果: {len(successful_results)}\n")
                f.write(f"失败结果: {len(failed_results)}\n")
                f.write(f"成功率: {len(successful_results)/len(all_results)*100:.1f}%\n\n")
                
                # 按模型统计
                model_stats = {}
                for result in all_results:
                    model_name = result.get('model_name', 'Unknown')
                    if model_name not in model_stats:
                        model_stats[model_name] = {'total': 0, 'success': 0}
                    model_stats[model_name]['total'] += 1
                    if result.get('success', False):
                        model_stats[model_name]['success'] += 1
                
                f.write("按模型统计\n")
                f.write("-" * 40 + "\n")
                for model_name, stats in model_stats.items():
                    success_rate = stats['success'] / stats['total'] * 100 if stats['total'] > 0 else 0
                    f.write(f"{model_name}: {stats['success']}/{stats['total']} ({success_rate:.1f}%)\n")
            
            logger.info(f"汇总报告已生成: {summary_file}")
            
        except Exception as e:
            logger.error(f"生成汇总报告失败: {e}")


def parse_arguments():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description="PICO提取处理脚本")
    parser.add_argument(
        "--output-dir", 
        type=str, 
        default="/Users/pppsy/code/python/NewOpenEvidence/data_process/file_process/pdf_process/output",
        help="输出目录路径"
    )
    parser.add_argument(
        "--skip-folders", 
        type=str, 
        nargs="*", 
        default=["10-11","aggarwal2018","bakris2010"],
        help="要跳过的文件夹名称列表，用空格分隔"
    )
    parser.add_argument(
        "--models", 
        type=str, 
        nargs="*", 
        default="qwen3-max",
        help="要使用的模型列表，用空格分隔。如果不指定则使用所有配置的模型"
    )
    parser.add_argument(
        "--gold-standard", 
        type=str, 
        default="/Users/pppsy/code/python/NewOpenEvidence/data_process/prompts/gold_standard.json",
        help="金标准数据文件路径"
    )
    parser.add_argument(
        "--model-config", 
        type=str, 
        default="model_config.json",
        help="模型配置文件路径"
    )
    
    return parser.parse_args()


def main():
    """主函数"""
    # 解析命令行参数
    args = parse_arguments()
    
    logger.info("=" * 80)
    logger.info("PICO提取处理脚本启动")
    logger.info("=" * 80)
    logger.info(f"输出目录: {args.output_dir}")
    logger.info(f"跳过文件夹: {args.skip_folders}")
    logger.info(f"指定模型: {args.models}")
    logger.info(f"金标准文件: {args.gold_standard}")
    logger.info(f"模型配置文件: {args.model_config}")
    
    # 创建PICO处理器
    processor = PICOProcessor(
        model_config_path=args.model_config,
        gold_standard_path=args.gold_standard
    )
    
    # 处理所有文档
    try:
        processor.process_all_documents(
            output_dir=args.output_dir,
            models=args.models,
            skip_folders=args.skip_folders
        )
    except KeyboardInterrupt:
        logger.info("用户中断了处理过程")
    except Exception as e:
        logger.error(f"处理过程中发生错误: {e}")
        raise


if __name__ == "__main__":
    main()
