#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
临床问题PI-Co改写脚本
使用大语言模型将简单的临床问题扩展为详细的、包含PI-Co元素的研究性问题。
"""

import argparse
from app.utils.prompts.base_question_rewriter import BaseQuestionRewriter
from app.utils.logger import get_logger

logger = get_logger(__name__)


class PICoQuestionRewriter(BaseQuestionRewriter):
    """
    使用LLM将临床问题改写为PI-Co格式的核心类
    """
    def __init__(self, model_config_path: str, load_example_questions: bool = True, config_path: str = None):
        """
        初始化问题改写器

        Args:
            model_config_path (str): 模型配置文件的路径
            load_example_questions (bool): 是否加载示例问题列表（默认 True，用于批量处理脚本）
            config_path (str): Prompt配置文件路径，如果为 None 则使用默认路径
        """
        super().__init__(model_config_path, "PI-Co", load_example_questions, config_path)


def parse_arguments():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description="使用LLM将临床问题改写为详细的PI-Co格式")
    parser.add_argument("--model-name", type=str, default="deepseek/deepseek-chat", help="要使用的模型名称 (必须在 model_config.json 中定义)")
    parser.add_argument("--model-config", type=str, default="data_process/file_process/pdf_process/model_config.json", help="模型配置文件的路径")
    parser.add_argument("--output-dir", type=str, default="output", help="保存结果的输出目录")
    parser.add_argument("--config-path", type=str, default=None, help="Prompt配置文件路径（可选）")
    return parser.parse_args()


def main():
    """主函数"""
    args = parse_arguments()
    try:
        rewriter = PICoQuestionRewriter(
            model_config_path=args.model_config,
            config_path=args.config_path
        )
        rewriter.run_rewriting_process(
            model_name=args.model_name,
            output_dir=args.output_dir
        )
    except Exception as e:
        logger.critical(f"程序执行过程中发生未捕获的严重错误: {e}", exc_info=True)

if __name__ == "__main__":
    main()
