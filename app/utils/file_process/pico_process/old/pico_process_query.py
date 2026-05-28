# -*- coding: utf-8 -*-
"""
PICO查询提取处理脚本 (已更新)
用于读取预设的医学问题，构建PICO分解prompt并调用LLM模型进行处理，将每个问题的所有结果聚合保存到单个JSON文件中。
"""

import os
import sys
import json
import logging
import time
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime

# 将当前文件所在的目录添加到Python的模块搜索路径中
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.append(current_dir)

# 假设您的目录结构正确，可以找到这些模块
try:
    from app.utils.utils.openai_llm import OpenAICompatibleClient
    from app.utils.prompts.old.pico_extract_query import PICDecompositionPromptBuilder
    from app.utils.logger import get_logger
    logger = get_logger(__name__)
except ImportError as e:
    print(f"导入模块失败: {e}")
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    logger = logging.getLogger(__name__)


class PICOQueryProcessor:
    """PICO查询提取处理器"""

    def __init__(self, model_config_path: str = "data_process/file_process/pico_process/model_config.json"):
        self.model_config_path = model_config_path
        self.model_config = self._load_model_config()
        self.prompt_builder = PICDecompositionPromptBuilder(disease="Hypertension")
        self.test_questions = [
            "What is the blood pressure control target for hypertensive patients under 65 years old without clinical comorbidities?",
            "What is the blood pressure control target for hypertensive patients with atrial fibrillation?",
            # "What is the blood pressure control target for hypertensive patients with coronary heart disease?",
            # "What is the blood pressure control target for hypertensive patients with heart failure?",
            # "What is the blood pressure control target for hypertensive patients with diabetes?",   
            # "What is the blood pressure control target for elderly hypertensive patients?",
            # "What is the recommended blood pressure control target for hypertensive patients with acute hemorrhagic stroke?",
            # "At what blood pressure level should antihypertensive treatment be initiated in hypertensive patients with acute ischemic stroke?",
            # "What is the recommended blood pressure control target for hypertensive patients with a history of stable stroke (including hemorrhagic and ischemic stroke)?",
            "What is the blood pressure control target for non-dialysis patients with chronic kidney disease (CKD)?"
        ]
        logger.info(f"初始化PICO查询处理器，加载了 {len(self.model_config.get('models', {}))} 个模型配置")
        logger.info(f"准备处理 {len(self.test_questions)} 个测试问题")

    def _load_model_config(self) -> Dict[str, Any]:
        """加载模型配置"""
        try:
            with open(self.model_config_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except FileNotFoundError:
            logger.warning(f"未找到模型配置文件: {self.model_config_path}，将使用模拟配置")
            return {
                "models": {
                    "mock_model_1": {"api_key": "key", "base_url": "url", "model": "model1"},
                    "mock_model_2": {"api_key": "key", "base_url": "url", "model": "model2"}
                }
            }
        except json.JSONDecodeError as e:
            logger.error(f"模型配置文件JSON解析失败: {e}")
            return {"models": {}}

    def process_query_with_model(self, query_text: str, model_name: str) -> Tuple[bool, Any]:
        """
        使用指定模型处理单个医学问题并解析JSON结果。
        返回:
            一个元组 (success_boolean, result_data)，其中result_data成功时是字典，失败时是错误信息字符串。
        """
        try:
            prompt = self.prompt_builder.build_prompt(
                question_to_analyze=query_text, num_examples=4, random_seed=42
            )
            logger.info(f"开始使用模型 {model_name} 处理问题...")
            start_time = time.time()
            
            # ===== 实际LLM调用部分 (当前为模拟) =====
            # 模拟的返回结果现在是一个JSON字符串，可能被Markdown代码块包围
            mock_result_json_str = json.dumps({
                "P": f"Hypertensive patients under 65 years old without clinical comorbidities (processed by {model_name})",
                "I": "A specific blood pressure control target (e.g., <130/80 mmHg)",
                "C": "Another blood pressure control target (e.g., <140/90 mmHg) or standard care"
            })
            response_str = f"```json\n{mock_result_json_str}\n```"
            time.sleep(0.5)
            # ======================================

            processing_time = time.time() - start_time
            
            # 清理响应字符串：移除markdown代码块和首尾空白
            if response_str.strip().startswith("```json"):
                response_str = response_str.strip()[7:-3].strip()

            # 尝试将清理后的字符串解析为JSON
            try:
                parsed_result = json.loads(response_str)
                logger.info(f"模型 {model_name} 处理完成，JSON解析成功 (耗时: {processing_time:.2f}秒)")
                return True, parsed_result
            except json.JSONDecodeError as e:
                error_msg = f"JSON解析失败: {e}. 原始输出: '{response_str}'"
                logger.error(f"模型 {model_name} 返回了无效的JSON. {error_msg}")
                return False, error_msg
            
        except Exception as e:
            logger.error(f"模型 {model_name} 处理失败: {e}", exc_info=True)
            return False, str(e)

    def save_results_for_question(self, query_index: int, query_text: str, all_results: List[Dict[str, Any]], output_dir: str) -> str:
        """
        将单个问题的所有模型处理结果保存到一个JSON文件中。
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # 文件名仅基于问题索引
        filename = f"query_{query_index + 1:02d}.json"
        
        # 构建最终的JSON文件结构
        final_data = {
            "query_index": query_index,
            "query_text": query_text,
            "timestamp": datetime.now().isoformat(),
            "prompt_info": {
                "builder": "PICDecompositionPromptBuilder", "num_examples": 4, "random_seed": 42
            },
            "model_results": all_results  # 包含所有模型结果的列表
        }
        
        result_file_path = output_path / filename
        try:
            with open(result_file_path, 'w', encoding='utf-8') as f:
                json.dump(final_data, f, ensure_ascii=False, indent=2)
            logger.info(f"问题 {query_index + 1} 的所有结果已保存: {result_file_path}")
            return str(result_file_path)
        except Exception as e:
            logger.error(f"保存结果失败: {result_file_path} - {e}")
            return ""

    def process_all_queries(self, output_dir: str = "data_process\file_process\pico_process\output_query", models: Optional[List[str]] = None) -> None:
        """
        处理所有预设的医学问题
        """
        logger.info("=" * 80)
        logger.info("开始PICO结构化查询提取处理")
        
        if models is None:
            models = list(self.model_config.get('models', {}).keys())
        if not models:
            logger.error("模型列表中没有任何模型，处理中止。")
            return
            
        logger.info(f"将使用以下模型: {models}")
        
        total_queries = len(self.test_questions)
        
        # 遍历每个问题
        for idx, question in enumerate(self.test_questions):
            logger.info("-" * 50)
            logger.info(f"处理问题 {idx + 1}/{total_queries}: {question}")
            
            # 用于存储当前问题所有模型结果的列表
            results_for_this_question = []
            
            # 遍历每个模型以处理当前问题
            for model_name in models:
                success, result_data = self.process_query_with_model(question, model_name)
                
                # 将该模型的结果追加到列表中
                results_for_this_question.append({
                    "model_name": model_name,
                    "success": success,
                    "pico_result": result_data  # 成功时为字典，失败时为错误字符串
                })
            
            # 在所有模型处理完当前问题后，将聚合结果保存到单个文件
            self.save_results_for_question(idx, question, results_for_this_question, output_dir)
        
        logger.info("=" * 80)
        logger.info("PICO查询提取处理完成")


def main():
    """主函数"""
    logger.info("启动PICO查询处理脚本...")
    processor = PICOQueryProcessor()
    
    try:
        output_directory = "data_process/file_process/pico_process/output_query"
        processor.process_all_queries(output_dir=output_directory)
        logger.info(f"处理完成. 结果已保存到 '{output_directory}' 目录.")
    except Exception as e:
        logger.error(f"处理过程中发生未捕获的错误: {e}", exc_info=True)

if __name__ == "__main__":
    main()