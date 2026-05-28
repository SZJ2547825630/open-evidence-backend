#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PICO范式提取实现脚本
用于从医学文献摘要中，通过四种不同的prompt模式提取PICO元素 (v3: 按模式运行)
"""

import os
import sys
import json
import logging
import time
import argparse
import re
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple, Union

try:
    from app.utils.utils.openai_llm import OpenAICompatibleClient, create_client
except ImportError:
    print("错误: 无法导入 'OpenAICompatibleClient'。请确保 'app/utils/utils/openai_llm.py' 路径正确。")
    sys.exit(1)

# --- 配置日志 ---
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
if not logger.handlers: # 防止重复添加handler
    log_file = 'pico_extraction.log'
    # 使用追加模式 'a'，这样多次运行的日志会保存在同一个文件
    file_handler = logging.FileHandler(log_file, encoding='utf-8', mode='a')
    file_handler.setLevel(logging.INFO)
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(formatter)
    stream_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)


class PICOAbstractPromptBuilder:
    """
    为摘要PICO提取构建不同模式的提示词 (v3: 模块化重构，实现控制变量)
    通过拼接基础模块、可选模块和可替换模块来生成最终的提示词。
    """
    def __init__(self):
        # --- 模块 1: 基础提示词 (对所有模式保持一致) ---
        self.base_prompt = (
            "You are an expert clinical researcher specializing in evidence-based medicine. "
            "Your task is to extract the PICO components (Population, Intervention, Comparator, Outcome) "
            "from the following medical abstract."
        )

        # --- 模块 2: 问题PICO上下文 (可选添加) ---
        self.question_pico_block = (
            "# Clinical Question PICO Context:\n"
            "- Population (P): {question_p}\n"
            "- Intervention (I): {question_i}\n"
            "- Comparator (C): {question_c}\n\n"
            "Use this context to identify the most relevant PICO elements in the abstract."
        )

        # --- 模块 3: PICO定义 (可替换模块) ---
        self.definitions = {
            "basic": (
                "# PICO Definitions for Extraction:\n"
                "- P (Population/Patients): Who were the study participants? (e.g., key characteristics, disease, age)\n"
                "- I (Intervention): What was the primary treatment, test, or strategy being studied? (e.g., drug, dosage, therapy)\n"
                "- C (Comparator/Control): What was the intervention compared to? (e.g., placebo, standard of care, another treatment)\n"
                "- O (Outcome): What were the main results and endpoints measured? (e.g., mortality, symptom improvement, side effects)"
            ),
            "outcome_standardized": (
                "# PICO Extraction Guidelines:\n"
                "- P (Population/Patients): Precisely define the patient group, including disease, severity, and key demographics.\n"
                "- I (Intervention): Clearly state the intervention, including specific names, dosages, or methods.\n"
                "- C (Comparator/Control): Clearly state the comparison group (e.g., placebo, standard care, another intervention).\n"
                "- O (Outcome): Structure the outcomes with the following hierarchy:\n"
                "  - Core Outcomes (Hard Endpoints): Prioritize major clinical endpoints like Major Adverse Cardiovascular Events (MACE), all-cause mortality, cardiovascular death, stroke, myocardial infarction.\n"
                "  - Specific Outcomes (Secondary Endpoints): Include key secondary results such as blood pressure reduction, changes in lab values, or reversal of target organ damage.\n"
                "  - Safety Outcomes: Report any mentioned adverse events, side effects, or safety-related data."
            )
        }

        # --- 模块 4: 最终指令和JSON格式要求 (对所有模式保持一致) ---
        self.final_instruction = (
            "Please provide the output in a single JSON object with the keys \"P\", \"I\", \"C\", and \"O\".\n"
            "IMPORTANT: Your output must be a single, raw JSON object without any markdown formatting "
            "(e.g., no ```json), explanations, or any other text outside of the JSON structure.\n\n"
            "Analyze the following abstract:\n"
            "{abstract}"
        )

    def build_prompt(self, mode: str, abstract: str, question_pico: Optional[Dict[str, str]] = None) -> str:
        """
        根据指定的模式，通过拼接模块来构建最终的提示词。

        Args:
            mode (str): 提示词模式，例如 "basic", "basic_with_question" 等。
            abstract (str): 需要分析的医学摘要。
            question_pico (dict, optional): 临床问题的PICO上下文。

        Returns:
            str: 构建完成的完整提示词。
        """
        if mode not in ["basic", "basic_with_question", "outcome_standardized", "outcome_standardized_with_question"]:
            raise ValueError(f"无效的模式: {mode}")

        # 1. 选择PICO定义模块 (可替换部分)
        if "outcome_standardized" in mode:
            definition_block = self.definitions["outcome_standardized"]
        else:
            definition_block = self.definitions["basic"]

        # 2. 初始化提示词的各个部分
        prompt_parts = [self.base_prompt]

        # 3. 如果模式需要，添加问题PICO上下文模块 (可选部分)
        if "with_question" in mode:
            if not question_pico:
                raise ValueError(f"模式 '{mode}' 需要提供 question_pico")
            
            # 格式化并添加问题PICO模块
            question_context = self.question_pico_block.format(
                question_p=question_pico.get("P", "N/A"),
                question_i=question_pico.get("I", "N/A"),
                question_c=question_pico.get("C", "N/A")
            )
            prompt_parts.append(question_context)

        # 4. 添加已选择的PICO定义模块
        prompt_parts.append(definition_block)
        
        # 5. 添加最终指令模块，并注入摘要内容
        final_block = self.final_instruction.format(abstract=abstract)
        prompt_parts.append(final_block)

        # 6. 使用换行符将所有部分拼接成一个完整的提示词
        return "\n\n".join(prompt_parts)


class PICOAbstractExtractor:
    """从医学摘要中提取PICO的核心处理器 (v3)"""
    
    def __init__(self, model_config_path: str, abstract_file_path: str, question_pico: Dict[str, str]):
        self.model_config = self._load_json(model_config_path, "模型配置")
        self.abstracts_data = self._load_json(abstract_file_path, "摘要数据")
        self.question_pico = question_pico
        self.prompt_builder = PICOAbstractPromptBuilder()
        logger.info(f"初始化PICO提取器，加载了 {len(self.model_config.get('models', {}))} 个模型配置。")
        logger.info(f"从 {abstract_file_path} 加载了 {len(self.abstracts_data)} 篇摘要。")

    def _load_json(self, file_path: str, file_desc: str) -> Any:
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except FileNotFoundError:
            logger.error(f"未找到{file_desc}文件: {file_path}")
            sys.exit(1)
        except json.JSONDecodeError as e:
            logger.error(f"{file_desc}文件JSON解析失败: {file_path} - {e}")
            sys.exit(1)

    def _create_llm_client(self, model_name: str) -> Optional[OpenAICompatibleClient]:
        models = self.model_config.get('models', {})
        if model_name not in models:
            logger.error(f"未在 model_config.json 中找到模型配置: {model_name}")
            return None
        config = models[model_name]
        try:
            client = create_client(api_key=config['api_key'], base_url=config['base_url'], model=config['model'])
            logger.info(f"成功为模型 '{model_name}' 创建客户端。")
            return client
        except Exception as e:
            logger.error(f"为模型 '{model_name}' 创建客户端失败: {e}")
            return None

    def _extract_json_from_response(self, response_text: str) -> Tuple[Optional[Dict], Optional[str]]:
        """从LLM的原始响应中稳健地提取JSON对象"""
        match = re.search(r'```json\s*(\{.*?\})\s*```', response_text, re.DOTALL)
        if match:
            json_str = match.group(1)
            try:
                return json.loads(json_str), None
            except json.JSONDecodeError as e:
                return None, f"在Markdown块中找到但解析JSON失败: {e}\n原始块: {json_str}"
        try:
            start_index = response_text.find('{')
            end_index = response_text.rfind('}')
            if start_index != -1 and end_index != -1 and end_index > start_index:
                json_str = response_text[start_index:end_index+1]
                return json.loads(json_str), None
        except json.JSONDecodeError as e:
             return None, f"尝试提取独立JSON块解析JSON失败: {e}\n原始文本: {response_text}"
        return None, f"无法在响应中找到有效的JSON对象。\n原始文本: {response_text}"

    def _process_single_abstract(self, client: OpenAICompatibleClient, abstract: str, mode: str) -> Tuple[bool, Union[Dict, str]]:
        """使用指定模型和模式处理单个摘要，返回解析后的JSON字典或错误字符串"""
        try:
            prompt = self.prompt_builder.build_prompt(mode, abstract, self.question_pico)
            start_time = time.time()
            response_text = client.simple_chat(message=prompt, temperature=0.1, max_tokens=2048)
            processing_time = time.time() - start_time
            logger.info(f"模型处理完成 (耗时: {processing_time:.2f}秒)")
            
            parsed_json, error_message = self._extract_json_from_response(response_text)

            if parsed_json:
                logger.info("成功从响应中解析JSON。")
                return True, parsed_json
            else:
                logger.warning(f"无法解析JSON: {error_message}")
                return False, error_message

        except Exception as e:
            logger.error(f"调用LLM API时发生严重错误: {e}")
            return False, str(e)

    def _save_mode_report(self, model_name: str, mode: str, mode_results: List[Dict], output_dir: str):
        """将单个模式的所有提取结果保存到一个JSON文件中"""
        report_dir = Path(output_dir) / "PICO_Mode_Reports"
        report_dir.mkdir(parents=True, exist_ok=True)
        
        safe_model_name = model_name.replace("/", "_").replace(":", "_")
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        # 文件名现在包含模式
        filename = f"PICO_Extraction_{safe_model_name}_{mode}_{timestamp}.json"
        
        report_path = report_dir / filename
        
        try:
            with open(report_path, 'w', encoding='utf-8') as f:
                json.dump(mode_results, f, ensure_ascii=False, indent=4)
            logger.info(f"模式 '{mode}' 的实验结果报告已保存到: {report_path}")
        except Exception as e:
            logger.error(f"保存模式 '{mode}' 的报告失败: {report_path} - {e}")

    def run_extraction_for_mode(self, model_name: str, mode: str, output_dir: str = "output"):
        """对所有摘要，使用单一指定模式运行PICO提取流程"""
        logger.info("=" * 80)
        logger.info(f"开始PICO提取实验: 模型='{model_name}', 模式='{mode}'")
        logger.info("=" * 80)
        
        client = self._create_llm_client(model_name)
        if not client:
            logger.error(f"无法继续，因为模型 '{model_name}' 的客户端创建失败。")
            return
        
        mode_results = [] # 初始化列表以收集此模式的所有结果
        total_abstracts = len(self.abstracts_data)

        for i, paper_info in enumerate(self.abstracts_data):
            paper_id = paper_info.get("paper", f"unknown_{i}")
            abstract = paper_info.get("abstract", "")
            
            logger.info(f"--- [{i+1}/{total_abstracts}] 正在处理论文: {paper_id} ---")
            
            if not abstract:
                logger.warning(f"跳过论文 '{paper_id}' 因为摘要为空。")
                # 仍然添加一条记录，表明跳过了
                result_entry = {
                    "paper_id": paper_id, "success": False, "error_message": "Abstract is empty.",
                }
            else:
                success, result_data = self._process_single_abstract(client, abstract, mode)
                result_entry = {
                    "paper_id": paper_id,
                    "success": success,
                    "pico_result": result_data if success else None,
                    "error_message": result_data if not success else None,
                }
            
            mode_results.append(result_entry)
            time.sleep(1) # 简单的延迟以避免API速率限制

        # 所有摘要处理完成后，保存该模式的汇总报告
        self._save_mode_report(model_name, mode, mode_results, output_dir)
        logger.info(f"模式 '{mode}' 的所有提取任务已完成。")

def parse_arguments():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description="从医学摘要中提取PICO的脚本 (按模式运行)")
    parser.add_argument("--model-name", type=str, default="deepseek/deepseek-chat", help="要使用的模型名称 (必须在 model_config.json 中定义)")
    parser.add_argument("--model-config", type=str, default="data_process/file_process/pdf_process/model_config.json", help="模型配置文件的路径")
    parser.add_argument("--abstract-file", type=str, default="data_process/prompts/abstract.json", help="包含摘要的JSON文件的路径")
    parser.add_argument("--output-dir", type=str, default="output", help="保存结果的输出目录")
    # 新增的必需参数 --mode
    parser.add_argument(
        "--mode", 
        type=str, 
        required=True, 
        choices=["basic", "basic_with_question", "outcome_standardized", "outcome_standardized_with_question"],
        help="本次实验要使用的PICO提取提示词模式"
    )
    return parser.parse_args()


def main():
    """主函数"""
    args = parse_arguments()
    pico_info = {
        "Question": "What is the blood pressure control target for hypertensive patients with atrial fibrillation?",
        "P": "Hypertensive patients with atrial fibrillation",
        "I": "Specific blood pressure control target",
        "C": "No specific blood pressure control target or standard care"
    }
    try:
        extractor = PICOAbstractExtractor(
            model_config_path=args.model_config,
            abstract_file_path=args.abstract_file,
            question_pico=pico_info
        )
        # 调用新的、按模式运行的函数
        extractor.run_extraction_for_mode(
            model_name=args.model_name,
            mode=args.mode,
            output_dir=args.output_dir
        )
        logger.info("脚本执行完成。")
    except Exception as e:
        logger.critical(f"程序执行过程中发生未捕获的严重错误: {e}", exc_info=True)

if __name__ == "__main__":
    main()

'''
python -m data_process.prompts.pico_extract_pdf --mode basic
python -m data_process.prompts.pico_extract_pdf --mode basic_with_question
python -m data_process.prompts.pico_extract_pdf --mode outcome_standardized
python -m data_process.prompts.pico_extract_pdf --mode outcome_standardized_with_question
'''