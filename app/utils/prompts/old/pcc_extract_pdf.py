#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PCC范式提取实现脚本
用于从医学文献摘要中，通过两种不同的prompt模式提取PCC元素 (v4: 升级为PCC模型)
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
    log_file = 'pcc_extraction.log'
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


class PCCAbstractPromptBuilder:
    """
    为摘要PCC提取构建不同模式的提示词 (v4: 适配PCC模型)
    通过拼接基础模块、可选模块和指南模块来生成最终的提示词。
    """
    def __init__(self):
        # --- 模块 1: 基础提示词 (PCC任务) ---
        self.base_prompt = (
            "You are an expert clinical researcher specializing in evidence-based medicine. "
            "Your task is to extract the PCC elements (Population, Concept, Context) "
            "from the following medical abstract."
        )

        # --- 模块 2: 问题PCC上下文 (可选添加) ---
        self.question_pcc_block = (
            "# Clinical Question PCC Context:\n"
            "- Population (P): {question_p}\n"
            "- Concept (C): {question_c}\n"
            "- Context (C): {question_context}\n\n"
            "Use this context to identify the most relevant PCC elements in the abstract."
        )

        # --- 模块 3: PCC提取指南 ---
        self.definitions = {
            "pcc_guidelines": (
                "# PCC Extraction Guidelines:\n"
                "- P (Population/Patients): Precisely define the study subjects, including disease state, demographic characteristics, and key subgroups (e.g., age, gender, treatment stage).\n"
                "- C (Concept): Extract the core theme or phenomenon investigated by the study, such as patient experiences, care models, decision-making processes, service accessibility, or implementation barriers. Prioritize abstract themes that reflect the main purpose of the study.\n"
                "- C (Context): Specify the specific environment where the study was conducted, including the type of institution (e.g., hospital, community center), geographical area, health system characteristics, or sociocultural context."
            )
        }

        # --- 模块 4: 最终指令和JSON格式要求 ---
        self.final_instruction = (
            "Please provide the output in a single JSON object with the keys \"P\", \"Concept\", and \"Context\".\n"
            "IMPORTANT: Your output must be a single, raw JSON object without any markdown formatting "
            "(e.g., no ```json), explanations, or any other text outside of the JSON structure.\n\n"
            "Analyze the following abstract:\n"
            "{abstract}"
        )

    def build_prompt(self, mode: str, abstract: str, question_pcc: Optional[Dict[str, str]] = None) -> str:
        """
        根据指定的模式，通过拼接模块来构建最终的提示词。

        Args:
            mode (str): 提示词模式, "pcc_basic" 或 "pcc_with_question".
            abstract (str): 需要分析的医学摘要。
            question_pcc (dict, optional): 临床问题的PCC上下文。

        Returns:
            str: 构建完成的完整提示词。
        """
        if mode not in ["pcc_basic", "pcc_with_question"]:
            raise ValueError(f"无效的模式: {mode}")

        # 1. 初始化提示词的各个部分
        prompt_parts = [self.base_prompt]

        # 2. 如果模式需要，添加问题PCC上下文模块 (可选部分)
        if "with_question" in mode:
            if not question_pcc:
                raise ValueError(f"模式 '{mode}' 需要提供 question_pcc")
            
            # 格式化并添加问题PCC模块
            question_context = self.question_pcc_block.format(
                question_p=question_pcc.get("P", "N/A"),
                question_c=question_pcc.get("Concept", "N/A"),
                question_context=question_pcc.get("Context", "N/A")
            )
            prompt_parts.append(question_context)

        # 3. 添加PCC提取指南模块
        prompt_parts.append(self.definitions["pcc_guidelines"])
        
        # 4. 添加最终指令模块，并注入摘要内容
        final_block = self.final_instruction.format(abstract=abstract)
        prompt_parts.append(final_block)

        # 5. 使用换行符将所有部分拼接成一个完整的提示词
        return "\n\n".join(prompt_parts)


class PCCAbstractExtractor:
    """从医学摘要中提取PCC的核心处理器 (v4)"""
    
    def __init__(self, model_config_path: str, abstract_file_path: str, question_pcc: Dict[str, str]):
        self.model_config = self._load_json(model_config_path, "模型配置")
        self.abstracts_data = self._load_json(abstract_file_path, "摘要数据")
        self.question_pcc = question_pcc
        self.prompt_builder = PCCAbstractPromptBuilder()
        logger.info(f"初始化PCC提取器，加载了 {len(self.model_config.get('models', {}))} 个模型配置。")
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
            prompt = self.prompt_builder.build_prompt(mode, abstract, self.question_pcc)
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
        report_dir = Path(output_dir) / "PCC_Mode_Reports"
        report_dir.mkdir(parents=True, exist_ok=True)
        
        safe_model_name = model_name.replace("/", "_").replace(":", "_")
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        # 文件名现在包含模式
        filename = f"PCC_Extraction_{safe_model_name}_{mode}_{timestamp}.json"
        
        report_path = report_dir / filename
        
        try:
            with open(report_path, 'w', encoding='utf-8') as f:
                json.dump(mode_results, f, ensure_ascii=False, indent=4)
            logger.info(f"模式 '{mode}' 的实验结果报告已保存到: {report_path}")
        except Exception as e:
            logger.error(f"保存模式 '{mode}' 的报告失败: {report_path} - {e}")

    def run_extraction_for_mode(self, model_name: str, mode: str, output_dir: str = "output"):
        """对所有摘要，使用单一指定模式运行PCC提取流程"""
        logger.info("=" * 80)
        logger.info(f"开始PCC提取实验: 模型='{model_name}', 模式='{mode}'")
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
                    "pcc_result": result_data if success else None,
                    "error_message": result_data if not success else None,
                }
            
            mode_results.append(result_entry)
            time.sleep(1) # 简单的延迟以避免API速率限制

        # 所有摘要处理完成后，保存该模式的汇总报告
        self._save_mode_report(model_name, mode, mode_results, output_dir)
        logger.info(f"模式 '{mode}' 的所有提取任务已完成。")

def parse_arguments():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description="从医学摘要中提取PCC的脚本 (按模式运行)")
    parser.add_argument("--model-name", type=str, default="deepseek/deepseek-chat", help="要使用的模型名称 (必须在 model_config.json 中定义)")
    parser.add_argument("--model-config", type=str, default="data_process/file_process/pdf_process/model_config.json", help="模型配置文件的路径")
    parser.add_argument("--abstract-file", type=str, default="data_process/prompts/abstract.json", help="包含摘要的JSON文件的路径")
    parser.add_argument("--output-dir", type=str, default="output", help="保存结果的输出目录")
    # 新增的必需参数 --mode
    parser.add_argument(
        "--mode", 
        type=str, 
        required=True, 
        choices=["pcc_basic", "pcc_with_question"],
        help="本次实验要使用的PCC提取提示词模式"
    )
    return parser.parse_args()


def main():
    """主函数"""
    args = parse_arguments()
    # 适用于PCC模型的示例问题和上下文
    pcc_info = {
        "Question": "What is the blood pressure control target for hypertensive patients with atrial fibrillation?",
        "P": "Hypertensive patients with atrial fibrillation",
        "Concept": "Blood pressure control targets and management strategies",
        "Context": "Clinical practice or healthcare settings"
    }
    try:
        extractor = PCCAbstractExtractor(
            model_config_path=args.model_config,
            abstract_file_path=args.abstract_file,
            question_pcc=pcc_info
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
python -m data_process.prompts.pcc_extract_pdf --mode pcc_basic

python -m data_process.prompts.pcc_extract_pdf --mode pcc_with_question
'''