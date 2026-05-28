#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
统一的问题重写器基类
用于 PICO、PI-Co、PCC 的问题重写
"""

import os
import sys
import json
import time
import argparse
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Tuple, Optional

try:
    from app.utils.utils.openai_llm import OpenAICompatibleClient, create_client
except ImportError:
    print("错误: 无法导入 'OpenAICompatibleClient'。请确保 'app/utils/utils/openai_llm.py' 路径正确。")
    sys.exit(1)

# --- 配置日志 ---
from app.utils.logger import get_logger
logger = get_logger(__name__)


class BaseQuestionRewriter:
    """
    使用LLM将临床问题改写为核心类（基类）
    """
    def __init__(self, model_config_path: str, analysis_type: str, load_example_questions: bool = True, config_path: Optional[str] = None):
        """
        初始化问题改写器

        Args:
            model_config_path (str): 模型配置文件的路径
            analysis_type (str): 分析类型（"PICO", "PI-Co", "PCC"）
            load_example_questions (bool): 是否加载示例问题列表（默认 True，用于批量处理脚本）
            config_path (str): Prompt配置文件路径，如果为 None 则使用默认路径
        """
        self.model_config = self._load_json(model_config_path, "模型配置")
        self.analysis_type = analysis_type
        
        # 根据 analysis_type 初始化对应的 prompt builder 以获取模板
        # 注意：这里只需要获取模板，不需要实际使用 builder 的其他功能
        # 所以我们可以直接加载配置文件来获取模板
        if config_path is None:
            config_path = os.path.join(
                os.path.dirname(__file__),
                "prompt_config.json"
            )
        
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                prompt_config = json.load(f)
            
            rewriter_configs = prompt_config.get("question_rewriter", {})
            rewriter_config = rewriter_configs.get(analysis_type, {})
            self.prompt_template = rewriter_config.get("template", "")
        except Exception as e:
            logger.warning(f"无法加载 prompt 配置文件: {e}，将使用空模板")
            self.prompt_template = ""
        
        # 只有在需要批量处理时才加载示例问题
        if load_example_questions:
            self.hypertension_questions = [
                "What is the blood pressure control target for hypertensive patients under 65 years old without clinical comorbidities?",
                "What is the blood pressure control target for hypertensive patients with atrial fibrillation?",
                "What is the blood pressure control target for hypertensive patients with coronary heart disease?",
                "What is the blood pressure control target for hypertensive patients with heart failure?",
                "What is the blood pressure control target for hypertensive patients with diabetes?",
                "What is the blood pressure control target for elderly hypertensive patients?",
                "What is the recommended blood pressure control target for hypertensive patients with acute hemorrhagic stroke?",
                "At what blood pressure level should antihypertensive treatment be initiated in hypertensive patients with acute ischemic stroke?",
                "What is the recommended blood pressure control target for hypertensive patients with a history of stable stroke (including hemorrhagic and ischemic stroke)?",
                "What is the blood pressure control target for non-dialysis patients with chronic kidney disease (CKD)?"
            ]
            logger.info(f"初始化{analysis_type}问题改写器，加载了 {len(self.model_config.get('models', {}))} 个模型配置。")
            logger.info(f"准备处理 {len(self.hypertension_questions)} 个问题。")
        else:
            self.hypertension_questions = []
            logger.info(f"初始化{analysis_type}问题改写器，加载了 {len(self.model_config.get('models', {}))} 个模型配置。")

    def _load_json(self, file_path: str, file_desc: str) -> Dict:
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except FileNotFoundError:
            logger.error(f"未找到{file_desc}文件: {file_path}")
            sys.exit(1)
        except json.JSONDecodeError as e:
            logger.error(f"{file_desc}文件JSON解析失败: {file_path} - {e}")
            sys.exit(1)

    def _create_llm_client(self, model_name: str) -> OpenAICompatibleClient:
        models = self.model_config.get('models', {})
        if model_name not in models:
            logger.error(f"未在 model_config.json 中找到模型配置: {model_name}")
            sys.exit(1)
        config = models[model_name]
        try:
            client = create_client(api_key=config['api_key'], base_url=config['base_url'], model=config['model'])
            logger.info(f"成功为模型 '{model_name}' 创建客户端。")
            return client
        except Exception as e:
            logger.error(f"为模型 '{model_name}' 创建客户端失败: {e}")
            sys.exit(1)
    
    def rewrite_single_question(self, client: OpenAICompatibleClient, question: str) -> Tuple[bool, str]:
        """使用LLM改写单个问题"""
        prompt = self.prompt_template.format(question=question)
        try:
            start_time = time.time()
            response_text = client.simple_chat(message=prompt, temperature=0.3, max_tokens=1024)
            processing_time = time.time() - start_time
            logger.info(f"模型处理完成 (耗时: {processing_time:.2f}秒)")
            return True, response_text.strip()
        except Exception as e:
            logger.error(f"调用LLM API时发生错误: {e}")
            return False, f"Error during API call: {e}"

    def _save_results(self, model_name: str, results: List[Dict], output_dir: str):
        """将所有改写结果保存到一个JSON文件中"""
        report_dir = Path(output_dir) / f"{self.analysis_type}_Question_Rewrites"
        report_dir.mkdir(parents=True, exist_ok=True)
        
        safe_model_name = model_name.replace("/", "_").replace(":", "_")
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"Rewritten_Questions_{self.analysis_type}_{safe_model_name}_{timestamp}.json"
        
        report_path = report_dir / filename
        
        try:
            with open(report_path, 'w', encoding='utf-8') as f:
                json.dump(results, f, ensure_ascii=False, indent=4)
            logger.info(f"问题改写结果已保存到: {report_path}")
        except Exception as e:
            logger.error(f"保存结果文件失败: {report_path} - {e}")

    def run_rewriting_process(self, model_name: str, output_dir: str):
        """执行完整的问题改写流程"""
        if not self.hypertension_questions:
            logger.warning("未加载示例问题列表，无法执行批量处理。请在初始化时设置 load_example_questions=True")
            return
        
        logger.info("=" * 80)
        logger.info(f"开始{self.analysis_type}问题改写流程: 模型='{model_name}'")
        logger.info("=" * 80)
        
        client = self._create_llm_client(model_name)
        all_results = []
        
        total_questions = len(self.hypertension_questions)
        for i, question in enumerate(self.hypertension_questions):
            logger.info(f"--- [{i+1}/{total_questions}] 正在处理问题: \"{question}\" ---")
            
            success, rewritten_text = self.rewrite_single_question(client, question)
            
            result_entry = {
                "original_question": question,
                "rewritten_question": rewritten_text if success else None,
                "success": success,
                "error_message": rewritten_text if not success else None
            }
            all_results.append(result_entry)
            
            # 简单的API调用间隔
            time.sleep(1)
        
        self._save_results(model_name, all_results, output_dir)
        logger.info("所有问题已处理完毕。")

