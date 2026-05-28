#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
统一的 Prompt 构建器基类
用于 PICO、PI-Co、PCC 的抽取和重写
"""

import json
import random
import os
from typing import List, Dict, Any, Optional
from pathlib import Path

from app.utils.logger import get_logger
logger = get_logger(__name__)


class BasePromptBuilder:
    """
    统一的 Prompt 构建器基类
    """
    
    def __init__(self, analysis_type: str, disease: str = "Hypertension", config_path: Optional[str] = None):
        """
        初始化 Prompt 构建器
        
        Args:
            analysis_type: 分析类型（"PICO", "PI-Co", "PCC"）
            disease: 疾病领域（默认 "Hypertension"）
            config_path: 配置文件路径，如果为 None 则使用默认路径
        """
        self.analysis_type = analysis_type
        self.disease = disease
        
        # 加载配置文件
        if config_path is None:
            config_path = os.path.join(
                os.path.dirname(__file__),
                "prompt_config.json"
            )
        
        self.config = self._load_config(config_path)
        self.gold_standard_data = self._load_examples()
    
    def _load_config(self, config_path: str) -> Dict[str, Any]:
        """加载配置文件"""
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except FileNotFoundError:
            logger.error(f"配置文件未找到: {config_path}")
            raise
        except json.JSONDecodeError as e:
            logger.error(f"配置文件JSON解析失败: {config_path} - {e}")
            raise
    
    def _load_examples(self) -> List[Dict[str, str]]:
        """
        加载示例数据（子类需要实现）
        """
        raise NotImplementedError("子类必须实现 _load_examples 方法")
    
    def get_extract_config(self) -> Dict[str, Any]:
        """获取抽取配置"""
        extract_configs = self.config.get("extract_query", {})
        return extract_configs.get(self.analysis_type, {})
    
    def get_rewriter_config(self) -> Dict[str, Any]:
        """获取重写器配置"""
        rewriter_configs = self.config.get("question_rewriter", {})
        return rewriter_configs.get(self.analysis_type, {})
    
    def _format_example(self, example: Dict[str, str], index: int) -> str:
        """
        格式化单个示例为字符串（子类需要实现）
        """
        raise NotImplementedError("子类必须实现 _format_example 方法")
    
    def get_examples(self, num_examples: int = 4, random_seed: Optional[int] = None) -> str:
        """
        获取指定数量的示例字符串
        """
        if not self.gold_standard_data:
            return "No examples available."
        
        if random_seed is not None:
            random.seed(random_seed)
        
        num_to_sample = min(num_examples, len(self.gold_standard_data))
        selected_examples = random.sample(self.gold_standard_data, num_to_sample)
        
        formatted_examples = [
            self._format_example(example, i)
            for i, example in enumerate(selected_examples, 1)
        ]
        
        return "\n\n".join(formatted_examples)
    
    def build_prompt(
        self,
        question_to_analyze: str,
        num_examples: int = 4,
        random_seed: Optional[int] = None
    ) -> str:
        """
        构建完整的抽取 prompt
        """
        extract_config = self.get_extract_config()
        template = extract_config.get("template", "")
        experience = extract_config.get("experience", "")
        few_shot_str = self.get_examples(num_examples, random_seed)
        
        final_prompt = template.format(
            disease=self.disease,
            experience=experience,
            few_shot=few_shot_str,
            question_to_analyze=question_to_analyze
        )
        
        return final_prompt
    
    def get_rewriter_template(self) -> str:
        """获取重写器模板"""
        rewriter_config = self.get_rewriter_config()
        return rewriter_config.get("template", "")
    
    def get_required_keys(self) -> List[str]:
        """获取必需的键列表"""
        extract_config = self.get_extract_config()
        return extract_config.get("required_keys", [])
    
    def get_statistics(self) -> Dict[str, Any]:
        """获取示例数据的统计信息"""
        return {
            "total_samples": len(self.gold_standard_data),
            "target_disease": self.disease,
            "analysis_type": self.analysis_type
        }

