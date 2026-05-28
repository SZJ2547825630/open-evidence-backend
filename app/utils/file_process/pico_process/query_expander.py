#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
问题扩展模块
用于根据analysis_type对查询问题进行扩展（PICO/PI-Co/PCC抽取 + 问题重写）
"""

import json
import re
import os
from typing import Dict, Any, Optional, List
from sqlalchemy.orm import Session

from app.utils.logger import get_logger
from app.utils.file_process.pico_process.extraction_cache import ExtractionCache

# 导入依赖
try:
    from app.utils.utils.openai_llm import OpenAICompatibleClient, create_client
    from app.utils.prompts.old.pico_extract_query import PICDecompositionPromptBuilder
    from app.utils.prompts.old.pcc_extract_query import PCCDecompositionPromptBuilder
    # PI-Co 导入
    try:
        from app.utils.prompts.old.pi_co_extract_query import PICoDecompositionPromptBuilder
    except ImportError:
        PICoDecompositionPromptBuilder = None
except ImportError as e:
    create_client = None
    PICDecompositionPromptBuilder = None
    PCCDecompositionPromptBuilder = None
    PICoDecompositionPromptBuilder = None
    print(f"警告：核心依赖库缺失: {e}")

logger = get_logger(__name__)


class QueryExpander:
    """
    问题扩展器
    支持 PICO, PI-Co, PCC 等模式的元素抽取与问题重写
    """

    def __init__(
        self,
        llm_model_config_path: str,
        llm_model_name: str,
        disease: str = "Hypertension",
        cache_dir: Optional[str] = None,
        use_db: bool = True,
        prompt_config_path: Optional[str] = None
    ):
        if not create_client:
            raise ImportError("未找到关键依赖库，请检查环境配置。")

        self.llm_model_name = llm_model_name
        self.disease = disease
        
        # 1. 初始化缓存
        if cache_dir is None:
            import app
            project_root = os.path.dirname(os.path.dirname(app.__file__))
            cache_dir = os.path.join(project_root, "cache", "extraction_results")
        self.extraction_cache = ExtractionCache(cache_dir=cache_dir, use_db=use_db)

        # 2. 初始化 LLM Client
        self._init_llm_client(llm_model_config_path)

        # 3. 加载 Prompt 配置
        if prompt_config_path is None:
            prompt_config_path = os.path.join(os.path.dirname(__file__), "query_expander_prompts.json")
        self.prompt_config = self._load_prompt_config(prompt_config_path)

        # 4. 初始化抽取构建器 (Builder)
        self._init_builders()

        logger.info(f"问题扩展器初始化完成，使用模型: {llm_model_name}")

    def _init_llm_client(self, config_path: str):
        """初始化 LLM 客户端"""
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                config = json.load(f)
            
            model_info = config.get('models', {}).get(self.llm_model_name)
            if not model_info:
                raise ValueError(f"在配置文件中未找到该模型: {self.llm_model_name}")

            self.llm_client = create_client(
                api_key=model_info.get('api_key'),
                base_url=model_info.get('base_url'),
                model=model_info.get('model')
            )
        except Exception as e:
            logger.error(f"初始化 LLM 客户端失败: {e}")
            raise

    def _load_prompt_config(self, path: str) -> Dict:
        """加载 Prompt 配置文件"""
        try:
            with open(path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            logger.warning(f"无法从 {path} 加载提示词配置: {e}。将使用默认设置（可能会失败）。")
            return {}

    def _init_builders(self):
        """初始化不同类型的抽取构建器"""
        # 这里的 config_path 指向旧的 builder 配置文件路径
        import app.utils.prompts.base_prompt_builder as prompts_module
        base_config_path = os.path.join(os.path.dirname(prompts_module.__file__), 'prompt_config.json')
        
        self.extract_builders = {}
        
        if PICDecompositionPromptBuilder:
            self.extract_builders["PICO"] = PICDecompositionPromptBuilder(self.disease, base_config_path)
        if PICoDecompositionPromptBuilder:
            self.extract_builders["PI-Co"] = PICoDecompositionPromptBuilder(self.disease, base_config_path)
        if PCCDecompositionPromptBuilder:
            self.extract_builders["PCC"] = PCCDecompositionPromptBuilder(self.disease, base_config_path)

    # ================= 工具方法 =================

    @staticmethod
    def _parse_json_from_response(response: str) -> Optional[Dict]:
        """从 LLM 响应中提取并解析 JSON"""
        try:
            # 1. 尝试提取 Markdown 代码块
            json_match = re.search(r'```json\s*(\{.*?\})\s*```', response, re.DOTALL)
            if json_match:
                return json.loads(json_match.group(1))
            
            # 2. 尝试提取纯 JSON 结构
            match = re.search(r'\{.*\}', response, re.DOTALL)
            if match:
                return json.loads(match.group(0))
            
            # 3. 尝试直接解析
            return json.loads(response)
        except (json.JSONDecodeError, AttributeError):
            return None

    # ================= 核心逻辑：通用抽取与重写 =================

    def _execute_extraction(self, query: str, analysis_type: str, db: Optional[Session] = None) -> Optional[Dict[str, str]]:
        """
        通用的元素抽取逻辑 (PICO/PI-Co/PCC)
        """
        # 1. 查缓存
        cached = self.extraction_cache.get_query_extraction(query, analysis_type, "extraction", db=db)
        if cached:
            return cached

        # 2. 获取 Builder
        builder = self.extract_builders.get(analysis_type)
        if not builder:
            logger.warning(f"未找到该分析类型的抽取构建器: {analysis_type}")
            return None

        # 3. 构建 Prompt 并调用 LLM
        try:
            prompt = builder.build_prompt(question_to_analyze=query, num_examples=4, random_seed=42)
            logger.info(f"正在执行抽取 ({analysis_type})...")
            
            response = self.llm_client.simple_chat(message=prompt, temperature=0.3, max_tokens=2000)
            result = self._parse_json_from_response(response)

            if not result:
                logger.warning(f"解析 {analysis_type} 的 JSON 结果失败。响应片段: {response[:100]}")
                return None

            # 验证字段
            required_keys = builder.get_required_keys()
            if not all(k in result for k in required_keys):
                logger.warning(f"{analysis_type} 抽取结果字段不完整: {result}")
                return None

            # 4. 存缓存
            logger.info(f"{analysis_type} 抽取成功。")
            self.extraction_cache.save_query_extraction(query, analysis_type, "extraction", result, db=db)
            return result

        except Exception as e:
            logger.error(f"{analysis_type} 抽取过程中出错: {e}")
            return None

    def _execute_rewrite(self, query: str, extraction: Dict[str, str], analysis_type: str, db: Optional[Session] = None) -> Optional[str]:
        """
        通用的问题重写逻辑
        """
        # 1. 查缓存
        cached = self.extraction_cache.get_query_extraction(query, analysis_type, "rewrite", db=db)
        if cached and cached.get("expanded_query"):
            return cached.get("expanded_query")

        # 2. 获取 Prompt 配置
        config = self.prompt_config.get(analysis_type)
        if not config:
            logger.warning(f"未找到 {analysis_type} 的提示词配置")
            return None

        # 3. 组装 Prompt
        try:
            # 格式化提取到的信息
            extraction_str = config.get("extraction_format", "").format(**extraction)
            
            full_prompt = (
                f"{config['rewrite_system_prompt']}\n\n"
                f"The rewritten question should be suitable for defining a literature search strategy.\n\n"
                f"# Guidelines:\n{config['guidelines']}\n\n"
                f"# {analysis_type} Information Extracted:\n{extraction_str}\n\n"
                f"# Your Task:\nRewrite the following clinical question:\n"
                f"**Original Question:**\n{query}\n\n"
                f"**Output Requirement:**\n{self.prompt_config.get('common_output_requirement', '')}"
            )

            logger.info(f"正在执行重写 ({analysis_type})...")
            response = self.llm_client.simple_chat(message=full_prompt, temperature=0.3, max_tokens=1024)
            
            # 清理结果
            rewritten_query = response.strip().strip('"')
            
            logger.info(f"{analysis_type} 重写成功。")
            
            # 4. 存缓存
            self.extraction_cache.save_query_extraction(
                query, analysis_type, "rewrite", {"expanded_query": rewritten_query}, db=db
            )
            return rewritten_query

        except Exception as e:
            logger.error(f"{analysis_type} 重写过程中出错: {e}")
            return None

    # ================= 公共接口 =================

    def expand_query_for_analysis_type(self, query: str, analysis_type: str, db: Optional[Session] = None) -> str:
        """
        主入口：根据类型扩展问题
        流程：检查完整缓存 -> 抽取(Extraction) -> 重写(Rewrite)
        """
        valid_types = ["PICO", "PI-Co", "PCC"]
        if analysis_type not in valid_types:
            logger.warning(f"未知的分析类型: {analysis_type}，返回原始问题。")
            return query

        # 1. 尝试直接获取最终扩展结果
        cached_expansion = self.extraction_cache.get_query_expansion(query, analysis_type, db=db)
        if cached_expansion:
            rewrite_data = cached_expansion.get('rewrite')
            if isinstance(rewrite_data, dict) and rewrite_data.get("expanded_query"):
                logger.info(f"从缓存加载 {analysis_type} 的扩展结果")
                return rewrite_data.get("expanded_query")
            elif isinstance(rewrite_data, str):
                return rewrite_data

        # 2. 执行抽取
        extraction_result = self._execute_extraction(query, analysis_type, db)
        if not extraction_result:
            logger.warning(f"{analysis_type} 抽取失败，返回原始问题。")
            return query

        # 3. 执行重写
        expanded_query = self._execute_rewrite(query, extraction_result, analysis_type, db)
        
        if expanded_query:
            logger.info(f"问题扩展完成 ({analysis_type})\n原始问题: {query}\n扩展后: {expanded_query}")
            return expanded_query
        else:
            logger.warning(f"{analysis_type} 重写失败，返回原始问题。")
            return query

    def get_extraction_for_analysis_type(
        self,
        query: str,
        analysis_type: str,
        db: Optional[Session] = None
    ) -> List[Dict[str, str]]:
        """
        获取指定analysis_type的抽取结果（P、I、C等）
        
        这是公共接口，返回列表格式以保持一致性
        
        Args:
            query: 原始问题
            analysis_type: 分析类型（"PICO", "PI-Co", "PCC"）
            db: 数据库会话（可选），如果提供则优先使用数据库存储抽取结果
            
        Returns:
            抽取结果列表，每个元素是一个字典（包含P、I、C、O等字段）
            如果抽取失败或未找到结果，返回空列表 []
        """
        valid_types = ["PICO", "PI-Co", "PCC"]
        if analysis_type not in valid_types:
            logger.warning(f"未知的分析类型: {analysis_type}")
            return []
        
        # 使用内部的 _execute_extraction 方法
        extraction = self._execute_extraction(query, analysis_type, db)
        
        if extraction:
            # 确保返回列表格式
            if isinstance(extraction, list):
                return extraction
            elif isinstance(extraction, dict):
                return [extraction]
            else:
                logger.warning(f"抽取结果格式不正确: {type(extraction)}")
                return []
        
        return []
    
    def clear_cache(self):
        """清空缓存"""
        self.extraction_cache.clear_cache("query")
        logger.info("缓存已清空。")

# ================= 测试代码 =================
if __name__ == "__main__":
    # 模拟环境下的简易测试
    import sys
    
    # 假设这里有一个合法的配置路径
    config_path = "app/services/model_config.json"
    
    if os.path.exists(config_path):
        try:
            expander = QueryExpander(
                llm_model_config_path=config_path,
                llm_model_name="qwen3-max",
                disease="Hypertension"
            )
            
            q = "What is the blood pressure control target for hypertensive patients with atrial fibrillation?"
            print(f"原始问题: {q}")
            
            # 测试 PICO
            res = expander.expand_query_for_analysis_type(q, "PCC")
            print(f"PICO 扩展结果: {res}")
            
        except Exception as e:
            print(f"初始化失败: {e}")
    else:
        print("未找到模型配置文件，跳过测试。")