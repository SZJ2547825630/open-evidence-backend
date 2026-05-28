#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文档抽取器
用于对文档摘要进行PICO/PI-Co/PCC抽取，并管理缓存
"""

import os
import traceback
from typing import Dict, Any, Optional, List, Union
from sqlalchemy.orm import Session

from app.utils.logger import get_logger
from app.utils.llm_config import get_default_llm_model_name

# 动态导入以避免循环依赖或特定环境缺失问题
try:
    from app.utils.prompts.paradigm_extractor import MedicalAbstractParadigmExtractor
    from app.utils.file_process.pico_process.extraction_cache import ExtractionCache
except ImportError as e:
    # 仅记录警告，允许程序继续启动（但在调用时会报错）
    get_logger(__name__).warning(f"无法导入文档抽取模块: {e}")
    MedicalAbstractParadigmExtractor = None
    ExtractionCache = None

logger = get_logger(__name__)


class DocumentExtractor:
    """
    文档抽取器：封装大模型抽取逻辑与缓存管理
    """

    def __init__(
        self,
        model_config_path: str,
        prompts_json_path: Optional[str] = None,
        default_model_name: Optional[str] = None,
        cache_dir: Optional[str] = None,
        use_db: bool = True
    ):
        if not MedicalAbstractParadigmExtractor or not ExtractionCache:
            raise ImportError("文档抽取模块未正确导入，请检查环境依赖")

        if not default_model_name:
            default_model_name = get_default_llm_model_name()

        # 1. 确定 Prompt 路径
        if prompts_json_path is None:
            import app.utils.prompts.paradigm_extractor as prompts_module
            prompts_json_path = os.path.join(os.path.dirname(prompts_module.__file__), 'paradigm_prompts.json')

        # 2. 确定缓存路径
        if cache_dir is None:
            import app
            # 定位到项目根目录下的 cache/extraction_results
            project_root = os.path.dirname(os.path.dirname(app.__file__))
            cache_dir = os.path.join(project_root, "cache", "extraction_results")

        # 3. 初始化组件
        self.extractor = MedicalAbstractParadigmExtractor(
            model_config_path=model_config_path,
            prompts_json_path=prompts_json_path,
            default_model_name=default_model_name
        )
        self.cache = ExtractionCache(cache_dir=cache_dir, use_db=use_db)
        
        logger.info(f"文档抽取器初始化完成，模型: {default_model_name}")

    def _format_result(self, result: Any) -> Optional[List[Dict[str, Any]]]:
        """
        内部辅助函数：统一返回格式为 List[Dict] 或 None
        """
        if result is None:
            return None
        return result if isinstance(result, list) else [result]

    def extract_document(
        self,
        title: str,
        abstract: str,
        doi: str,
        analysis_type: str,
        use_cache: bool = True,
        db: Optional[Session] = None
    ) -> Optional[List[Dict[str, Any]]]:
        """
        核心抽取方法：优先查缓存，无缓存则调用LLM抽取并保存
        """
        if not abstract or not abstract.strip():
            logger.warning(f"文档摘要为空（DOI: {doi}），跳过抽取")
            return None

        # 1. 检查缓存
        if use_cache:
            cached_result = self.cache.get_doc_extraction(abstract, analysis_type, db=db)
            if cached_result is not None:
                # 若缓存命中且有DOI，尝试回填DOI信息到缓存记录中
                if doi:
                    self.cache.update_doc_doi(abstract, doi)
                return self._format_result(cached_result)

        # 2. 调用LLM进行抽取
        logger.info(f"开始抽取文档（DOI: {doi}, {analysis_type}）...")
        try:
            extracted_data = self.extractor.extract(
                title=title,
                abstract=abstract,
                paradigm=analysis_type,
                temperature=0.1,
                max_tokens=2048
            )

            if not extracted_data:
                logger.warning(f"抽取结果为空（DOI: {doi}, {analysis_type}）")
                return None

            # 3. 写入缓存
            if use_cache:
                self.cache.save_doc_extraction(abstract, analysis_type, extracted_data, doi=doi, db=db)

            logger.info(f"抽取完成（DOI: {doi}），获得 {len(extracted_data)} 条结果")
            return extracted_data

        except Exception as e:
            logger.error(f"抽取异常（DOI: {doi}）: {e}")
            logger.debug(traceback.format_exc())
            return None

    def get_extraction_by_doi(
        self,
        doi: str,
        abstract: str,
        analysis_type: str,
        db: Optional[Session] = None
    ) -> Optional[List[Dict[str, Any]]]:
        """
        通过 DOI 获取结果（实际上依赖 Abstract 查缓存）
        """
        # 注意：缓存基于 abstract hash，doi 仅用于日志或上下文
        result = self.cache.get_doc_extraction(abstract, analysis_type, db=db)
        return self._format_result(result)

    def get_extraction_by_abstract(
        self,
        abstract: str,
        analysis_type: str,
        db: Optional[Session] = None
    ) -> Optional[List[Dict[str, Any]]]:
        """
        通过 Abstract 获取缓存结果
        """
        result = self.cache.get_doc_extraction(abstract, analysis_type, db=db)
        return self._format_result(result)

    def batch_get_extractions_by_abstracts(
        self,
        abstracts: List[str],
        analysis_type: str,
        dois: Optional[List[str]] = None,
        db: Optional[Session] = None
    ) -> Dict[str, Optional[List[Dict[str, Any]]]]:
        """
        批量获取缓存结果
        Returns: {abstract: List[Dict] | None}
        """
        return self.cache.batch_get_doc_extractions(abstracts, analysis_type, dois=dois, db=db)

    def batch_get_extractions_by_dois(
        self,
        dois: List[str],
        analysis_type: str,
        db: Optional[Session] = None
    ) -> Dict[str, Optional[List[Dict[str, Any]]]]:
        """
        按 DOI 批量获取缓存结果（推荐）。
        Returns: {doi: List[Dict] | None}
        """
        results = self.cache.batch_get_doc_extractions_by_dois(dois, analysis_type, db=db)
        # 统一格式化
        return {doi: self._format_result(v) for doi, v in results.items()}

    def backfill_doc_extraction_dois_by_abstracts(
        self,
        doi_to_abstract: Dict[str, str],
        analysis_type: str,
        db: Optional[Session] = None
    ) -> int:
        """
        如果 DOI 查询未命中但按 abstract/hash 命中抽取结果，则将 doi 回填写入 MySQL。
        """
        return self.cache.backfill_doc_extraction_dois_by_abstracts(
            doi_to_abstract=doi_to_abstract,
            analysis_type=analysis_type,
            db=db
        )