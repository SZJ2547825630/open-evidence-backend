#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
抽取结果存储管理类
支持数据库存储（优先）和本地文件存储（回退）
用于缓存和复用PICO/PI-Co/PCC的抽取和重写结果
"""

import json
import os
from typing import Dict, Any, Optional, List
from hashlib import md5
from sqlalchemy.orm import Session

from app.utils.logger import get_logger

logger = get_logger(__name__)

# 尝试导入数据库服务层
try:
    from app.services.RAG_services.extraction_cache_service import (
        get_query_extraction_from_db,
        save_query_extraction_to_db,
        get_doc_extraction_from_db,
        batch_get_doc_extractions_from_db,
        batch_get_doc_extractions_by_dois_from_db,
        backfill_doc_extraction_dois_by_abstract_hash_from_db,
        save_doc_extraction_to_db
    )
    DB_SERVICE_AVAILABLE = True
except ImportError:
    DB_SERVICE_AVAILABLE = False
    logger.warning("数据库服务层未找到，将仅使用本地文件缓存")


def compute_mdhash_id(content: str, prefix: str = "") -> str:
    """
    计算内容的MD5哈希值并添加前缀
    
    功能:
        1. 计算输入字符串的MD5哈希值
        2. 可选择性地添加前缀
    
    参数:
        content: 要计算哈希的输入字符串
        prefix: 要添加到哈希值前面的前缀字符串
    
    返回:
        包含前缀的MD5哈希字符串
    """
    return prefix + md5(content.encode()).hexdigest()


class ExtractionCache:
    """
    抽取结果存储管理类
    支持数据库存储（优先）和本地文件存储（回退）
    用于缓存query的抽取/重写结果和doc的抽取结果
    """
    
    def __init__(
        self,
        cache_dir: str = "./cache/extraction_results",
        use_db: bool = True,
        use_short_session: bool = True,
    ):
        """
        初始化抽取结果缓存管理器
        
        Args:
            cache_dir: 缓存文件存储目录（用于本地文件回退）
            use_db: 是否优先使用数据库存储（默认 True）。如果为 True 且 DB_SERVICE_AVAILABLE，则优先使用数据库；否则使用本地文件存储。
                   注意：数据库会话需要在每次方法调用时作为参数传入，以确保线程安全和并发安全
        """
        self.cache_dir = cache_dir
        self.use_db = use_db and DB_SERVICE_AVAILABLE  # 是否优先使用数据库存储
        # 使用短会话进行 DB 读写，避免在 LLM 调用期间占用连接
        self.use_short_session = use_short_session
        
        if self.use_db:
            logger.info("抽取结果缓存管理器：配置为优先使用数据库存储（数据库会话将在每次方法调用时作为参数传入）")
            if self.use_short_session:
                logger.info("抽取结果缓存管理器：启用短会话模式（每次DB操作创建/关闭会话）")
        else:
            if not DB_SERVICE_AVAILABLE:
                logger.warning("数据库服务层未找到，将仅使用本地文件缓存")
            else:
                logger.warning(f"抽取结果缓存管理器：配置为使用本地文件存储，缓存目录: {cache_dir}")
        os.makedirs(cache_dir, exist_ok=True)
        
        # 定义缓存文件路径
        self.query_cache_file = os.path.join(cache_dir, "query_extractions.json")
        self.doc_cache_file = os.path.join(cache_dir, "doc_extractions.json")
        
        # 加载缓存数据
        self.query_cache = self._load_cache(self.query_cache_file)
        self.doc_cache = self._load_cache(self.doc_cache_file)
        
        logger.info(f"Query缓存: {len(self.query_cache.get('querys', []))} 条记录")
        logger.info(f"Doc缓存: {len(self.doc_cache.get('querys', []))} 条记录")
    
    def set_db(self, db: Optional[Session]):
        """
        动态设置数据库会话（已弃用，保留仅为向后兼容）
        
        注意：推荐在方法调用时直接传入 db 参数，而不是使用此方法。
        这样可以确保线程安全和并发安全。
        
        Args:
            db: 数据库会话（可选）
        """
        logger.warning("ExtractionCache.set_db() 已弃用，推荐在方法调用时直接传入 db 参数")
        # 此方法保留仅为向后兼容，但不推荐使用

    def _get_db_for_op(self, db: Optional[Session], op: str) -> tuple[Optional[Session], bool]:
        """
        返回用于本次 DB 操作的会话。
        若启用短会话且传入了 db，会创建新的短会话并返回。
        """
        if not (self.use_db and db):
            return db, False
        if not self.use_short_session:
            return db, False
        try:
            from app.db.base import SessionLocal

            short_db = SessionLocal()
            return short_db, True
        except Exception as e:
            logger.warning(f"{op}: 无法创建短会话，回退使用传入会话: {e}")
            return db, False
    
    def _load_cache(self, cache_file: str) -> Dict[str, Any]:
        """加载缓存文件"""
        if os.path.exists(cache_file):
            try:
                with open(cache_file, 'r', encoding='utf-8') as f:
                    cache = json.load(f)
                    # 确保有querys字段
                    if 'querys' not in cache:
                        cache['querys'] = []
                    return cache
            except Exception as e:
                logger.warning(f"加载缓存文件失败 {cache_file}: {e}，将创建新缓存")
                return {"querys": []}
        else:
            return {"querys": []}
    
    def _save_cache(self, cache: Dict[str, Any], cache_file: str):
        """保存缓存文件"""
        try:
            # 确保目录存在
            os.makedirs(os.path.dirname(cache_file), exist_ok=True)
            
            with open(cache_file, 'w', encoding='utf-8') as f:
                json.dump(cache, f, ensure_ascii=False, indent=2)
            logger.debug(f"缓存已保存到: {cache_file}")
        except Exception as e:
            logger.error(f"保存缓存文件失败 {cache_file}: {e}")
    
    def _find_query_entry(self, idx: str) -> Optional[Dict[str, Any]]:
        """查找query缓存条目"""
        for entry in self.query_cache.get('querys', []):
            if entry.get('idx') == idx:
                return entry
        return None
    
    def _find_doc_entry(self, idx: str) -> Optional[Dict[str, Any]]:
        """查找doc缓存条目"""
        for entry in self.doc_cache.get('querys', []):
            if entry.get('idx') == idx:
                return entry
        return None
    
    def get_query_extraction(
        self,
        query: str,
        analysis_type: str,
        result_type: str = "extraction",
        db: Optional[Session] = None
    ) -> Optional[Dict[str, Any]]:
        """
        获取query的抽取或重写结果
        
        Args:
            query: 原始查询文本
            analysis_type: 分析类型（"PICO", "PI-Co", "PCC"）
            result_type: 结果类型（"extraction" 或 "rewrite"）
            db: 数据库会话（可选）。如果提供且 use_db=True，则优先从数据库读取
            
        Returns:
            缓存的结果，如果不存在则返回 None
        """
        # 优先从数据库读取（如果配置为使用数据库且数据库会话可用）
        if self.use_db and db:
            db_for_op, should_close = self._get_db_for_op(db, "get_query_extraction")
            try:
                result = get_query_extraction_from_db(
                    db=db_for_op,
                    query=query,
                    analysis_type=analysis_type,
                    result_type=result_type
                )
                if result:
                    return result
            except Exception as e:
                logger.warning(f"从数据库获取query抽取结果失败，回退到本地文件: {e}")
            finally:
                if should_close and db_for_op is not None:
                    try:
                        db_for_op.close()
                    except Exception:
                        pass
        
        # 回退到本地文件缓存
        if self.use_db and not db:
            logger.warning(f"数据库会话未提供，回退到本地文件缓存获取query的{analysis_type} {result_type}结果")
        idx = compute_mdhash_id(query, prefix="query-")
        entry = self._find_query_entry(idx)
        
        if entry:
            # 构建字段名：{analysis_type}_{result_type}
            field_name = f"{analysis_type}_{result_type}"
            result = entry.get(field_name)
            if result:
                logger.warning(f"从本地文件缓存获取query的{analysis_type} {result_type}结果（回退模式）")
                return result
        
        return None
    
    def save_query_extraction(
        self,
        query: str,
        analysis_type: str,
        result_type: str,
        result: Dict[str, Any],
        db: Optional[Session] = None
    ):
        """
        保存query的抽取或重写结果
        
        Args:
            query: 原始查询文本
            analysis_type: 分析类型（"PICO", "PI-Co", "PCC"）
            result_type: 结果类型（"extraction" 或 "rewrite"）
            result: 要保存的结果
            db: 数据库会话（可选）。如果提供且 use_db=True，则优先保存到数据库
        """
        # 优先保存到数据库（如果配置为使用数据库且数据库会话可用）
        if self.use_db and db:
            db_for_op, should_close = self._get_db_for_op(db, "save_query_extraction")
            try:
                save_query_extraction_to_db(
                    db=db_for_op,
                    query=query,
                    analysis_type=analysis_type,
                    result_type=result_type,
                    result=result
                )
                return  # 如果数据库保存成功，就不需要保存到本地文件
            except Exception as e:
                logger.warning(f"保存到数据库失败，回退到本地文件: {e}")
            finally:
                if should_close and db_for_op is not None:
                    try:
                        db_for_op.close()
                    except Exception:
                        pass
        elif self.use_db and not db:
            logger.warning(f"数据库会话未提供，回退到本地文件存储保存query的{analysis_type} {result_type}结果")
        
        # 回退到本地文件缓存
        idx = compute_mdhash_id(query, prefix="query-")
        entry = self._find_query_entry(idx)
        
        # 构建字段名：{analysis_type}_{result_type}
        field_name = f"{analysis_type}_{result_type}"
        
        if entry:
            # 更新现有条目
            entry[field_name] = result
            if not entry.get('passage'):
                entry['passage'] = query
        else:
            # 创建新条目
            new_entry = {
                "idx": idx,
                "passage": query,
                field_name: result
            }
            self.query_cache['querys'].append(new_entry)
        
        # 保存到文件
        self._save_cache(self.query_cache, self.query_cache_file)
        logger.warning(f"已保存query的{analysis_type} {result_type}结果到本地文件缓存（回退模式）")
    
    def get_query_expansion(
        self,
        query: str,
        analysis_type: str,
        db: Optional[Session] = None
    ) -> Optional[Dict[str, Any]]:
        """
        获取query的完整扩展结果（包含extraction和rewrite）
        
        Args:
            query: 原始查询文本
            analysis_type: 分析类型（"PICO", "PI-Co", "PCC"）
            db: 数据库会话（可选）
            
        Returns:
            包含extraction和rewrite的字典，如果不存在则返回 None
        """
        extraction = self.get_query_extraction(query, analysis_type, "extraction", db=db)
        rewrite = self.get_query_extraction(query, analysis_type, "rewrite", db=db)
        
        if extraction is not None or rewrite is not None:
            return {
                "extraction": extraction,
                "rewrite": rewrite
            }
        
        return None
    
    def save_query_expansion(
        self,
        query: str,
        analysis_type: str,
        extraction: Optional[Dict[str, str]],
        rewrite: Optional[str],
        db: Optional[Session] = None
    ):
        """
        保存query的完整扩展结果（包含extraction和rewrite）
        
        Args:
            query: 原始查询文本
            analysis_type: 分析类型（"PICO", "PI-Co", "PCC"）
            extraction: 抽取结果
            rewrite: 重写结果
            db: 数据库会话（可选）
        """
        if extraction is not None:
            self.save_query_extraction(query, analysis_type, "extraction", extraction, db=db)
        
        if rewrite is not None:
            self.save_query_extraction(query, analysis_type, "rewrite", {"expanded_query": rewrite}, db=db)
    
    def get_doc_extraction(
        self,
        abstract: str,
        analysis_type: str,
        db: Optional[Session] = None
    ) -> Optional[List[Dict[str, Any]]]:
        """
        获取doc（摘要）的抽取结果
        
        Args:
            abstract: 文档摘要文本
            analysis_type: 分析类型（"PICO", "PI-Co", "PCC"）
            db: 数据库会话（可选）。如果提供且 use_db=True，则优先从数据库读取
            
        Returns:
            缓存的结果列表，如果不存在则返回 None
        """
        # 优先从数据库读取（如果配置为使用数据库且数据库会话可用）
        if self.use_db and db:
            db_for_op, should_close = self._get_db_for_op(db, "get_doc_extraction")
            try:
                result = get_doc_extraction_from_db(
                    db=db_for_op,
                    abstract=abstract,
                    analysis_type=analysis_type
                )
                if result:
                    return result
            except Exception as e:
                logger.warning(f"从数据库获取doc抽取结果失败，回退到本地文件: {e}")
            finally:
                if should_close and db_for_op is not None:
                    try:
                        db_for_op.close()
                    except Exception:
                        pass
        
        # 回退到本地文件缓存
        if self.use_db and not db:
            logger.warning(f"数据库会话未提供，回退到本地文件缓存获取doc的{analysis_type}抽取结果")
        idx = compute_mdhash_id(abstract, prefix="abstract-")
        entry = self._find_doc_entry(idx)
        
        if entry:
            # doc的抽取结果字段名：{analysis_type}_extraction
            field_name = f"{analysis_type}_extraction"
            result = entry.get(field_name)
            if result:
                logger.warning(f"从本地文件缓存获取doc的{analysis_type}抽取结果（回退模式）")
                # 确保返回列表格式
                if isinstance(result, list):
                    return result
                elif isinstance(result, dict):
                    return [result]
                else:
                    logger.warning(f"缓存中的抽取结果格式不正确: {type(result)}")
                    return None
        
        return None
    
    def batch_get_doc_extractions(
        self,
        abstracts: List[str],
        analysis_type: str,
        dois: Optional[List[str]] = None,
        db: Optional[Session] = None
    ) -> Dict[str, Optional[List[Dict[str, Any]]]]:
        """
        批量获取doc（摘要）的抽取结果
        
        Args:
            abstracts: 文档摘要文本列表
            analysis_type: 分析类型（"PICO", "PI-Co", "PCC"）
            dois: 文档DOI列表（可选，用于辅助查找，长度应与abstracts相同）
            db: 数据库会话（可选）。如果提供且 use_db=True，则优先从数据库读取
            
        Returns:
            字典，键为abstract，值为抽取结果列表（如果不存在则为None）
            格式: {abstract: Optional[List[Dict[str, Any]]]}
        """
        # 优先从数据库读取（如果配置为使用数据库且数据库会话可用）
        if self.use_db and db:
            db_for_op, should_close = self._get_db_for_op(db, "batch_get_doc_extractions")
            try:
                results = batch_get_doc_extractions_from_db(
                    db=db_for_op,
                    abstracts=abstracts,
                    analysis_type=analysis_type,
                    dois=dois
                )
                return results
            except Exception as e:
                logger.warning(f"从数据库批量获取失败，回退到本地文件: {e}")
            finally:
                if should_close and db_for_op is not None:
                    try:
                        db_for_op.close()
                    except Exception:
                        pass
        elif self.use_db and not db:
            logger.warning(f"数据库会话未提供，回退到本地文件缓存批量获取doc抽取结果")
        
        # 回退到本地文件缓存
        # 构建abstract到idx的映射
        abstract_to_idx = {
            abstract: compute_mdhash_id(abstract, prefix="abstract-")
            for abstract in abstracts
        }
        
        # 构建要查找的idx集合（使用set提高查找效率）
        target_idx_set = set(abstract_to_idx.values())
        
        # 如果提供了DOI列表，构建DOI集合用于预过滤
        target_dois_set = None
        if dois and len(dois) == len(abstracts):
            target_dois_set = set(dois)
        
        # 构建idx到entry的映射（一次性遍历所有条目）
        idx_to_entry = {}
        field_name = f"{analysis_type}_extraction"
        
        # 如果提供了DOI，先通过DOI过滤，减少需要检查的条目数
        entries_to_check = self.doc_cache.get('querys', [])
        if target_dois_set:
            # 先通过DOI过滤（如果entry中有DOI字段）
            entries_to_check = [
                entry for entry in entries_to_check
                if entry.get('doi') in target_dois_set or entry.get('idx') in target_idx_set
            ]
        
        for entry in entries_to_check:
            idx = entry.get('idx')
            if idx in target_idx_set:  # O(1) 查找
                idx_to_entry[idx] = entry
        
        # 构建结果字典
        results = {}
        for i, abstract in enumerate(abstracts):
            idx = abstract_to_idx[abstract]
            entry = idx_to_entry.get(idx)
            
            if entry:
                result = entry.get(field_name)
                if result:
                    # 确保返回列表格式
                    if isinstance(result, list):
                        results[abstract] = result
                    elif isinstance(result, dict):
                        results[abstract] = [result]
                    else:
                        logger.warning(f"缓存中的抽取结果格式不正确: {type(result)}")
                        results[abstract] = None
                else:
                    results[abstract] = None
            else:
                results[abstract] = None
        
        hit_count = len([v for v in results.values() if v is not None])
        if hit_count > 0:
            logger.warning(f"批量从本地文件缓存获取doc抽取结果: {hit_count}/{len(abstracts)} 个命中（回退模式）")
        return results

    def batch_get_doc_extractions_by_dois(
        self,
        dois: List[str],
        analysis_type: str,
        db: Optional[Session] = None
    ) -> Dict[str, Optional[List[Dict[str, Any]]]]:
        """
        按 DOI 批量获取 doc 抽取结果（优先走数据库）。

        注意：本地文件缓存目前主要按 abstract hash 存储，此处若无数据库会话则返回 None。
        """
        # 优先从数据库读取
        if self.use_db and db:
            db_for_op, should_close = self._get_db_for_op(db, "batch_get_doc_extractions_by_dois")
            try:
                return batch_get_doc_extractions_by_dois_from_db(
                    db=db_for_op,
                    dois=dois,
                    analysis_type=analysis_type
                )
            except Exception as e:
                logger.warning(f"从数据库按DOI批量获取失败，回退到None: {e}")
            finally:
                if should_close and db_for_op is not None:
                    try:
                        db_for_op.close()
                    except Exception:
                        pass

        return {d: None for d in dois if d}

    def backfill_doc_extraction_dois_by_abstracts(
        self,
        doi_to_abstract: Dict[str, str],
        analysis_type: str,
        db: Optional[Session] = None
    ) -> int:
        """
        对已存在的 doc_extractions 记录回填 doi（批量更新）。

        仅用于：DOI 查询未命中，但按 abstract/hash 能命中抽取结果的场景。
        """
        if not (self.use_db and db):
            return 0
        if not doi_to_abstract:
            return 0

        # 使用与服务层一致的 md5(abstract) 作为 abstract_hash
        from hashlib import md5
        abstract_hash_to_doi = {md5(a.encode()).hexdigest(): d for d, a in doi_to_abstract.items() if d and a}

        db_for_op, should_close = self._get_db_for_op(db, "backfill_doc_extraction_dois_by_abstracts")
        try:
            return backfill_doc_extraction_dois_by_abstract_hash_from_db(
                db=db_for_op,
                abstract_hash_to_doi=abstract_hash_to_doi,
                analysis_type=analysis_type
            )
        except Exception as e:
            logger.warning(f"回填doc_extractions.doi失败: {e}")
            return 0
        finally:
            if should_close and db_for_op is not None:
                try:
                    db_for_op.close()
                except Exception:
                    pass
    
    def save_doc_extraction(
        self,
        abstract: str,
        analysis_type: str,
        extraction: List[Dict[str, Any]],
        doi: Optional[str] = None,
        db: Optional[Session] = None
    ):
        """
        保存doc（摘要）的抽取结果
        
        Args:
            abstract: 文档摘要文本
            analysis_type: 分析类型（"PICO", "PI-Co", "PCC"）
            extraction: 抽取结果列表（或单个字典，会自动转换为列表）
            doi: 文档DOI（可选，用于辅助查找）
            db: 数据库会话（可选）。如果提供且 use_db=True，则优先保存到数据库
        """
        # 确保 extraction 是列表格式
        if isinstance(extraction, dict):
            extraction = [extraction]
        elif not isinstance(extraction, list):
            logger.warning(f"抽取结果格式不正确，期望列表或字典，得到: {type(extraction)}")
            return
        
        # 优先保存到数据库（如果配置为使用数据库且数据库会话可用）
        if self.use_db and db:
            db_for_op, should_close = self._get_db_for_op(db, "save_doc_extraction")
            try:
                save_doc_extraction_to_db(
                    db=db_for_op,
                    abstract=abstract,
                    analysis_type=analysis_type,
                    extraction=extraction,
                    doi=doi
                )
                return  # 如果数据库保存成功，就不需要保存到本地文件
            except Exception as e:
                logger.warning(f"保存到数据库失败，回退到本地文件: {e}")
            finally:
                if should_close and db_for_op is not None:
                    try:
                        db_for_op.close()
                    except Exception:
                        pass
        elif self.use_db and not db:
            logger.warning(f"数据库会话未提供，回退到本地文件存储保存doc的{analysis_type}抽取结果")
        
        # 回退到本地文件缓存
        idx = compute_mdhash_id(abstract, prefix="abstract-")
        entry = self._find_doc_entry(idx)
        
        # doc的抽取结果字段名：{analysis_type}_extraction
        field_name = f"{analysis_type}_extraction"
        
        if entry:
            # 更新现有条目
            entry[field_name] = extraction
            if not entry.get('passage'):
                entry['passage'] = abstract
            # 如果提供了DOI且条目中没有，则添加
            if doi and not entry.get('doi'):
                entry['doi'] = doi
        else:
            # 创建新条目
            new_entry = {
                "idx": idx,
                "passage": abstract,
                field_name: extraction
            }
            if doi:
                new_entry['doi'] = doi
            self.doc_cache['querys'].append(new_entry)
        
        # 保存到文件
        self._save_cache(self.doc_cache, self.doc_cache_file)
        logger.warning(f"已保存doc的{analysis_type}抽取结果到本地文件缓存（{len(extraction)} 个结果，回退模式）")
    
    def update_doc_doi(self, abstract: str, doi: str) -> bool:
        """
        更新文档条目的DOI字段（如果条目存在但没有DOI）
        
        Args:
            abstract: 文档摘要文本
            doi: 文档DOI
            
        Returns:
            如果成功更新则返回True，否则返回False
        """
        idx = compute_mdhash_id(abstract, prefix="abstract-")
        entry = self._find_doc_entry(idx)
        
        if entry and not entry.get('doi'):
            entry['doi'] = doi
            self._save_cache(self.doc_cache, self.doc_cache_file)
            logger.debug(f"已更新文档条目的DOI: {doi}")
            return True
        
        return False
    
    def clear_cache(self, cache_type: Optional[str] = None):
        """
        清空缓存
        
        Args:
            cache_type: 缓存类型（"query", "doc", None表示清空所有）
        """
        if cache_type is None or cache_type == "query":
            self.query_cache = {"querys": []}
            self._save_cache(self.query_cache, self.query_cache_file)
            logger.info("Query缓存已清空")
        
        if cache_type is None or cache_type == "doc":
            self.doc_cache = {"querys": []}
            self._save_cache(self.doc_cache, self.doc_cache_file)
            logger.info("Doc缓存已清空")

