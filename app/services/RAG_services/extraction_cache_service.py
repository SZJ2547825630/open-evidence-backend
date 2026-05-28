#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
抽取结果数据库服务层
用于管理查询和文档抽取结果的数据库存储和读取
"""
from typing import Dict, Any, Optional, List
from sqlalchemy.orm import Session
from sqlalchemy import and_, or_, update, case
from sqlalchemy.exc import OperationalError, DisconnectionError, InvalidRequestError, TimeoutError
import logging
from hashlib import md5
import pymysql
import time

from app.models.rag_data import QueryExtraction, DocExtraction, AnalysisType, ResultType

logger = logging.getLogger(__name__)


def _handle_db_error(db: Session, e: Exception, operation: str) -> bool:
    """
    处理数据库错误，特别是连接丢失、并发冲突和字符编码问题

    Args:
        db: 数据库会话
        e: 异常对象
        operation: 操作描述（用于日志）

    Returns:
        如果错误已处理（需要回退），返回True；否则返回False
    """
    # 检查是否是连接丢失错误
    is_connection_error = False

    # 检查SQLAlchemy的OperationalError / TimeoutError
    if isinstance(e, (OperationalError, TimeoutError)):
        error_str = str(e).lower()
        if 'lost connection' in error_str or 'connection' in error_str:
            is_connection_error = True
        if 'queuepool' in error_str and 'timeout' in error_str:
            is_connection_error = True

    # 检查PyMySQL的连接错误
    if hasattr(e, 'orig'):
        if isinstance(e.orig, (pymysql.err.OperationalError, pymysql.err.InterfaceError, pymysql.err.InternalError)):
            error_code = getattr(e.orig, 'args', [None])[0]
            if error_code == 2013:  # Lost connection to MySQL server
                is_connection_error = True
            # 检查是否是协议包序列号错误
            error_str = str(e.orig).lower()
            if 'packet sequence' in error_str or 'sequence number' in error_str:
                is_connection_error = True

    # 检查是否是"需要回滚"的错误
    is_rollback_error = False
    if isinstance(e, InvalidRequestError):
        error_str = str(e).lower()
        if 'rollback' in error_str or 'invalid transaction' in error_str:
            is_rollback_error = True

    # 检查是否是并发操作错误
    is_concurrent_error = False
    error_str = str(e).lower()
    if 'concurrent operations' in error_str or 'provisioning a new connection' in error_str:
        is_concurrent_error = True

    # 检查是否是字符编码错误
    is_encoding_error = False
    if isinstance(e, (UnicodeDecodeError, UnicodeEncodeError)):
        is_encoding_error = True
    elif 'codec' in error_str and ('decode' in error_str or 'encode' in error_str):
        is_encoding_error = True

    # 如果遇到连接错误、回滚错误、并发错误或编码错误，尝试回滚
    if is_connection_error or is_rollback_error or is_concurrent_error or is_encoding_error:
        try:
            # 尝试回滚事务
            if db is not None:
                db.rollback()
            error_type = "连接问题" if is_connection_error else "回滚错误" if is_rollback_error else "并发冲突" if is_concurrent_error else "字符编码"
            logger.warning(f"{operation}: 检测到{error_type}，已回滚事务: {e}")
        except Exception as rollback_error:
            # 如果回滚也失败，记录错误但不抛出
            # 注意：不关闭会话，因为会话由调用者管理（通常由FastAPI的依赖注入管理）
            logger.error(f"{operation}: 回滚事务失败，会话可能已无效: {rollback_error}")
        return True

    return False


def _ensure_db_session(db: Optional[Session], operation: str) -> tuple[Optional[Session], bool]:
    """
    确保数据库会话可用；若不可用则尝试创建新会话用于重试。

    Returns:
        (session, should_close)
        - session: 可用会话或 None
        - should_close: 若创建了新会话则为 True，调用方应负责关闭
    """
    if db is None:
        return None, False

    from sqlalchemy import text

    try:
        db.execute(text("SELECT 1"))
        return db, False
    except Exception as e:
        logger.warning(f"{operation}: 数据库会话无效，尝试回滚: {e}")
        try:
            db.rollback()
        except Exception:
            pass

    # 尝试创建新的会话（避免原会话已失效导致的连锁失败）
    fresh_db = None
    try:
        from app.db.base import SessionLocal

        fresh_db = SessionLocal()
        fresh_db.execute(text("SELECT 1"))
        logger.info(f"{operation}: 已创建新的数据库会话用于重试")
        return fresh_db, True
    except Exception as e:
        logger.warning(f"{operation}: 无法创建新的数据库会话: {e}")
        if fresh_db is not None:
            try:
                fresh_db.close()
            except Exception:
                pass
        return None, False


def compute_mdhash_id(content: str, prefix: str = "") -> str:
    """
    计算内容的MD5哈希值并添加前缀

    Args:
        content: 要计算哈希的输入字符串
        prefix: 要添加到哈希值前面的前缀字符串

    Returns:
        包含前缀的MD5哈希字符串
    """
    return prefix + md5(content.encode()).hexdigest()


def get_query_hash(query: str) -> str:
    """计算查询文本的哈希值（不带前缀）"""
    return md5(query.encode()).hexdigest()


def get_abstract_hash(abstract: str) -> str:
    """计算摘要文本的哈希值（不带前缀）"""
    return md5(abstract.encode()).hexdigest()


def get_query_extraction_from_db(
    db: Session,
    query: str,
    analysis_type: str,
    result_type: str = "extraction"
) -> Optional[Dict[str, Any]]:
    """
    从数据库获取查询的抽取或重写结果

    Args:
        db: 数据库会话
        query: 原始查询文本
        analysis_type: 分析类型（"PICO", "PI-Co", "PCC"）
        result_type: 结果类型（"extraction" 或 "rewrite"）

    Returns:
        缓存的结果，如果不存在则返回 None
    """
    try:
        query_hash = get_query_hash(query)

        # 转换分析类型为枚举
        analysis_type_enum = None
        if analysis_type == "PICO":
            analysis_type_enum = AnalysisType.PICO
        elif analysis_type == "PI-Co":
            analysis_type_enum = AnalysisType.PI_Co
        elif analysis_type == "PCC":
            analysis_type_enum = AnalysisType.PCC
        else:
            logger.warning(f"未知的分析类型: {analysis_type}")
            return None

        # 转换结果类型为枚举
        result_type_enum = None
        if result_type == "extraction":
            result_type_enum = ResultType.extraction
        elif result_type == "rewrite":
            result_type_enum = ResultType.rewrite
        else:
            logger.warning(f"未知的结果类型: {result_type}")
            return None

        # 查询数据库
        extraction = db.query(QueryExtraction).filter(
            and_(
                QueryExtraction.query_hash == query_hash,
                QueryExtraction.analysis_type == analysis_type_enum,
                QueryExtraction.result_type == result_type_enum
            )
        ).first()

        if extraction:
            if result_type == "extraction":
                result = extraction.extraction_result
                if result:
                    logger.info(f"从数据库获取query的{analysis_type} {result_type}结果")
                    return result
            elif result_type == "rewrite":
                # 重写结果需要包装成字典格式（与本地缓存格式一致）
                rewrite_text = extraction.rewrite_result
                if rewrite_text:
                    logger.info(f"从数据库获取query的{analysis_type} {result_type}结果")
                    return {"expanded_query": rewrite_text}

        logger.debug(f"数据库中未找到query的{analysis_type} {result_type}结果")

        return None

    except Exception as e:
        # 处理数据库连接错误
        if _handle_db_error(db, e, "从数据库获取查询抽取结果"):
            return None
        logger.error(f"从数据库获取查询抽取结果失败: {e}")
        return None


def save_query_extraction_to_db(
    db: Session,
    query: str,
    analysis_type: str,
    result_type: str,
    result: Dict[str, Any]
):
    """
    保存查询的抽取或重写结果到数据库

    Args:
        db: 数据库会话
        query: 原始查询文本
        analysis_type: 分析类型（"PICO", "PI-Co", "PCC"）
        result_type: 结果类型（"extraction" 或 "rewrite"）
        result: 要保存的结果
    """
    try:
        query_hash = get_query_hash(query)

        # 转换分析类型为枚举
        analysis_type_enum = None
        if analysis_type == "PICO":
            analysis_type_enum = AnalysisType.PICO
        elif analysis_type == "PI-Co":
            analysis_type_enum = AnalysisType.PI_Co
        elif analysis_type == "PCC":
            analysis_type_enum = AnalysisType.PCC
        else:
            logger.warning(f"未知的分析类型: {analysis_type}")
            return

        # 转换结果类型为枚举
        result_type_enum = None
        if result_type == "extraction":
            result_type_enum = ResultType.extraction
        elif result_type == "rewrite":
            result_type_enum = ResultType.rewrite
        else:
            logger.warning(f"未知的结果类型: {result_type}")
            return

        # 查询是否已存在
        existing = db.query(QueryExtraction).filter(
            and_(
                QueryExtraction.query_hash == query_hash,
                QueryExtraction.analysis_type == analysis_type_enum,
                QueryExtraction.result_type == result_type_enum
            )
        ).first()

        if existing:
            # 更新现有记录
            if result_type == "extraction":
                existing.extraction_result = result
                existing.rewrite_result = None  # 确保 rewrite_result 为 None
            elif result_type == "rewrite":
                # 从字典中提取重写文本
                existing.rewrite_result = result.get("expanded_query", "")
                # extraction_result 保持不变（不覆盖）
            db.commit()
            logger.info(f"已更新数据库中的query {analysis_type} {result_type}结果")
        else:
            # 创建新记录
            new_extraction = QueryExtraction(
                query_hash=query_hash,
                query_text=query,
                analysis_type=analysis_type_enum,
                result_type=result_type_enum,
                extraction_result=result if result_type == "extraction" else None,
                rewrite_result=result.get("expanded_query", "") if result_type == "rewrite" else None
            )
            db.add(new_extraction)
            db.commit()
            logger.info(f"已保存query的{analysis_type} {result_type}结果到数据库")

    except Exception as e:
        # 处理数据库连接错误
        if _handle_db_error(db, e, "保存查询抽取结果到数据库"):
            raise
        logger.error(f"保存查询抽取结果到数据库失败: {e}")
        try:
            db.rollback()
        except Exception:
            pass
        raise


def get_doc_extraction_from_db(
    db: Session,
    abstract: str,
    analysis_type: str
) -> Optional[List[Dict[str, Any]]]:
    """
    从数据库获取文档的抽取结果

    Args:
        db: 数据库会话
        abstract: 文档摘要文本
        analysis_type: 分析类型（"PICO", "PI-Co", "PCC"）

    Returns:
        抽取结果列表，如果不存在则返回 None
    """
    should_close = False
    try:
        db, should_close = _ensure_db_session(db, "从数据库获取文档抽取结果")
        if db is None:
            logger.debug("数据库会话为None，无法查询")
            return None

        abstract_hash = get_abstract_hash(abstract)

        # 转换分析类型为枚举
        analysis_type_enum = None
        if analysis_type == "PICO":
            analysis_type_enum = AnalysisType.PICO
        elif analysis_type == "PI-Co":
            analysis_type_enum = AnalysisType.PI_Co
        elif analysis_type == "PCC":
            analysis_type_enum = AnalysisType.PCC
        else:
            logger.warning(f"未知的分析类型: {analysis_type}")
            return None

        # 查询数据库（可能有多个抽取结果，按 extraction_index 排序）
        extractions = db.query(DocExtraction).filter(
            and_(
                DocExtraction.abstract_hash == abstract_hash,
                DocExtraction.analysis_type == analysis_type_enum
            )
        ).order_by(DocExtraction.extraction_index).all()

        if extractions:
            results = []
            for extraction in extractions:
                if extraction.extraction_result:
                    try:
                        extraction_result = extraction.extraction_result

                        # 处理字符编码问题：如果extraction_result是字符串，尝试解码
                        if isinstance(extraction_result, bytes):
                            try:
                                extraction_result = extraction_result.decode('utf-8')
                            except UnicodeDecodeError:
                                logger.warning(f"无法解码extraction_result（abstract_hash: {abstract_hash}），跳过")
                                continue

                        # 如果是字符串，尝试解析为JSON
                        if isinstance(extraction_result, str):
                            try:
                                import json
                                extraction_result = json.loads(extraction_result)
                            except (json.JSONDecodeError, TypeError):
                                # 如果不是JSON，保持原样
                                pass

                        # 确保每个结果都是字典格式，统一添加到列表
                        if isinstance(extraction_result, dict):
                            results.append(extraction_result)
                        elif isinstance(extraction_result, list):
                            # 如果是列表，展开添加到结果中
                            results.extend(extraction_result)
                        else:
                            logger.warning(f"数据库中的抽取结果格式不正确（abstract_hash: {abstract_hash}, extraction_index: {extraction.extraction_index}）: {type(extraction_result)}")
                    except Exception as e:
                        logger.warning(f"处理抽取结果时出错（abstract_hash: {abstract_hash}）: {e}")
                        continue

            if results:
                logger.debug(f"从数据库获取doc的{analysis_type}抽取结果，共 {len(results)} 个（单个查询）")
                return results

        logger.debug(f"数据库中未找到doc的{analysis_type}抽取结果")
        return None

    except Exception as e:
        # 处理数据库连接错误
        logger.error(f"从数据库获取文档抽取结果失败: {e}", exc_info=True)
        if _handle_db_error(db, e, "从数据库获取文档抽取结果"):
            try:
                db.rollback()
            except:
                pass
        return None
    finally:
        if should_close and db is not None:
            try:
                db.close()
            except Exception:
                pass


def batch_get_doc_extractions_from_db(
    db: Session,
    abstracts: List[str],
    analysis_type: str,
    dois: Optional[List[str]] = None
) -> Dict[str, Optional[List[Dict[str, Any]]]]:
    """
    批量从数据库获取文档的抽取结果

    Args:
        db: 数据库会话
        abstracts: 文档摘要文本列表
        analysis_type: 分析类型（"PICO", "PI-Co", "PCC"）
        dois: 文档DOI列表（可选，用于辅助查找，长度应与abstracts相同）

    Returns:
        字典，键为abstract，值为抽取结果列表（如果不存在则为None）
    """
    # 限制批量查询大小，避免MySQL参数限制和连接超时
    BATCH_SIZE = 50  # 每次最多查询50个

    # 初始化结果字典
    results = {abstract: None for abstract in abstracts}

    t0_all = time.perf_counter()
    should_close = False
    try:
        db, should_close = _ensure_db_session(db, "从数据库批量获取文档抽取结果")
        if db is None:
            logger.warning("数据库会话为None，无法批量查询")
            return results

        # 转换分析类型为枚举
        analysis_type_enum = None
        if analysis_type == "PICO":
            analysis_type_enum = AnalysisType.PICO
        elif analysis_type == "PI-Co":
            analysis_type_enum = AnalysisType.PI_Co
        elif analysis_type == "PCC":
            analysis_type_enum = AnalysisType.PCC
        else:
            logger.warning(f"未知的分析类型: {analysis_type}")
            return results

        # 计算所有摘要的哈希值
        abstract_hashes = {get_abstract_hash(abstract): abstract for abstract in abstracts}
        hash_list = list(abstract_hashes.keys())

        # 分批查询，避免一次性查询过多
        total_batches = (len(hash_list) + BATCH_SIZE - 1) // BATCH_SIZE
        all_extractions = []

        for batch_idx in range(total_batches):
            start_idx = batch_idx * BATCH_SIZE
            end_idx = min(start_idx + BATCH_SIZE, len(hash_list))
            batch_hashes = hash_list[start_idx:end_idx]

            try:
                # 查询当前批次
                t0 = time.perf_counter()
                batch_extractions = db.query(DocExtraction).filter(
                    and_(
                        DocExtraction.abstract_hash.in_(batch_hashes),
                        DocExtraction.analysis_type == analysis_type_enum
                    )
                ).order_by(DocExtraction.abstract_hash, DocExtraction.extraction_index).all()
                t1 = time.perf_counter()
                if t1 - t0 >= 1.0:
                    logger.info(
                        f"DB批次查询耗时(abstract_hash): {analysis_type} "
                        f"batch={batch_idx + 1}/{total_batches}, size={len(batch_hashes)}, cost={t1 - t0:.3f}s"
                    )

                all_extractions.extend(batch_extractions)

            except Exception as batch_error:
                # 处理批次查询错误
                logger.warning(f"批量查询第 {batch_idx + 1}/{total_batches} 批失败: {batch_error}")
                if _handle_db_error(db, batch_error, f"批量查询第 {batch_idx + 1} 批"):
                    # 如果错误已处理，尝试回滚并继续下一批
                    try:
                        db.rollback()
                    except:
                        pass
                continue

        # 构建结果字典
        for abstract in abstracts:
            results[abstract] = []

        for extraction in all_extractions:
            abstract_hash = extraction.abstract_hash
            abstract = abstract_hashes.get(abstract_hash)
            if abstract and extraction.extraction_result:
                try:
                    # 确保 extraction_result 是列表格式
                    extraction_result = extraction.extraction_result

                    # 处理字符编码问题：如果extraction_result是字符串，尝试解码
                    if isinstance(extraction_result, bytes):
                        try:
                            extraction_result = extraction_result.decode('utf-8')
                        except UnicodeDecodeError:
                            logger.warning(f"无法解码extraction_result（abstract_hash: {abstract_hash}），跳过")
                            continue

                    # 如果是字符串，尝试解析为JSON
                    if isinstance(extraction_result, str):
                        try:
                            import json
                            extraction_result = json.loads(extraction_result)
                        except (json.JSONDecodeError, TypeError):
                            # 如果不是JSON，保持原样
                            pass

                    if isinstance(extraction_result, dict):
                        # 如果是字典，转换为列表（单个元素）
                        results[abstract].append(extraction_result)
                    elif isinstance(extraction_result, list):
                        # 如果是列表，直接追加所有元素
                        results[abstract].extend(extraction_result)
                    else:
                        logger.warning(f"数据库中的抽取结果格式不正确（abstract_hash: {abstract_hash}, extraction_index: {extraction.extraction_index}）: {type(extraction_result)}")
                except Exception as e:
                    logger.warning(f"处理抽取结果时出错（abstract_hash: {abstract_hash}）: {e}")
                    continue

        # 确保每个结果都是列表格式（统一格式）
        for abstract in abstracts:
            if results[abstract]:
                # 如果结果不为空，确保是列表格式
                result = results[abstract]
                if not isinstance(result, list):
                    logger.warning(f"结果格式不正确，转换为列表: {abstract}")
                    results[abstract] = [result] if result else None
            else:
                # 将空列表转换为 None（与接口约定一致）
                results[abstract] = None

        hit_count = len([v for v in results.values() if v is not None])
        if hit_count > 0:
            logger.info(f"批量从数据库获取doc的{analysis_type}抽取结果: {hit_count}/{len(abstracts)} 个命中（分{total_batches}批查询）")
        else:
            logger.debug(f"批量从数据库获取doc的{analysis_type}抽取结果: {hit_count}/{len(abstracts)} 个命中（分{total_batches}批查询）")

        total_cost = time.perf_counter() - t0_all
        if total_cost >= 2.0:
            logger.info(
                f"DB批量获取doc抽取结果总耗时(abstract_hash): {analysis_type}, "
                f"items={len(abstracts)}, batches={total_batches}, total={total_cost:.3f}s"
            )
        return results

    except Exception as e:
        # 处理数据库连接错误
        logger.error(f"批量从数据库获取文档抽取结果失败: {e}", exc_info=True)
        if _handle_db_error(db, e, "批量从数据库获取文档抽取结果"):
            try:
                db.rollback()
            except:
                pass
        return results
    finally:
        if should_close and db is not None:
            try:
                db.close()
            except Exception:
                pass


def batch_get_doc_extractions_by_dois_from_db(
    db: Session,
    dois: List[str],
    analysis_type: str
) -> Dict[str, Optional[List[Dict[str, Any]]]]:
    """
    批量从数据库按 DOI 获取文档的抽取结果（推荐路径）

    目的：避免用超长 paragraph_text/abstract_text 作为查询条件，减少参数体积与 DB 压力。

    Args:
        db: 数据库会话
        dois: DOI 列表
        analysis_type: 分析类型（"PICO", "PI-Co", "PCC"）

    Returns:
        字典，键为 doi，值为抽取结果列表（如果不存在则为None）
    """
    # 限制批量查询大小，避免MySQL参数限制和连接超时
    BATCH_SIZE = 100

    # 去空、去重（保序）
    seen = set()
    unique_dois: List[str] = []
    for d in dois:
        if not d:
            continue
        if d in seen:
            continue
        seen.add(d)
        unique_dois.append(d)

    results: Dict[str, Optional[List[Dict[str, Any]]]] = {d: None for d in unique_dois}

    t0_all = time.perf_counter()
    should_close = False
    try:
        db, should_close = _ensure_db_session(db, "按DOI批量获取文档抽取结果")
        if db is None:
            logger.warning("数据库会话为None，无法按DOI批量查询")
            return results

        # 转换分析类型为枚举
        analysis_type_enum = None
        if analysis_type == "PICO":
            analysis_type_enum = AnalysisType.PICO
        elif analysis_type == "PI-Co":
            analysis_type_enum = AnalysisType.PI_Co
        elif analysis_type == "PCC":
            analysis_type_enum = AnalysisType.PCC
        else:
            logger.warning(f"未知的分析类型: {analysis_type}")
            return results

        total_batches = (len(unique_dois) + BATCH_SIZE - 1) // BATCH_SIZE if unique_dois else 0
        all_extractions: List[DocExtraction] = []

        if unique_dois:
            logger.info(
                f"开始按DOI批量查询{analysis_type}抽取: items={len(unique_dois)}, batches={total_batches}"
            )
        for batch_idx in range(total_batches):
            start_idx = batch_idx * BATCH_SIZE
            end_idx = min(start_idx + BATCH_SIZE, len(unique_dois))
            batch_dois = unique_dois[start_idx:end_idx]
            try:
                t0 = time.perf_counter()
                batch_extractions = db.query(DocExtraction).filter(
                    and_(
                        DocExtraction.doi.in_(batch_dois),
                        DocExtraction.analysis_type == analysis_type_enum
                    )
                ).order_by(DocExtraction.doi, DocExtraction.extraction_index).all()
                t1 = time.perf_counter()
                if t1 - t0 >= 1.0:
                    logger.info(
                        f"DB批次查询耗时(doi): {analysis_type} "
                        f"batch={batch_idx + 1}/{total_batches}, size={len(batch_dois)}, cost={t1 - t0:.3f}s"
                    )
                all_extractions.extend(batch_extractions)
            except Exception as batch_error:
                logger.warning(f"按DOI批量查询第 {batch_idx + 1}/{total_batches} 批失败: {batch_error}")
                if _handle_db_error(db, batch_error, f"按DOI批量查询第 {batch_idx + 1} 批"):
                    try:
                        db.rollback()
                    except:
                        pass
                continue

        # 初始化为列表，方便 append/extend
        tmp: Dict[str, List[Dict[str, Any]]] = {d: [] for d in unique_dois}

        for extraction in all_extractions:
            doi = extraction.doi
            if not doi or doi not in tmp:
                continue
            if not extraction.extraction_result:
                continue

            try:
                extraction_result = extraction.extraction_result
                if isinstance(extraction_result, bytes):
                    try:
                        extraction_result = extraction_result.decode("utf-8")
                    except UnicodeDecodeError:
                        continue

                if isinstance(extraction_result, str):
                    try:
                        extraction_result = json.loads(extraction_result)
                    except Exception:
                        pass

                if isinstance(extraction_result, dict):
                    tmp[doi].append(extraction_result)
                elif isinstance(extraction_result, list):
                    tmp[doi].extend(extraction_result)
            except Exception as e:
                logger.warning(f"处理按DOI抽取结果时出错（doi: {doi}）: {e}")
                continue

        for d in unique_dois:
            results[d] = tmp[d] if tmp[d] else None

        hit_count = len([v for v in results.values() if v is not None])
        if unique_dois:
            logger.info(
                f"批量从数据库按DOI获取doc的{analysis_type}抽取结果: "
                f"{hit_count}/{len(unique_dois)} 个命中（分{total_batches}批查询）"
            )

        total_cost = time.perf_counter() - t0_all
        if total_cost >= 2.0:
            logger.info(
                f"DB按DOI批量获取doc抽取结果总耗时: {analysis_type}, "
                f"items={len(unique_dois)}, batches={total_batches}, total={total_cost:.3f}s"
            )
        return results

    except Exception as e:
        logger.error(f"批量从数据库按DOI获取文档抽取结果失败: {e}", exc_info=True)
        if _handle_db_error(db, e, "批量从数据库按DOI获取文档抽取结果"):
            try:
                db.rollback()
            except:
                pass
        return results
    finally:
        if should_close and db is not None:
            try:
                db.close()
            except Exception:
                pass


def backfill_doc_extraction_dois_by_abstract_hash_from_db(
    db: Session,
    abstract_hash_to_doi: Dict[str, str],
    analysis_type: str
) -> int:
    """
    将已存在的 doc_extractions 记录补齐 doi 字段（批量更新）。

    场景：历史数据/旧逻辑可能只按 abstract_hash 存储了抽取结果，但未写入 doi，
    导致按 DOI 查询不到。这里在不改存储结构的前提下，把 doi 回填进去。

    Args:
        db: 数据库会话
        abstract_hash_to_doi: {abstract_hash: doi}
        analysis_type: 分析类型（"PICO", "PI-Co", "PCC"）

    Returns:
        实际更新的行数（rowcount，可能为 -1 取决于驱动）
    """
    if not db:
        return 0
    if not abstract_hash_to_doi:
        return 0

    # 清理映射：去空
    cleaned = {h: d for h, d in abstract_hash_to_doi.items() if h and d}
    if not cleaned:
        return 0

    # 转换分析类型为枚举
    if analysis_type == "PICO":
        analysis_type_enum = AnalysisType.PICO
    elif analysis_type == "PI-Co":
        analysis_type_enum = AnalysisType.PI_Co
    elif analysis_type == "PCC":
        analysis_type_enum = AnalysisType.PCC
    else:
        logger.warning(f"未知的分析类型: {analysis_type}")
        return 0

    t0_all = time.perf_counter()
    try:
        hashes = list(cleaned.keys())

        # 仅更新 doi 为空/缺失的记录，避免覆盖已有 doi
        stmt = (
            update(DocExtraction)
            .where(
                and_(
                    DocExtraction.analysis_type == analysis_type_enum,
                    DocExtraction.abstract_hash.in_(hashes),
                    or_(DocExtraction.doi.is_(None), DocExtraction.doi == "")
                )
            )
            .values(
                doi=case(cleaned, value=DocExtraction.abstract_hash)
            )
        )

        result = db.execute(stmt)
        db.commit()
        rowcount = getattr(result, "rowcount", 0) or 0
        total_cost = time.perf_counter() - t0_all
        logger.info(f"按abstract_hash回填doc_extractions.doi完成，更新行数: {rowcount}，耗时 {total_cost:.3f}s")
        return rowcount
    except Exception as e:
        logger.error(f"按abstract_hash回填doc_extractions.doi失败: {e}", exc_info=True)
        if _handle_db_error(db, e, "按abstract_hash回填doc_extractions.doi"):
            try:
                db.rollback()
            except:
                pass
        return 0


def save_doc_extraction_to_db(
    db: Session,
    abstract: str,
    analysis_type: str,
    extraction: List[Dict[str, Any]],
    doi: Optional[str] = None
):
    """
    保存文档的抽取结果到数据库

    Args:
        db: 数据库会话
        abstract: 文档摘要文本
        analysis_type: 分析类型（"PICO", "PI-Co", "PCC"）
        extraction: 抽取结果列表（或单个字典，会自动转换为列表）
        doi: 文档DOI（可选）
    """
    try:
        abstract_hash = get_abstract_hash(abstract)

        # 转换分析类型为枚举
        analysis_type_enum = None
        if analysis_type == "PICO":
            analysis_type_enum = AnalysisType.PICO
        elif analysis_type == "PI-Co":
            analysis_type_enum = AnalysisType.PI_Co
        elif analysis_type == "PCC":
            analysis_type_enum = AnalysisType.PCC
        else:
            logger.warning(f"未知的分析类型: {analysis_type}")
            return

        # 确保 extraction 是列表格式
        if isinstance(extraction, dict):
            extraction = [extraction]
        elif not isinstance(extraction, list):
            logger.warning(f"抽取结果格式不正确，期望列表或字典，得到: {type(extraction)}")
            return

        # 删除该摘要和分析类型的所有现有记录
        deleted_count = db.query(DocExtraction).filter(
            and_(
                DocExtraction.abstract_hash == abstract_hash,
                DocExtraction.analysis_type == analysis_type_enum
            )
        ).delete(synchronize_session=False)

        if deleted_count > 0:
            logger.debug(f"删除了 {deleted_count} 条旧的doc抽取记录（abstract_hash={abstract_hash[:16]}..., analysis_type={analysis_type}）")

        # 插入新记录
        for idx, extraction_item in enumerate(extraction):
            new_extraction = DocExtraction(
                abstract_hash=abstract_hash,
                abstract_text=abstract,
                doi=doi,
                analysis_type=analysis_type_enum,
                extraction_index=idx,
                extraction_result=extraction_item
            )
            db.add(new_extraction)

        db.commit()
        logger.info(f"已保存doc的{analysis_type}抽取结果到数据库（{len(extraction)} 个结果）")

    except Exception as e:
        # 处理数据库连接错误
        if _handle_db_error(db, e, "保存文档抽取结果到数据库"):
            raise
        logger.error(f"保存文档抽取结果到数据库失败: {e}")
        try:
            db.rollback()
        except Exception:
            pass
        raise

