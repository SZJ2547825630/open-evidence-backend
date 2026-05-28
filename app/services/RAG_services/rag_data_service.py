"""
RAG数据服务层
处理文献元数据相关的数据库操作
"""
import json
import os
import logging
from typing import List, Optional, Dict, Any
from sqlalchemy.orm import Session
from sqlalchemy import and_
from collections import Counter

from app.models.rag_data import ArticlesMetadata, AnalysisType
from app.schemas.rag_data import ArticlesMetadataCreate, ArticlesMetadataUpdate

logger = logging.getLogger(__name__)


def get_articles_metadata(
    db: Session,
    skip: int = 0,
    limit: int = 100,
    doc_type: Optional[str] = None,
    analysis_type: Optional[AnalysisType] = None
) -> List[ArticlesMetadata]:
    """
    获取文献元数据列表
    
    Args:
        db: 数据库会话
        skip: 跳过数量
        limit: 限制数量
        doc_type: 文档类型过滤（如 "Reliable research"）
        analysis_type: 分析类型过滤（PICO, PI-Co, PCC）
        
    Returns:
        文献元数据列表
    """
    query = db.query(ArticlesMetadata)
    
    if doc_type:
        query = query.filter(ArticlesMetadata.doc_type == doc_type)
    
    if analysis_type:
        query = query.filter(ArticlesMetadata.analysis_type == analysis_type)
    
    return query.offset(skip).limit(limit).all()


def get_article_by_doi(
    db: Session,
    doi: str,
    analysis_type: Optional[AnalysisType] = None
) -> Optional[ArticlesMetadata]:
    """
    根据DOI获取文献元数据
    
    Args:
        db: 数据库会话
        doi: 数字对象标识符
        analysis_type: 分析类型（可选）
        
    Returns:
        文献元数据，如果不存在则返回None
    """
    query = db.query(ArticlesMetadata).filter(ArticlesMetadata.doi == doi)
    
    if analysis_type:
        query = query.filter(ArticlesMetadata.analysis_type == analysis_type)
    
    return query.first()


def get_article_by_id(db: Session, article_id: int) -> Optional[ArticlesMetadata]:
    """根据ID获取文献元数据"""
    return db.query(ArticlesMetadata).filter(ArticlesMetadata.id == article_id).first()


def create_article_metadata(
    db: Session,
    article: ArticlesMetadataCreate
) -> ArticlesMetadata:
    """
    创建文献元数据
    
    Args:
        db: 数据库会话
        article: 文献元数据创建Schema
        
    Returns:
        创建的文献元数据对象
    """
    db_article = ArticlesMetadata(
        paper_index=article.paper_index,
        title=article.title,
        abstract=article.abstract,
        doi=article.doi,
        doc_name=article.doc_name,
        doc_type=article.doc_type,
        analysis_type=article.analysis_type,
        published=article.published,
        authors=article.authors,
        publication_types=article.publication_types
    )
    db.add(db_article)
    db.commit()
    db.refresh(db_article)
    return db_article


def update_article_metadata(
    db: Session,
    article_id: int,
    article_update: ArticlesMetadataUpdate
) -> Optional[ArticlesMetadata]:
    """
    更新文献元数据
    
    Args:
        db: 数据库会话
        article_id: 文献ID
        article_update: 更新数据
        
    Returns:
        更新后的文献元数据，如果不存在则返回None
    """
    db_article = get_article_by_id(db, article_id)
    if not db_article:
        return None
    
    update_data = article_update.dict(exclude_unset=True)
    for field, value in update_data.items():
        setattr(db_article, field, value)
    
    db.commit()
    db.refresh(db_article)
    return db_article


def get_articles_for_indexing(
    db: Session,
    doc_type: str = "Reliable research",
    analysis_types: Optional[List[AnalysisType]] = None
) -> List[ArticlesMetadata]:
    """
    获取用于索引的文献列表
    
    Args:
        db: 数据库会话
        doc_type: 文档类型（默认 "Reliable research"）
        analysis_types: 分析类型列表（如果为None，则获取所有类型）
        
    Returns:
        符合条件的文献元数据列表
    """
    query = db.query(ArticlesMetadata).filter(
        ArticlesMetadata.doc_type == doc_type
    )
    
    if analysis_types:
        query = query.filter(ArticlesMetadata.analysis_type.in_(analysis_types))
    else:
        # 只获取有效的分析类型
        query = query.filter(
            ArticlesMetadata.analysis_type.in_([
                AnalysisType.PICO,
                AnalysisType.PI_Co,
                AnalysisType.PCC
            ])
        )
    
    return query.all()


def convert_article_to_dict(article: ArticlesMetadata) -> Dict[str, Any]:
    """
    将ArticlesMetadata对象转换为字典格式（兼容原有JSON格式）
    
    Args:
        article: 文献元数据对象
        
    Returns:
        字典格式的文献元数据
    """
    return {
        "Paper_Index": article.paper_index,
        "Title": article.title,
        "Abstract": article.abstract or "",
        "Digital Object Identifier": article.doi or "",
        "doc_name": article.doc_name or "",
        "doc_type": article.doc_type,
        "analysis_type": article.analysis_type.value if article.analysis_type else "",
        "Published": article.published or "",
        "Publication Types": article.publication_types or [],
        "Authors": article.authors or []
    }


def load_metadata_from_json(json_path: str) -> List[Dict[str, Any]]:
    """
    从JSON文件加载元数据
    
    Args:
        json_path: JSON文件路径
        
    Returns:
        元数据列表
        
    Raises:
        FileNotFoundError: 文件不存在
        json.JSONDecodeError: JSON解析错误
    """
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"元数据JSON文件不存在: {json_path}")
    
    logger.info(f"从JSON文件读取元数据: {json_path}")
    with open(json_path, 'r', encoding='utf-8') as f:
        metadata_list = json.load(f)
    
    if not isinstance(metadata_list, list):
        raise ValueError(f"JSON文件格式错误，期望是数组，实际是: {type(metadata_list)}")
    
    logger.info(f"成功读取 {len(metadata_list)} 条元数据记录")
    return metadata_list


def validate_and_normalize_metadata(metadata_list: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    验证元数据，提前发现并过滤异常数据（脏数据）
    
    验证规则（严格模式，不符合格式的直接标记为脏数据）：
    1. 必需字段：Paper_Index, Title, doc_type
    2. 字符串字段类型验证（如果存在必须是字符串类型，不能是字典或其他类型）：
       - Title: 必需字段，必须是字符串类型，不能为空
       - Abstract: 可选字段，如果存在必须是字符串类型
       - Digital Object Identifier (DOI): 可选字段，如果存在必须是字符串类型
       - doc_name: 可选字段，如果存在必须是字符串类型
       - doc_type: 必需字段，必须是字符串类型，不能为空
       - Published: 可选字段，如果存在必须是字符串类型
    3. 列表字段类型验证（如果存在必须是列表，列表元素必须是基本类型）：
       - Authors: 可选字段，如果存在必须是列表，列表中的元素必须是基本类型（str, int, float, bool），不能包含字典
       - Publication Types: 可选字段，如果存在必须是列表，列表中的元素必须是基本类型（str, int, float, bool），不能包含字典
    4. 记录脏数据并过滤掉，不进行后续处理（不导入向量库）
    
    Args:
        metadata_list: 原始元数据列表
        
    Returns:
        {
            'valid_metadata': List[Dict],      # 验证通过的元数据（格式完全正确）
            'invalid_metadata': List[Dict],    # 脏数据列表（包含错误信息）
            'invalid_count': int,              # 脏数据数量
            'normalization_count': int         # 规范化处理的数量（始终为0，因为不进行规范化）
        }
    """
    if not metadata_list:
        return {
            'valid_metadata': [],
            'invalid_metadata': [],
            'invalid_count': 0,
            'normalization_count': 0
        }
    
    valid_metadata = []
    invalid_metadata = []
    
    for idx, item in enumerate(metadata_list):
        if not isinstance(item, dict):
            invalid_metadata.append({
                'index': idx,
                'paper_index': 'Unknown',
                'title': 'Unknown',
                'errors': [f"记录不是字典类型，而是 {type(item).__name__}"]
            })
            continue
        
        errors = []
        paper_index = item.get("Paper_Index")
        title_raw = item.get("Title")
        
        # 1. 验证必需字段和类型
        if not paper_index:
            errors.append("缺少必需字段: Paper_Index")
        
        # 验证 Title 字段（必需字段，必须是字符串类型）
        if title_raw is None:
            errors.append("缺少必需字段: Title")
            title = ""  # 用于日志显示
        elif not isinstance(title_raw, str):
            errors.append(f"Title 字段类型错误: 期望字符串，实际是 {type(title_raw).__name__}")
            title = str(title_raw) if title_raw is not None else ""  # 用于日志显示
        elif not title_raw.strip():
            errors.append("Title 字段为空字符串")
            title = title_raw  # 用于日志显示
        else:
            # Title 验证通过
            title = title_raw
        
        # 2. 验证字段类型（严格模式，格式不匹配直接标记为脏数据）
        # 验证 Abstract 字段（可选字段，但如果存在必须是字符串类型）
        abstract_raw = item.get("Abstract")
        if abstract_raw is not None:
            if not isinstance(abstract_raw, str):
                errors.append(f"Abstract 字段类型错误: 期望字符串或None，实际是 {type(abstract_raw).__name__}")
        
        # 验证其他字符串字段（可选字段，但如果存在必须是字符串类型）
        # 验证 Digital Object Identifier (DOI)
        doi_raw = item.get("Digital Object Identifier")
        if doi_raw is not None:
            if not isinstance(doi_raw, str):
                errors.append(f"Digital Object Identifier 字段类型错误: 期望字符串或None，实际是 {type(doi_raw).__name__}")
        
        # 验证 doc_name
        doc_name_raw = item.get("doc_name")
        if doc_name_raw is not None:
            if not isinstance(doc_name_raw, str):
                errors.append(f"doc_name 字段类型错误: 期望字符串或None，实际是 {type(doc_name_raw).__name__}")
        
        # 验证 doc_type（必需字段，必须是字符串类型）
        doc_type_raw = item.get("doc_type")
        if doc_type_raw is None:
            errors.append("缺少必需字段: doc_type")
        elif not isinstance(doc_type_raw, str):
            errors.append(f"doc_type 字段类型错误: 期望字符串，实际是 {type(doc_type_raw).__name__}")
        elif not doc_type_raw.strip():
            errors.append("doc_type 字段为空字符串")
        
        # 验证 Published
        published_raw = item.get("Published")
        if published_raw is not None:
            if not isinstance(published_raw, str):
                errors.append(f"Published 字段类型错误: 期望字符串或None，实际是 {type(published_raw).__name__}")
        
        # 验证 Authors 字段
        authors_raw = item.get("Authors")
        if authors_raw is not None:
            if not isinstance(authors_raw, list):
                errors.append(f"Authors 字段类型错误: 期望列表或None，实际是 {type(authors_raw).__name__}")
            else:
                # 检查列表中的元素类型
                for i, author in enumerate(authors_raw):
                    if isinstance(author, dict):
                        errors.append(f"Authors 列表第 {i+1} 个元素是字典类型（期望基本类型: str, int, float, bool）")
                        break  # 发现一个错误就足够标记为脏数据
                    elif not isinstance(author, (str, int, float, bool)):
                        errors.append(f"Authors 列表第 {i+1} 个元素类型错误: {type(author).__name__}（期望基本类型: str, int, float, bool）")
                        break
        
        # 验证 Publication Types 字段
        publication_types_raw = item.get("Publication Types")
        if publication_types_raw is not None:
            if not isinstance(publication_types_raw, list):
                errors.append(f"Publication Types 字段类型错误: 期望列表或None，实际是 {type(publication_types_raw).__name__}")
            else:
                # 检查列表中的元素类型
                for i, pub_type in enumerate(publication_types_raw):
                    if isinstance(pub_type, dict):
                        errors.append(f"Publication Types 列表第 {i+1} 个元素是字典类型（期望基本类型: str, int, float, bool）")
                        break  # 发现一个错误就足够标记为脏数据
                    elif not isinstance(pub_type, (str, int, float, bool)):
                        errors.append(f"Publication Types 列表第 {i+1} 个元素类型错误: {type(pub_type).__name__}（期望基本类型: str, int, float, bool）")
                        break
        
        # 如果有任何错误，标记为脏数据
        if errors:
            invalid_metadata.append({
                'index': idx,
                'paper_index': str(paper_index) if paper_index else 'Unknown',
                'title': title[:50] if title else 'Unknown',
                'errors': errors
            })
            continue
        
        # 验证通过，添加到有效数据列表（不进行任何规范化处理）
        valid_metadata.append(item)
    
    # 记录验证结果
    if invalid_metadata:
        logger.warning(f"数据验证完成: 有效 {len(valid_metadata)} 条，脏数据 {len(invalid_metadata)} 条（已过滤，不会导入向量库）")
        # 记录前10条脏数据的详细信息
        for invalid_item in invalid_metadata[:10]:
            logger.warning(f"  脏数据记录 #{invalid_item['index']}: Paper_Index={invalid_item['paper_index']}, "
                         f"Title={invalid_item['title']}, 错误: {', '.join(invalid_item['errors'])}")
        if len(invalid_metadata) > 10:
            logger.warning(f"  ... 还有 {len(invalid_metadata) - 10} 条脏数据记录未显示")
    else:
        logger.info(f"数据验证完成: 全部 {len(valid_metadata)} 条记录格式正确")
    
    return {
        'valid_metadata': valid_metadata,
        'invalid_metadata': invalid_metadata,
        'invalid_count': len(invalid_metadata),
        'normalization_count': 0  # 不进行规范化，始终为0
    }


def validate_and_log_dois(metadata_list: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    验证DOI并记录错误，过滤掉空值和重复DOI的记录
    
    检查空值和重复的DOI，记录日志，并从列表中删除这些错误记录
    对于重复DOI，保留第一个出现的记录，删除后续的重复记录
    
    Args:
        metadata_list: 元数据列表
        
    Returns:
        {
            'valid_metadata': List[Dict],  # 有效的元数据（已删除空DOI和重复DOI的记录）
            'empty_doi_count': int,        # 空DOI数量（已删除）
            'duplicate_doi_count': int,    # 重复DOI数量（已删除的重复记录数）
            'duplicate_dois': List[str]    # 重复的DOI列表
        }
    """
    valid_metadata = []
    seen_dois = set()  # 用于跟踪已见过的DOI
    empty_doi_records = []
    duplicate_doi_records = []
    
    # 遍历所有记录，过滤空DOI和重复DOI
    for idx, metadata in enumerate(metadata_list):
        doi = metadata.get("Digital Object Identifier", "")
        
        # 检查是否为空
        if not doi or not str(doi).strip():
            empty_doi_records.append({
                'index': idx,
                'paper_index': metadata.get("Paper_Index", "Unknown"),
                'title': metadata.get("Title", "Unknown")
            })
            continue  # 跳过空DOI的记录
        
        doi = str(doi).strip()
        
        # 检查是否重复
        if doi in seen_dois:
            duplicate_doi_records.append({
                'index': idx,
                'doi': doi,
                'paper_index': metadata.get("Paper_Index", "Unknown"),
                'title': metadata.get("Title", "Unknown")
            })
            continue  # 跳过重复DOI的记录
        
        # 记录有效的DOI和元数据
        seen_dois.add(doi)
        valid_metadata.append(metadata)
    
    # 记录空DOI的错误
    if empty_doi_records:
        logger.error(f"发现 {len(empty_doi_records)} 条记录的 Digital Object Identifier 为空，已从列表中删除:")
        for record in empty_doi_records:
            logger.error(f"  - 记录 #{record['index']}: Paper_Index={record['paper_index']}, Title={record['title'][:50]}...")
    
    # 记录重复DOI的错误
    doi_groups = {}
    if duplicate_doi_records:
        logger.error(f"发现 {len(duplicate_doi_records)} 条重复的 Digital Object Identifier 记录，已从列表中删除:")
        # 按DOI分组显示
        for record in duplicate_doi_records:
            doi = record['doi']
            if doi not in doi_groups:
                doi_groups[doi] = []
            doi_groups[doi].append(record)
        
        for doi, records in sorted(doi_groups.items(), key=lambda x: len(x[1]), reverse=True):
            logger.error(f"  - DOI: {doi}, 重复记录数: {len(records)}")
            for record in records:
                logger.error(f"    - 记录 #{record['index']}: Paper_Index={record['paper_index']}, Title={record['title'][:50]}...")
    
    # 统计信息
    total_removed = len(empty_doi_records) + len(duplicate_doi_records)
    if total_removed > 0:
        logger.warning(f"DOI验证完成: 删除了 {total_removed} 条错误记录（空DOI: {len(empty_doi_records)}, 重复DOI: {len(duplicate_doi_records)}），剩余 {len(valid_metadata)} 条有效记录")
    else:
        logger.info(f"DOI验证完成: 所有 {len(valid_metadata)} 条记录均有效")
    
    return {
        'valid_metadata': valid_metadata,
        'empty_doi_count': len(empty_doi_records),
        'duplicate_doi_count': len(duplicate_doi_records),
        'duplicate_dois': list(doi_groups.keys()) if duplicate_doi_records else []
    }


def sync_metadata_to_db(
    db: Session,
    metadata_list: List[Dict[str, Any]]
) -> Dict[str, int]:
    """
    将元数据同步到数据库（写入不存在的记录，更新有差异的记录）
    
    根据 paper_index 判断是否已存在：
    - 如果不存在，则写入数据库
    - 如果存在但有差异，则更新数据库记录
    
    Args:
        db: 数据库会话
        metadata_list: 元数据列表（JSON格式）
        
    Returns:
        {
            'added': int,      # 新增数量
            'updated': int,    # 更新数量
            'skipped': int,    # 跳过数量（已存在且无差异）
            'errors': int      # 错误数量
        }
    """
    if not metadata_list:
        logger.warning("元数据列表为空，无需同步")
        return {'added': 0, 'updated': 0, 'skipped': 0, 'errors': 0}
    
    logger.info(f"开始同步 {len(metadata_list)} 条元数据到数据库")
    
    # 批量查询已存在的记录，构建 paper_index -> ArticlesMetadata 的映射
    existing_paper_indices = {
        str(res[0]) for res in db.query(ArticlesMetadata.paper_index).all()
    }
    existing_articles = {
        str(article.paper_index): article 
        for article in db.query(ArticlesMetadata).filter(
            ArticlesMetadata.paper_index.in_(existing_paper_indices)
        ).all()
    }
    
    added = 0
    updated = 0
    skipped = 0
    errors = 0
    
    for item in metadata_list:
        try:
            paper_index = item.get("Paper_Index")
            if not paper_index:
                logger.warning("记录缺少 Paper_Index，跳过")
                errors += 1
                continue
            
            paper_index_str = str(paper_index)
            
            # 处理 analysis_type
            analysis_type_str = item.get("analysis_type")
            if not analysis_type_str:
                # 默认为 PICO
                analysis_type_str = "PICO"
                logger.debug(f"记录 Paper_Index={paper_index_str} 缺少 analysis_type，默认为 PICO")
            
            # 转换为枚举
            try:
                if analysis_type_str == "PICO":
                    analysis_type = AnalysisType.PICO
                elif analysis_type_str == "PI-Co":
                    analysis_type = AnalysisType.PI_Co
                elif analysis_type_str == "PCC":
                    analysis_type = AnalysisType.PCC
                else:
                    logger.warning(f"记录 Paper_Index={paper_index_str} 的 analysis_type={analysis_type_str} 无效，默认为 PICO")
                    analysis_type = AnalysisType.PICO
            except Exception as e:
                logger.warning(f"处理 analysis_type 失败: {e}，默认为 PICO")
                analysis_type = AnalysisType.PICO
            
            # 检查是否已存在
            existing_article = existing_articles.get(paper_index_str)
            
            if existing_article:
                # 记录已存在，检查是否有差异
                has_changes = False
                changes = []
                
                # 比较各个字段
                new_title = item.get("Title", "") or ""
                new_abstract = item.get("Abstract", "") or ""
                new_doi = item.get("Digital Object Identifier", "") or ""
                new_doc_name = item.get("doc_name", "") or ""
                new_doc_type = item.get("doc_type", "") or ""
                new_published = item.get("Published", "") or ""
                
                # 处理 JSON 字段：确保是列表或 None
                new_authors_raw = item.get("Authors")
                if new_authors_raw is None:
                    new_authors = None
                elif isinstance(new_authors_raw, list):
                    new_authors = new_authors_raw
                elif isinstance(new_authors_raw, dict):
                    # 如果是字典，转换为列表（可能包含单个作者信息）
                    new_authors = [new_authors_raw] if new_authors_raw else None
                else:
                    new_authors = None
                    logger.warning(f"记录 Paper_Index={paper_index_str} 的 Authors 字段类型异常: {type(new_authors_raw)}，将设为 None")
                
                new_publication_types_raw = item.get("Publication Types")
                if new_publication_types_raw is None:
                    new_publication_types = None
                elif isinstance(new_publication_types_raw, list):
                    new_publication_types = new_publication_types_raw
                elif isinstance(new_publication_types_raw, dict):
                    # 如果是字典，转换为列表
                    new_publication_types = [new_publication_types_raw] if new_publication_types_raw else None
                else:
                    new_publication_types = None
                    logger.warning(f"记录 Paper_Index={paper_index_str} 的 Publication Types 字段类型异常: {type(new_publication_types_raw)}，将设为 None")
                
                # 比较并更新字段
                if existing_article.title != new_title:
                    changes.append(f"title: {existing_article.title[:50] if existing_article.title else 'None'}... -> {new_title[:50] if new_title else 'None'}...")
                    existing_article.title = new_title
                    has_changes = True
                
                if existing_article.abstract != new_abstract:
                    old_len = len(existing_article.abstract) if existing_article.abstract else 0
                    new_len = len(new_abstract) if new_abstract else 0
                    changes.append(f"abstract: 长度 {old_len} -> {new_len}")
                    existing_article.abstract = new_abstract
                    has_changes = True
                
                if existing_article.doi != new_doi:
                    changes.append(f"doi: {existing_article.doi or 'None'} -> {new_doi or 'None'}")
                    existing_article.doi = new_doi
                    has_changes = True
                
                if existing_article.doc_name != new_doc_name:
                    changes.append(f"doc_name: {existing_article.doc_name or 'None'} -> {new_doc_name or 'None'}")
                    existing_article.doc_name = new_doc_name
                    has_changes = True
                
                if existing_article.doc_type != new_doc_type:
                    changes.append(f"doc_type: {existing_article.doc_type or 'None'} -> {new_doc_type or 'None'}")
                    existing_article.doc_type = new_doc_type
                    has_changes = True
                
                if existing_article.analysis_type != analysis_type:
                    changes.append(f"analysis_type: {existing_article.analysis_type} -> {analysis_type}")
                    existing_article.analysis_type = analysis_type
                    has_changes = True
                
                if existing_article.published != new_published:
                    changes.append(f"published: {existing_article.published or 'None'} -> {new_published or 'None'}")
                    existing_article.published = new_published
                    has_changes = True
                
                # 比较列表字段（Authors, Publication Types）- 使用安全的比较方式
                existing_authors = existing_article.authors if existing_article.authors is not None else []
                existing_publication_types = existing_article.publication_types if existing_article.publication_types is not None else []
                new_authors_list = new_authors if new_authors is not None else []
                new_publication_types_list = new_publication_types if new_publication_types is not None else []
                
                if existing_authors != new_authors_list:
                    changes.append(f"authors: {len(existing_authors)} -> {len(new_authors_list)}")
                    existing_article.authors = new_authors
                    has_changes = True
                
                if existing_publication_types != new_publication_types_list:
                    changes.append(f"publication_types: {len(existing_publication_types)} -> {len(new_publication_types_list)}")
                    existing_article.publication_types = new_publication_types
                    has_changes = True
                
                if has_changes:
                    # 有差异，更新记录
                    logger.info(f"更新记录 Paper_Index={paper_index_str}: {', '.join(changes)}")
                    updated += 1
                    
                    # 批量提交，防止内存溢出
                    if (added + updated) % 100 == 0:
                        db.commit()
                        logger.debug(f"已同步 {added} 条新增，{updated} 条更新到数据库...")
                else:
                    # 无差异，跳过
                    skipped += 1
            else:
                # 记录不存在，创建新记录
                # 处理 JSON 字段：确保是列表或 None
                authors_raw = item.get("Authors")
                if authors_raw is None:
                    authors = None
                elif isinstance(authors_raw, list):
                    authors = authors_raw
                elif isinstance(authors_raw, dict):
                    authors = [authors_raw] if authors_raw else None
                else:
                    authors = None
                    logger.warning(f"记录 Paper_Index={paper_index_str} 的 Authors 字段类型异常: {type(authors_raw)}，将设为 None")
                
                publication_types_raw = item.get("Publication Types")
                if publication_types_raw is None:
                    publication_types = None
                elif isinstance(publication_types_raw, list):
                    publication_types = publication_types_raw
                elif isinstance(publication_types_raw, dict):
                    publication_types = [publication_types_raw] if publication_types_raw else None
                else:
                    publication_types = None
                    logger.warning(f"记录 Paper_Index={paper_index_str} 的 Publication Types 字段类型异常: {type(publication_types_raw)}，将设为 None")
                
                article = ArticlesMetadata(
                    paper_index=paper_index_str,
                    title=item.get("Title", "") or "",
                    abstract=item.get("Abstract", "") or "",
                    doi=item.get("Digital Object Identifier", "") or "",
                    doc_name=item.get("doc_name", "") or "",
                    doc_type=item.get("doc_type", "") or "",
                    analysis_type=analysis_type,
                    published=item.get("Published", "") or "",
                    authors=authors,
                    publication_types=publication_types
                )
                db.add(article)
                existing_articles[paper_index_str] = article  # 更新本地缓存
                added += 1
                
                # 批量提交，防止内存溢出
                if (added + updated) % 100 == 0:
                    db.commit()
                    logger.debug(f"已同步 {added} 条新增，{updated} 条更新到数据库...")
        except Exception as e:
            paper_index_str = str(item.get('Paper_Index', 'Unknown'))
            logger.error(f"同步记录 Paper_Index={paper_index_str} 到数据库失败: {e}")
            import traceback
            logger.error(traceback.format_exc())
            errors += 1
            # 尝试回滚当前记录，但继续处理其他记录
            # 注意：如果是在批量提交中失败，可能需要回滚整个批次
            try:
                # 检查是否有未提交的更改
                if db.dirty or db.new or db.deleted:
                    db.rollback()
                    logger.warning(f"已回滚 Paper_Index={paper_index_str} 的更改，继续处理其他记录")
            except Exception as rollback_e:
                logger.error(f"回滚失败: {rollback_e}")
            continue
    
    # 最终提交
    try:
        db.commit()
        logger.info(f"数据库同步完成: 新增 {added} 条，更新 {updated} 条，跳过 {skipped} 条（已存在且无差异），错误 {errors} 条")
    except Exception as e:
        logger.error(f"提交数据库事务失败: {e}")
        import traceback
        logger.error(traceback.format_exc())
        try:
            db.rollback()
        except Exception as rollback_e:
            logger.error(f"回滚数据库事务也失败: {rollback_e}")
        # 注意：这里不将已添加的记录计入错误，因为可能部分记录已经成功提交（批量提交）
        # 如果需要更精确的错误统计，需要在每个记录处理时单独提交
    
    return {
        'added': added,
        'updated': updated,
        'skipped': skipped,
        'errors': errors
    }

