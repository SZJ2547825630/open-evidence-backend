"""
向量库管理相关端点
"""
from fastapi import APIRouter, Depends, HTTPException, status
from typing import List, Dict, Any
from sqlalchemy.orm import Session
import logging

from app.db.base import get_db
from app.models.rag_data import ArticlesMetadata, VectorCollection, VectorCollectionChunk
from app.schemas.rag_data import (
    VectorCollectionListResponse,
    VectorChunkQueryRequest,
    VectorChunkQueryResponse,
    VectorChunkDeleteRequest,
    VectorChunkDeleteResponse,
    VectorCollectionDeleteResponse,
    VectorCollectionRenameRequest,
    VectorCollectionRenameResponse,
    VectorCollectionStatsResponse,
    VectorChunkSearchByDOIsRequest,
    VectorChunkSearchByDOIsResponse,
    EvidenceChunkResultLite
)
from app.services.RAG_services.evidence_retriever_service import get_evidence_retriever
from app.services.RAG_services.RAG_Model.evidence_retriever import EvidenceRetriever
from app.utils.doi import normalize_doi, normalize_dois

logger = logging.getLogger(__name__)

router = APIRouter()


@router.get("/collections", response_model=VectorCollectionListResponse, status_code=status.HTTP_200_OK)
def list_collections(
    db: Session = Depends(get_db),
    retriever: EvidenceRetriever = Depends(get_evidence_retriever)
):
    """
    查看当前所有 collection 列表
    
    返回所有已创建的向量库集合名称，并与 MySQL 中的 VectorCollection 表进行匹配验证
    """
    try:
        # 从向量库获取集合列表
        vector_collections = retriever.get_available_collections()
        logger.info(f"从向量库获取到 {len(vector_collections)} 个集合")
        
        # 从 MySQL 查询 VectorCollection 表
        db_collections = db.query(VectorCollection).all()
        db_collection_names = {col.collection_name for col in db_collections}
        logger.info(f"从数据库获取到 {len(db_collection_names)} 个集合记录")
        
        # 匹配验证：检查向量库集合是否在数据库中存在
        matched_collections = []
        unmatched_collections = []
        
        for collection_name in vector_collections:
            if collection_name in db_collection_names:
                matched_collections.append(collection_name)
            else:
                unmatched_collections.append(collection_name)
                logger.warning(f"集合 {collection_name} 在向量库中存在，但在数据库 VectorCollection 表中不存在")
        
        # 检查数据库中存在但向量库中不存在的集合
        vector_collection_set = set(vector_collections)
        db_only_collections = db_collection_names - vector_collection_set
        if db_only_collections:
            logger.warning(f"以下集合在数据库中存在，但在向量库中不存在: {list(db_only_collections)}")
        
        logger.info(
            f"集合匹配结果: 匹配 {len(matched_collections)} 个，"
            f"向量库独有 {len(unmatched_collections)} 个，"
            f"数据库独有 {len(db_only_collections)} 个"
        )
        
        return VectorCollectionListResponse(
            collections=vector_collections,
            total=len(vector_collections)
        )
    except Exception as e:
        logger.error(f"获取集合列表失败: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"获取集合列表失败: {str(e)}"
        )


@router.post("/chunks/query", response_model=VectorChunkQueryResponse, status_code=status.HTTP_200_OK)
def query_chunks(
    request: VectorChunkQueryRequest,
    retriever: EvidenceRetriever = Depends(get_evidence_retriever)
):
    """
    在给定 collection 下查看对应 ID 的区块内容
    
    根据集合名称和文档ID列表，查询对应的区块内容、元数据和可选的向量嵌入
    """
    try:
        missing_ids, found_data = retriever.vector_store.query_by_ids(
            doc_type=request.collection_name,
            ids=request.ids,
            include_embeddings=request.include_embeddings,
            include_metadatas=request.include_metadatas
        )
        
        logger.info(
            f"查询集合 {request.collection_name}: "
            f"找到 {len(found_data)} 个文档，缺失 {len(missing_ids)} 个ID"
        )
        
        return VectorChunkQueryResponse(
            collection_name=request.collection_name,
            found_chunks=found_data,
            missing_ids=missing_ids,
            found_count=len(found_data),
            missing_count=len(missing_ids)
        )
    except Exception as e:
        logger.error(f"查询区块失败: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"查询区块失败: {str(e)}"
        )


@router.post("/chunks/search_by_dois", response_model=VectorChunkSearchByDOIsResponse, status_code=status.HTTP_200_OK)
def search_chunks_by_dois(
    request: VectorChunkSearchByDOIsRequest,
    db: Session = Depends(get_db),
    retriever: EvidenceRetriever = Depends(get_evidence_retriever)
):
    """
    基于固定的DOIs在向量库中检索证据区块
    
    给定查询问题和文献DOI列表，自动查找这些文献对应的元数据（分析类型等），
    然后仅在这些特定的文献范围内检索相关的证据区块。
    """
    try:
        if not request.dois:
            return VectorChunkSearchByDOIsResponse(
                evidence_chunks_by_doi={},
                total_dois=0,
                total_chunks=0
            )

        normalized_dois = normalize_dois(request.dois)
        if not normalized_dois:
            return VectorChunkSearchByDOIsResponse(
                evidence_chunks_by_doi={},
                total_dois=0,
                total_chunks=0
            )

        logger.info(f"基于固定DOIs检索区块，目标DOI数: {len(normalized_dois)}")

        # 与 evaluate_guideline=True 的补 DOI 逻辑对齐：
        # 1. 先查 MySQL 拿 DOI -> analysis_type
        # 2. 再对 evidence_{analysis_type} 直接做 metadata filter get
        articles = db.query(ArticlesMetadata).filter(
            ArticlesMetadata.doi.in_(normalized_dois)
        ).all()

        if not articles:
            logger.warning("在 articles_metadata 中未找到任何目标 DOI")
            return VectorChunkSearchByDOIsResponse(
                evidence_chunks_by_doi={},
                total_dois=0,
                total_chunks=0
            )

        collection_groups: Dict[str, List[str]] = {}
        doi_to_title: Dict[str, str] = {}

        for article in articles:
            doi = normalize_doi(article.doi)
            analysis_type = article.analysis_type.value if hasattr(article.analysis_type, "value") else str(article.analysis_type or "")
            if not doi or not analysis_type:
                continue

            collection_name = f"evidence_{analysis_type}"
            collection_groups.setdefault(collection_name, []).append(doi)
            doi_to_title[doi] = article.title or ""

        formatted_chunks: Dict[str, List[EvidenceChunkResultLite]] = {}
        total_chunks = 0

        for collection_name, dois in collection_groups.items():
            unique_dois = normalize_dois(dois)
            where_filter: Dict[str, Any]
            if len(unique_dois) == 1:
                where_filter = {"doi": unique_dois[0]}
            else:
                where_filter = {"doi": {"$in": unique_dois}}

            results = retriever.vector_store.get_by_where(
                doc_type=collection_name,
                where=where_filter,
                include_documents=True,
                include_metadatas=True,
                include_embeddings=False
            )

            logger.info(f"集合 {collection_name} 直接查询到 {len(results)} 个区块")

            for item in results:
                metadata = item.get("metadata", {}) or {}
                doi = normalize_doi(metadata.get("doi", ""))
                if not doi or doi not in unique_dois:
                    continue

                formatted_chunks.setdefault(doi, []).append(
                    EvidenceChunkResultLite(
                        score=1.0,
                        paragraph_text=item.get("document", "") or "",
                        doi=doi,
                        analysis_type=metadata.get("analysis_type", "") or collection_name.removeprefix("evidence_"),
                        doc_title=metadata.get("doc_title") or doi_to_title.get(doi)
                    )
                )

        for doi, chunks in formatted_chunks.items():
            chunks.sort(key=lambda x: (x.analysis_type, x.doc_title or ""))
            total_chunks += len(chunks)
                
        return VectorChunkSearchByDOIsResponse(
            evidence_chunks_by_doi=formatted_chunks,
            total_dois=len(formatted_chunks),
            total_chunks=total_chunks
        )
    except Exception as e:
        logger.error(f"基于固定DOIs检索区块失败: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"基于固定DOIs检索区块失败: {str(e)}"
        )


@router.post("/chunks/delete", response_model=VectorChunkDeleteResponse, status_code=status.HTTP_200_OK)
def delete_chunks(
    request: VectorChunkDeleteRequest,
    db: Session = Depends(get_db),
    retriever: EvidenceRetriever = Depends(get_evidence_retriever)
):
    """
    在给定 collection 下删除对应 ID 的区块
    
    根据集合名称和文档ID列表，删除对应的区块。
    如果是 doc_ 开头的集合，还会同步删除 MySQL 中 ArticlesMetadata 表的对应数据。
    无论什么集合，都会删除 VectorCollectionChunk 表中的对应数据。
    """
    try:
        collection_name = request.collection_name
        
        # 如果是 doc_ 开头的集合，需要先查询向量库获取 metadata 中的 paper_index
        paper_indices_to_delete = set()
        if collection_name.startswith("doc_"):
            logger.info(f"检测到 doc_ 开头的集合，需要同步删除 ArticlesMetadata 表数据")
            
            # 先查询向量库获取这些ID的metadata信息
            missing_ids_query, found_data = retriever.vector_store.query_by_ids(
                doc_type=collection_name,
                ids=request.ids,
                include_metadatas=True,
                include_embeddings=False
            )
            
            # 从metadata中提取paper_index
            for chunk_id, chunk_data in found_data.items():
                metadata = chunk_data.get("metadata", {})
                paper_index = metadata.get("paper_index")
                if paper_index:
                    paper_indices_to_delete.add(str(paper_index))
                    logger.debug(f"从区块 {chunk_id} 提取到 paper_index: {paper_index}")
            
            # 删除 ArticlesMetadata 表中对应的数据
            if paper_indices_to_delete:
                deleted_articles_count = db.query(ArticlesMetadata).filter(
                    ArticlesMetadata.paper_index.in_(paper_indices_to_delete)
                ).delete(synchronize_session=False)
                db.commit()
                logger.info(f"从 ArticlesMetadata 表删除 {deleted_articles_count} 条记录（paper_index: {list(paper_indices_to_delete)}）")
            else:
                logger.warning(f"未找到任何 paper_index，跳过 ArticlesMetadata 表删除")
        
        # 删除向量库中的区块
        deleted_ids, missing_ids = retriever.vector_store.delete_by_ids(
            doc_type=collection_name,
            ids=request.ids
        )
        
        # 删除 VectorCollectionChunk 表中的数据（无论什么集合都需要）
        deleted_chunks_count = 0
        if deleted_ids:
            deleted_chunks_count = db.query(VectorCollectionChunk).filter(
                VectorCollectionChunk.vector_chunk_id.in_(deleted_ids)
            ).delete(synchronize_session=False)
            db.commit()
            logger.info(f"从 VectorCollectionChunk 表删除 {deleted_chunks_count} 条记录")
        
        logger.info(
            f"删除集合 {collection_name} 中的区块: "
            f"向量库成功删除 {len(deleted_ids)} 个，缺失 {len(missing_ids)} 个ID，"
            f"数据库删除 {deleted_chunks_count} 条 VectorCollectionChunk 记录"
        )
        
        return VectorChunkDeleteResponse(
            collection_name=collection_name,
            deleted_ids=deleted_ids,
            missing_ids=missing_ids,
            deleted_count=len(deleted_ids),
            missing_count=len(missing_ids)
        )
    except Exception as e:
        db.rollback()
        logger.error(f"删除区块失败: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"删除区块失败: {str(e)}"
        )


@router.delete("/collections/{collection_name}", response_model=VectorCollectionDeleteResponse, status_code=status.HTTP_200_OK)
def delete_collection(
    collection_name: str,
    retriever: EvidenceRetriever = Depends(get_evidence_retriever)
):
    """
    删除给定的 collection 集合
    
    删除整个向量库集合及其所有数据
    """
    try:
        # 检查集合是否存在
        available_collections = retriever.get_available_collections()
        if collection_name not in available_collections:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"集合 {collection_name} 不存在"
            )
        
        # 删除集合
        retriever.vector_store.delete_collection(collection_name)
        
        logger.info(f"成功删除集合: {collection_name}")
        
        return VectorCollectionDeleteResponse(
            collection_name=collection_name,
            success=True,
            message=f"集合 {collection_name} 已成功删除"
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"删除集合失败: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"删除集合失败: {str(e)}"
        )


@router.put("/collections/rename", response_model=VectorCollectionRenameResponse, status_code=status.HTTP_200_OK)
def rename_collection(
    request: VectorCollectionRenameRequest,
    db: Session = Depends(get_db),
    retriever: EvidenceRetriever = Depends(get_evidence_retriever)
):
    """
    重命名指定的 collection 集合
    
    将 ChromaDB 中的集合名称从 old_name 修改为 new_name，并同步更新 MySQL 数据库中的 VectorCollection 表
    """
    try:
        old_name = request.old_name
        new_name = request.new_name
        
        # 验证参数
        if not old_name or not new_name:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="集合名称不能为空"
            )
        
        if old_name == new_name:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="新旧集合名称不能相同"
            )
        
        # 检查旧集合是否存在
        available_collections = retriever.get_available_collections()
        if old_name not in available_collections:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"集合 {old_name} 不存在"
            )
        
        # 检查新名称是否已存在
        if new_name in available_collections:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"集合 {new_name} 已存在，无法重命名"
            )
        
        # 检查 MySQL 中是否已存在新名称
        existing_collection = db.query(VectorCollection).filter_by(collection_name=new_name).first()
        if existing_collection:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"数据库中存在集合 {new_name}，无法重命名"
            )
        
        # 重命名 ChromaDB 集合
        try:
            retriever.vector_store.rename_collection(old_name, new_name)
            logger.info(f"成功将 ChromaDB 集合 {old_name} 重命名为 {new_name}")
        except ValueError as e:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"重命名 ChromaDB 集合失败: {str(e)}"
            )
        
        # 同步更新 MySQL 数据库中的 VectorCollection 表
        db_collection = db.query(VectorCollection).filter_by(collection_name=old_name).first()
        if db_collection:
            db_collection.collection_name = new_name
            db.commit()
            logger.info(f"成功更新 MySQL 数据库中的集合名称: {old_name} -> {new_name}")
        else:
            logger.warning(f"MySQL 数据库中不存在集合 {old_name}，跳过数据库更新")
        
        return VectorCollectionRenameResponse(
            old_name=old_name,
            new_name=new_name,
            success=True,
            message=f"集合 {old_name} 已成功重命名为 {new_name}"
        )
    except HTTPException:
        raise
    except Exception as e:
        db.rollback()
        logger.error(f"重命名集合失败: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"重命名集合失败: {str(e)}"
        )


@router.get("/collections/{collection_name}/stats", response_model=VectorCollectionStatsResponse, status_code=status.HTTP_200_OK)
def get_collection_stats(
    collection_name: str,
    retriever: EvidenceRetriever = Depends(get_evidence_retriever)
):
    """
    获取指定 collection 的统计信息和示例元数据
    
    返回集合中存储的区块总数，以及一个示例区块的元数据信息
    """
    try:
        # 检查集合是否存在
        available_collections = retriever.get_available_collections()
        if collection_name not in available_collections:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"集合 {collection_name} 不存在"
            )
        
        # 获取集合统计信息
        stats = retriever.vector_store.get_collection_stats(collection_name)
        
        logger.info(
            f"获取集合 {collection_name} 统计信息: "
            f"区块总数={stats['chunk_count']}, "
            f"示例区块ID={stats.get('sample_chunk_id', 'N/A')}"
        )
        
        return VectorCollectionStatsResponse(
            collection_name=collection_name,
            chunk_count=stats["chunk_count"],
            sample_chunk=stats.get("sample_chunk"),
            sample_chunk_id=stats.get("sample_chunk_id")
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"获取集合统计信息失败: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"获取集合统计信息失败: {str(e)}"
        )

