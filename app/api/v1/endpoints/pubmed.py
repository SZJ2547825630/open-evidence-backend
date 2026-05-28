import json
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from app.schemas.rag_data import IndexTaskResponse, AnalysisType
from app.services.RAG_services.evidence_retriever_service import get_evidence_retriever
from app.services.RAG_services.RAG_Model.evidence_retriever import EvidenceRetriever
from app.services.task_manager import get_task_manager

from app.services.pubmedretriever_new import (
    iter_mineru_md_files,
    md_file_to_pubmed_record,
    extract_title_from_md_file,
    extract_first_author_from_md_file,
)

logger = logging.getLogger(__name__)
router = APIRouter()


class PubmedImportRequest(BaseModel):
    mineru_base_path: str = Field(..., description="mineru 输出根目录（递归查找 **/markdown/*.md）")
    evidence_type: str = Field("doc", description="写入向量库 evidence_type")
    analysis_types: Optional[List[AnalysisType]] = Field(default=None, description="仅索引指定分析类型")
    output_dir: Optional[str] = Field(default=None, description="metadata/failed 输出目录")


def _safe_write_json(path: str, data: Any) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def _rel_doc_name(md_path: str, mineru_root: str) -> str:
    try:
        return str(Path(md_path).relative_to(Path(mineru_root))).replace("\\", "/")
    except Exception:
        return md_path


@router.post("/import", response_model=IndexTaskResponse)
def import_mineru_folder_to_vector_store(
    request: PubmedImportRequest,
    retriever: EvidenceRetriever = Depends(get_evidence_retriever),
):
    base_path = Path(request.mineru_base_path)
    if not base_path.is_dir():
        raise HTTPException(400, f"mineru_base_path 不存在或不是目录: {request.mineru_base_path}")

    md_files = iter_mineru_md_files(str(base_path))
    if not md_files:
        raise HTTPException(400, f"未找到 markdown/*.md: {request.mineru_base_path}")

    analysis_types = [at.value for at in request.analysis_types] if request.analysis_types else None

    task_manager = get_task_manager()

    # ✅ 先检查是否已有任务在跑，避免生成误导性的 out_dir
    running = task_manager.get_running_task("pubmed-import")
    if running:
        msg = "已有 PubMed 导入任务在运行中，直接返回该任务。"
        # 尽量返回真实输出路径（如果 task 对象里带 params）
        try:
            rp = getattr(running, "params", None) or {}
            if rp.get("metadata_json_path"):
                msg += f" metadata_json_path={rp.get('metadata_json_path')}"
            if rp.get("failed_json_path"):
                msg += f" failed_json_path={rp.get('failed_json_path')}"
        except Exception:
            pass

        return IndexTaskResponse(
            task_id=running.task_id,
            status=running.status.value,
            message=msg,
        )

    # ✅ 只有确定要提交新任务时才创建 out_dir
    out_dir = Path(request.output_dir) if request.output_dir else (
        Path("data") / "pubmed_import" / datetime.now().strftime("%Y%m%d_%H%M%S")
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    metadata_json_path = str(out_dir / "metadata.json")
    failed_json_path = str(out_dir / "failed.json")

    params = {
        "mineru_base_path": str(base_path),
        "metadata_json_path": metadata_json_path,
        "failed_json_path": failed_json_path,
        "evidence_type": request.evidence_type,
        "analysis_types": analysis_types,
    }

    def execute_pubmed_import(p: Dict[str, Any]) -> Dict[str, Any]:
        mineru_root = p["mineru_base_path"]
        md_list = iter_mineru_md_files(mineru_root)

        metadata: List[dict] = []
        failed: List[dict] = []

        logger.info(
            "PubMed import started: mineru_root=%s md_count=%d out_dir=%s",
            mineru_root, len(md_list), str(Path(p["metadata_json_path"]).parent),
        )

        for md in md_list:
            md = str(md)
            doc_name = _rel_doc_name(md, mineru_root)

            try:
                qr = md_file_to_pubmed_record(md, base_path=mineru_root)
            except Exception as e:
                logger.error("md_file_to_pubmed_record crashed: doc=%s err=%s", doc_name, e, exc_info=True)
                qr = None

            if qr and getattr(qr, "record", None):
                metadata.append(qr.record)
                logger.info(
                    "pubmed ok: doc=%s pmid=%s doi=%s",
                    doc_name,
                    qr.record.get("Paper_Index"),
                    qr.record.get("Digital Object Identifier"),
                )
            else:
                # 失败也尽可能记录“为什么”
                extracted_title = getattr(qr, "extracted_title", None) if qr else None
                extracted_author = getattr(qr, "extracted_author", None) if qr else None
                extracted_doi = getattr(qr, "extracted_doi", None) if qr else None
                tried_queries = getattr(qr, "tried_queries", None) if qr else None
                uid_count = getattr(qr, "uid_count", None) if qr else None
                stage = getattr(qr, "stage", None) if qr else None
                reason = getattr(qr, "reason", None) if qr else None

                # 如果 retriever_new 没实现这些字段，fallback 到旧的抽取函数
                title = extracted_title if extracted_title is not None else extract_title_from_md_file(md)
                author = extracted_author if extracted_author is not None else extract_first_author_from_md_file(md)

                failed_item = {
                    "doc_name": doc_name,
                    "title": title,
                    "author": author,
                    "doi": extracted_doi,
                    "reason": reason or "unknown",
                    "stage": stage or "md_to_record",
                    "uid_count": uid_count,
                    "tried_queries": tried_queries or [],
                }
                failed.append(failed_item)
                logger.warning(
                    "pubmed failed: doc=%s reason=%s stage=%s doi=%s",
                    doc_name, failed_item["reason"], failed_item["stage"], failed_item["doi"],
                )

        # ✅ 落盘：检索阶段输出
        _safe_write_json(p["metadata_json_path"], metadata)
        _safe_write_json(p["failed_json_path"], failed)

        # ✅ 索引阶段：调用 indexer
        from app.db.base import SessionLocal
        db = SessionLocal()

        index_stats: Dict[str, Any] = {}
        index_error: Optional[str] = None
        chunk_stats: Dict[str, Any] = {}
        chunk_error: Optional[str] = None

        try:
            index_stats = retriever.index_literature(
                db=db,
                metadata_json_path=p["metadata_json_path"],
                doc_base_path=p.get("mineru_base_path"),
                evidence_type=p.get("evidence_type", "doc"),
                analysis_types=p.get("analysis_types"),
            ) or {}
        except Exception as e:
            index_error = str(e)
            logger.error("index_literature failed: %s", e, exc_info=True)

        # ✅ 文档证据级向量化：调用 index_evidence_chunks
        try:
            chunk_stats = retriever.index_evidence_chunks(
                db=db,
                metadata_json_path=p["metadata_json_path"],
                doc_base_path=p.get("mineru_base_path"),
                analysis_types=p.get("analysis_types"),
            ) or {}
        except Exception as e:
            chunk_error = str(e)
            logger.error("index_evidence_chunks failed: %s", e, exc_info=True)
        finally:
            db.close()

        logger.info(
            "PubMed import finished: total_md=%d pubmed_success=%d pubmed_failed=%d "
            "index_stats=%s index_error=%s chunk_stats=%s chunk_error=%s",
            len(md_list),
            len(metadata),
            len(failed),
            index_stats,
            index_error,
            chunk_stats,
            chunk_error,
        )

        return {
            "total_md": len(md_list),
            "success": len(metadata),
            "failed": len(failed),
            "metadata_json_path": p["metadata_json_path"],
            "failed_json_path": p["failed_json_path"],
            "index_stats": index_stats,
            "index_error": index_error,
            "chunk_stats": chunk_stats,
            "chunk_error": chunk_error,
        }

    try:
        task_id = task_manager.submit_task(
            task_type="pubmed-import",
            params=params,
            task_func=execute_pubmed_import,
            allow_duplicate=False,
        )
    except Exception as e:
        logger.error("submit pubmed-import failed: %s", e, exc_info=True)
        raise HTTPException(500, f"提交任务失败: {str(e)}")

    return IndexTaskResponse(
        task_id=task_id,
        status="pending",
        message=f"PubMed 导入任务已提交。输出目录: {out_dir}",
    )
