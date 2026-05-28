#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
指南预处理脚本 - 将医学指南MD文件处理并入库

主要功能：MD标准化 -> Recommendation抽取 -> 数据库入库 -> 向量化（可选）

用法示例:
    python scripts/clinical/process_guidelines.py                    # 处理所有指南
    python scripts/clinical/process_guidelines.py --with-vector      # 含向量化
    python scripts/clinical/process_guidelines.py --file xxx.md      # 单文件处理
    python scripts/clinical/process_guidelines.py --debug-only       # 仅debug不入库
    python scripts/clinical/process_guidelines.py --test             # 测试模式(前3个)
"""

import argparse
import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Dict, Any

project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root))

from dotenv import load_dotenv
load_dotenv(project_root / ".env")

from app.db.base import SessionLocal, engine, Base
from app.models.clinical_data import GuidelineMetadata, Recommendation
from app.utils.file_process.guideline_process.md_normalizer import MDNormalizer, NormalizedDocument
from app.utils.file_process.guideline_process.recommendation_extractor import (
    RecommendationExtractor, 
    ExtractedRecommendation,
    CandidateBlock
)
from app.utils.file_process.guideline_process.guideline_indexer import GuidelineIndexer

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

DEFAULT_INPUT_DIR = "/home/zhengqianhe/rag/open-evidence-backend/高血压指南整理"
DEFAULT_MODEL_NAME = "qwen3-max"
DEBUG_OUTPUT_DIR = Path(__file__).parent / "debug_output"


def create_tables(drop_first: bool = False):
    """创建数据库表"""
    if drop_first:
        logger.warning("删除现有表...")
        from app.models.clinical_data import GuidelineMetadata, Recommendation
        Recommendation.__table__.drop(engine, checkfirst=True)
        GuidelineMetadata.__table__.drop(engine, checkfirst=True)
        logger.info("旧表已删除")
    
    Base.metadata.create_all(bind=engine)
    logger.info("数据库表准备就绪")


def truncate_clinical_tables():
    """清空临床版相关表（TRUNCATE，重置自增主键）"""
    from sqlalchemy import text
    
    db = SessionLocal()
    try:
        dialect = engine.dialect.name
        
        if dialect == 'mysql':
            db.execute(text("SET FOREIGN_KEY_CHECKS = 0"))
            db.execute(text("TRUNCATE TABLE recommendation"))
            db.execute(text("TRUNCATE TABLE guideline_metadata"))
            db.execute(text("SET FOREIGN_KEY_CHECKS = 1"))
        else:
            db.execute(text("TRUNCATE TABLE recommendation RESTART IDENTITY CASCADE"))
            db.execute(text("TRUNCATE TABLE guideline_metadata RESTART IDENTITY CASCADE"))
        
        db.commit()
        logger.info("已清空数据库表并重置主键")
        return True
        
    except Exception as e:
        logger.error(f"清空数据库表失败: {e}")
        db.rollback()
        return False
    finally:
        db.close()


def get_vector_store():
    """获取向量库实例"""
    try:
        from app.services.RAG_services.RAG_Model.vector_store import VectorStore
        
        embedding_model = os.getenv("EMBEDDING_MODEL_NAME", "BAAI/bge-m3")
        local_model_path = os.getenv("EMBEDDING_MODEL_NAME")
        chroma_host = os.getenv("CHROMA_HOST", "localhost")
        chroma_port = int(os.getenv("CHROMA_PORT", "28000"))
        
        if local_model_path and os.path.exists(local_model_path):
            logger.info(f"使用本地模型: {local_model_path}")
            return VectorStore(
                local_model_path=local_model_path,
                chroma_host=chroma_host,
                chroma_port=chroma_port
            )
        else:
            logger.info(f"使用模型: {embedding_model}")
            return VectorStore(
                embedding_model_name=embedding_model,
                chroma_host=chroma_host,
                chroma_port=chroma_port
            )
    except Exception as e:
        logger.warning(f"无法初始化向量库: {e}")
        import traceback
        traceback.print_exc()
        return None


def clear_vector_collection(collection_name: str = "recommendation_Guideline"):
    """清空向量库中的指定collection"""
    try:
        import chromadb
        
        chroma_host = os.getenv("CHROMA_HOST", "localhost")
        chroma_port = int(os.getenv("CHROMA_PORT", "28000"))
        
        logger.info(f"连接 ChromaDB: {chroma_host}:{chroma_port}")
        client = chromadb.HttpClient(host=chroma_host, port=chroma_port)
        
        collection_names = client.list_collections()
        
        if collection_name in collection_names:
            collection = client.get_collection(collection_name)
            count = collection.count()
            client.delete_collection(collection_name)
            logger.info(f"已清空 {collection_name} (原有 {count} 条)")
            return True
        else:
            logger.info(f"collection不存在: {collection_name}")
            return True
            
    except Exception as e:
        logger.error(f"清空collection失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def save_debug_output(
    guideline_name: str,
    md_path: Path,
    normalized_doc: NormalizedDocument,
    candidates: List[CandidateBlock],
    recommendations: List[ExtractedRecommendation],
    result: Optional[Dict] = None
):
    """保存debug输出到JSON文件"""
    DEBUG_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    debug_data = {
        "guideline_name": guideline_name,
        "file_path": str(md_path),
        "process_time": datetime.now().isoformat(),
        "stages": {
            "1_normalized_blocks": {
                "description": "MD标准化后的内容块列表",
                "total_blocks": len(normalized_doc.blocks),
                "blocks": [
                    {
                        "block_id": block.block_id,
                        "block_type": block.block_type,
                        "heading_path": block.heading_path,
                        "heading_level": block.heading_level,
                        "line_range": [block.line_start, block.line_end],
                        "content_preview": block.content[:200] + "..." if len(block.content) > 200 else block.content
                    }
                    for block in normalized_doc.blocks
                ]
            },
            "2_rule_recall_candidates": {
                "description": "规则召回的候选块（可能包含推荐意见的段落）",
                "explanation": "候选分数 = 关键词分数×0.4 + 结构分数×0.3 + 等级标记分数×0.3，分数>0.3的保留",
                "total_candidates": len(candidates),
                "candidates": [
                    {
                        "score": round(c.score, 3),
                        "block_type": c.block.block_type,
                        "heading_path": c.block.heading_path,
                        "content": c.block.content
                    }
                    for c in candidates
                ]
            },
            "3_extracted_recommendations": {
                "description": "从候选块中抽取的Recommendation（场景化版本）",
                "extract_method": "LLM" if recommendations else "无",
                "total_recommendations": len(recommendations),
                "recommendations": [
                    {
                        "scenario": rec.scenario,  # 推荐场景（用于检索匹配）
                        "scenario_length": len(rec.scenario),
                        "rec_text": rec.rec_text,  # 具体推荐
                        "rec_text_length": len(rec.rec_text),
                        "topic": rec.topic,
                        "strength": rec.strength,
                        "evidence_level": rec.evidence_level,
                        "applicability": rec.applicability.to_dict() if rec.applicability else None,
                        "supporting_context": rec.supporting_context,
                        "supporting_context_length": len(rec.supporting_context) if rec.supporting_context else 0,
                        "heading_path": rec.heading_path,
                        "source_block_id": rec.source_block_id
                    }
                    for rec in recommendations
                ]
            }
        },
        "statistics": {
            "total_blocks": len(normalized_doc.blocks),
            "total_candidates": len(candidates),
            "total_recommendations": len(recommendations),
            "avg_rec_text_length": round(
                sum(len(r.rec_text) for r in recommendations) / len(recommendations), 1
            ) if recommendations else 0,
            "avg_context_length": round(
                sum(len(r.supporting_context or '') for r in recommendations) / len(recommendations), 1
            ) if recommendations else 0,
            "recs_with_context": sum(1 for r in recommendations if r.supporting_context),
            "recs_with_evidence_level": sum(1 for r in recommendations if r.evidence_level),
            "recs_with_applicability": sum(
                1 for r in recommendations 
                if r.applicability and (
                    r.applicability.population or 
                    r.applicability.conditions or 
                    r.applicability.thresholds
                )
            )
        },
        "result": result
    }
    
    # 保存文件
    output_file = DEBUG_OUTPUT_DIR / f"{guideline_name}_debug.json"
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(debug_data, f, ensure_ascii=False, indent=2)
    
    logger.info(f"Debug输出已保存: {output_file}")
    return output_file


def process_single_guideline(
    md_path: Path,
    normalizer: MDNormalizer,
    extractor: RecommendationExtractor,
    indexer: Optional[GuidelineIndexer],
    force: bool = False,
    save_debug: bool = False,
    debug_only: bool = False,
    db: Optional[Any] = None
) -> dict:
    """处理单个指南文件"""
    guideline_name = md_path.stem
    doc_name = md_path.name
    
    if not debug_only and not force and db:
        existing = db.query(GuidelineMetadata).filter(
            GuidelineMetadata.doc_name == doc_name
        ).first()
        if existing:
            logger.info(f"跳过已存在的指南: {doc_name} (id={existing.id}, rec_count={existing.rec_count})")
            return {
                "file": doc_name,
                "status": "skipped",
                "guideline_id": existing.id,
                "recommendations": existing.rec_count,
                "message": "已存在，跳过处理"
            }
    
    logger.info(f"处理文件: {md_path.name}")
    
    try:
        with open(md_path, 'r', encoding='utf-8') as f:
            md_content = f.read()
        
        logger.info(f"  - 文件大小: {len(md_content)} 字符")
        
        normalized_doc = normalizer.normalize(md_content, md_path.name)
        logger.info(f"  - 标准化: {len(normalized_doc.blocks)} 块")
        
        candidates = extractor._rule_based_recall(normalized_doc)
        logger.info(f"  - 规则召回: {len(candidates)} 候选")
        
        recommendations = extractor.extract(normalized_doc)
        logger.info(f"  - 抽取: {len(recommendations)} 条Recommendation")
        
        if recommendations:
            avg_rec_len = sum(len(r.rec_text) for r in recommendations) / len(recommendations)
            avg_ctx_len = sum(len(r.supporting_context or '') for r in recommendations) / len(recommendations)
            with_ctx = sum(1 for r in recommendations if r.supporting_context)
            logger.info(f"  - 平均rec_text长度: {avg_rec_len:.1f} 字符")
            logger.info(f"  - 平均supporting_context长度: {avg_ctx_len:.1f} 字符")
            logger.info(f"  - 有context的推荐: {with_ctx}/{len(recommendations)}")
        
        result = {
            "file": md_path.name,
            "status": "success",
            "blocks": len(normalized_doc.blocks),
            "candidates": len(candidates),
            "recommendations": len(recommendations),
            "guideline_id": None,
            "vector_count": 0
        }
        
        if not debug_only and indexer:
            doc_info = {
                "doc_name": md_path.name,
                "title": normalized_doc.title,
                "doc_type": "Guideline",
                "metadata": normalized_doc.metadata
            }
            
            index_result = indexer.index_guideline(
                doc_info, 
                recommendations,
                skip_existing=not force
            )
            logger.info(f"  - 入库完成: guideline_id={index_result.guideline_id}, "
                       f"rec_count={index_result.rec_count}, vector_count={index_result.vector_count}")
            
            result["guideline_id"] = index_result.guideline_id
            result["vector_count"] = index_result.vector_count
        
        if save_debug or debug_only:
            save_debug_output(
                guideline_name=guideline_name,
                md_path=md_path,
                normalized_doc=normalized_doc,
                candidates=candidates,
                recommendations=recommendations,
                result=result
            )
        
        return result
        
    except Exception as e:
        logger.error(f"  - 处理失败: {e}", exc_info=True)
        return {
            "file": md_path.name,
            "status": "failed",
            "error": str(e)
        }


def process_all_guidelines(
    input_dir: Path,
    model_name: str = DEFAULT_MODEL_NAME,
    use_llm: bool = True,
    with_vector: bool = False,
    force: bool = False,
    save_debug: bool = False,
    debug_only: bool = False,
    file_pattern: str = "**/markdown/*.md",
    max_files: int = None
) -> List[dict]:
    """处理目录下所有指南文件"""
    md_files = sorted(input_dir.glob(file_pattern))
    logger.info(f"找到 {len(md_files)} 个MD文件")
    
    if max_files and max_files > 0:
        md_files = md_files[:max_files]
        logger.info(f"测试模式: 仅处理前 {max_files} 个文件")
    
    if not md_files:
        logger.warning(f"目录 {input_dir} 下没有找到MD文件")
        return []
    
    db = None if debug_only else SessionLocal()
    vector_store = get_vector_store() if (with_vector and not debug_only) else None
    normalizer = MDNormalizer()
    extractor = RecommendationExtractor(
        model_name=model_name,
        config={'use_llm': use_llm, 'enable_dynamic_batch': True, 'max_tokens': 8192}
    )
    indexer = None if debug_only else GuidelineIndexer(db, vector_store)
    
    results = []
    for idx, md_path in enumerate(md_files, 1):
        logger.info(f"\n{'='*60}\n进度: {idx}/{len(md_files)}")
        result = process_single_guideline(
            md_path, normalizer, extractor, indexer, 
            force=force, save_debug=save_debug, debug_only=debug_only, db=db
        )
        results.append(result)
    
    if db:
        db.close()
    
    return results


def print_summary(results: List[dict]):
    """打印处理摘要"""
    print("\n" + "=" * 60)
    print("处理摘要")
    print("=" * 60)
    
    success_count = len([r for r in results if r.get('status') == 'success'])
    skipped_count = len([r for r in results if r.get('status') == 'skipped'])
    failed_count = len([r for r in results if r.get('status') == 'failed'])
    total_recs = sum(r.get('recommendations', 0) for r in results)
    total_vectors = sum(r.get('vector_count', 0) for r in results)
    
    print(f"总文件数: {len(results)}")
    print(f"成功处理: {success_count}")
    print(f"跳过(已存在): {skipped_count}")
    print(f"失败: {failed_count}")
    print(f"总Recommendation数: {total_recs}")
    print(f"总向量化数: {total_vectors}")
    
    if skipped_count > 0:
        print(f"\n跳过文件列表 ({skipped_count}个):")
        for r in results:
            if r.get('status') == 'skipped':
                print(f"  - {r['file']}: id={r.get('guideline_id')}, rec_count={r.get('recommendations')}")
    
    if failed_count > 0:
        print("\n失败文件列表:")
        for r in results:
            if r.get('status') == 'failed':
                print(f"  - {r['file']}: {r.get('error', '未知错误')}")
    
    print("=" * 60)


def analyze_database_quality():
    """分析已入库的Recommendation数据质量"""
    import re
    from collections import Counter
    
    db = SessionLocal()
    try:
        recs = db.query(Recommendation).all()
        guidelines = db.query(GuidelineMetadata).all()
        
        print("\n" + "=" * 60)
        print("数据库质量分析报告")
        print("=" * 60)
        print(f"\n总指南数: {len(guidelines)}, 总Recommendation数: {len(recs)}")
        
        if not recs:
            print("数据库中没有Recommendation记录")
            return
        
        texts = [r.rec_text for r in recs]
        text_counter = Counter(texts)
        exact_duplicates = {t: c for t, c in text_counter.items() if c > 1}
        
        print(f"\n【重复检查】完全重复: {len(exact_duplicates)}")
        if exact_duplicates:
            for text, count in list(exact_duplicates.items())[:3]:
                print(f"    - 出现{count}次: {text[:60]}...")
        
        normalized_texts = [re.sub(r'[\s，。；：、]+', '', t) for t in texts]
        containment_count = 0
        short_texts = [(i, t) for i, t in enumerate(normalized_texts) if len(t) < 80]
        for i, short_t in short_texts:
            for j, long_t in enumerate(normalized_texts):
                if i != j and len(long_t) > len(short_t) and short_t in long_t:
                    containment_count += 1
                    break
        print(f"  存在包含关系: {containment_count}")
        
        print(f"\n【字段完整性】")
        total = len(recs)
        print(f"  无topic/为'其他': {sum(1 for r in recs if not r.topic or r.topic == '其他')} ({sum(1 for r in recs if not r.topic or r.topic == '其他')*100/total:.1f}%)")
        print(f"  无推荐强度: {sum(1 for r in recs if not r.strength)} ({sum(1 for r in recs if not r.strength)*100/total:.1f}%)")
        print(f"  无依据说明: {sum(1 for r in recs if not r.supporting_context)} ({sum(1 for r in recs if not r.supporting_context)*100/total:.1f}%)")
        
        lengths = [len(r.rec_text) for r in recs]
        print(f"\n【长度分布】平均: {sum(lengths)/len(lengths):.1f}, 最短: {min(lengths)}, 最长: {max(lengths)}")
        print(f"  过短(<20): {sum(1 for l in lengths if l < 20)}, 过长(>300): {sum(1 for l in lengths if l > 300)}")
        
        print(f"\n【话题分布】")
        for topic, count in Counter(r.topic for r in recs).most_common():
            print(f"  {topic}: {count} ({count*100/total:.1f}%)")
        
        vectorized = sum(1 for r in recs if r.vector_indexed == 1)
        print(f"\n【向量化】已向量化: {vectorized} ({vectorized*100/total:.1f}%), 未向量化: {total-vectorized}")
        print("=" * 60)
    finally:
        db.close()


def clean_duplicates(dry_run: bool = True):
    """清理数据库中的重复Recommendation（完全相同或被包含的短文本）"""
    import re
    from collections import defaultdict
    
    db = SessionLocal()
    try:
        recs = db.query(Recommendation).all()
        print(f"\n总Recommendation数: {len(recs)}")
        
        by_guideline = defaultdict(list)
        for r in recs:
            by_guideline[r.guideline_id].append(r)
        
        to_delete = []
        for guideline_id, guideline_recs in by_guideline.items():
            sorted_recs = sorted(guideline_recs, key=lambda r: len(r.rec_text), reverse=True)
            kept_texts = []
            
            for rec in sorted_recs:
                normalized = re.sub(r'[\s，。；：、""''【】（）\(\)]+', '', rec.rec_text)
                is_duplicate = False
                
                for kept in kept_texts:
                    if normalized == kept or normalized in kept:
                        is_duplicate = True
                        break
                    if len(normalized) > 40 and len(kept) > 40:
                        compare_len = min(len(normalized), len(kept)) - 10
                        if compare_len > 30 and normalized[:compare_len] == kept[:compare_len]:
                            is_duplicate = True
                            break
                
                if is_duplicate:
                    to_delete.append(rec)
                else:
                    kept_texts.append(normalized)
        
        print(f"将删除的重复记录: {len(to_delete)}")
        if to_delete:
            print("\n将删除示例（前10条）:")
            for rec in to_delete[:10]:
                print(f"  - ID:{rec.id} | {rec.rec_text[:50]}...")
        
        if not dry_run and to_delete:
            for rec in to_delete:
                db.delete(rec)
            db.commit()
            print(f"已删除 {len(to_delete)} 条")
        elif dry_run and to_delete:
            print("\n[DRY RUN] 使用 --clean-duplicates --no-dry-run 执行实际删除")
    finally:
        db.close()


def main():
    parser = argparse.ArgumentParser(
        description="处理医学指南MD文件并入库",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument(
        "--input-dir", "-i",
        type=str,
        default=DEFAULT_INPUT_DIR,
        help=f"指南MD文件目录（默认: {DEFAULT_INPUT_DIR}）"
    )
    
    parser.add_argument(
        "--file", "-f",
        type=str,
        default=None,
        help="处理单个文件（指定文件路径）"
    )
    
    parser.add_argument(
        "--model-name", "-m",
        type=str,
        default=DEFAULT_MODEL_NAME,
        help=f"LLM模型名称（默认: {DEFAULT_MODEL_NAME}）"
    )
    
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="不使用LLM，仅使用规则抽取"
    )
    
    parser.add_argument(
        "--with-vector",
        action="store_true",
        help="同时进行向量化入库"
    )
    
    parser.add_argument(
        "--force",
        action="store_true",
        help="强制重新处理已存在的指南"
    )
    
    parser.add_argument(
        "--create-tables",
        action="store_true",
        help="仅创建数据库表"
    )
    
    parser.add_argument(
        "--rebuild-tables",
        action="store_true",
        help="删除并重建数据库表（用于表结构变更后）"
    )
    
    parser.add_argument(
        "--debug",
        action="store_true",
        help="保存debug输出到JSON文件"
    )
    
    parser.add_argument(
        "--debug-only",
        action="store_true",
        help="仅debug模式（不写入数据库，快速验证抽取效果）"
    )
    
    parser.add_argument(
        "--test",
        action="store_true",
        help="测试模式（仅处理前3个文件）"
    )
    
    parser.add_argument(
        "--max-files", "-n",
        type=int,
        default=None,
        help="最大处理文件数（配合--test使用或自定义数量）"
    )
    
    parser.add_argument(
        "--analyze",
        action="store_true",
        help="分析数据库中已入库数据的质量"
    )
    
    parser.add_argument(
        "--clean-duplicates",
        action="store_true",
        help="清理数据库中的重复Recommendation"
    )
    
    parser.add_argument(
        "--no-dry-run",
        action="store_true",
        help="配合--clean-duplicates使用，实际执行删除操作"
    )
    
    args = parser.parse_args()
    
    if args.analyze:
        analyze_database_quality()
        return
    
    if args.clean_duplicates:
        clean_duplicates(dry_run=not args.no_dry_run)
        return
    
    if not args.debug_only:
        create_tables(drop_first=args.rebuild_tables)
    
    if args.create_tables or args.rebuild_tables:
        print("数据库表创建完成")
        return
    
    if args.force and not args.debug_only:
        logger.info("--force: 清空向量库和数据库...")
        clear_vector_collection("recommendation_Guideline")
        truncate_clinical_tables()
    
    if args.file:
        file_path = Path(args.file)
        if not file_path.exists():
            logger.error(f"文件不存在: {args.file}")
            sys.exit(1)
        
        db = None if args.debug_only else SessionLocal()
        vector_store = get_vector_store() if (args.with_vector and not args.debug_only) else None
        
        normalizer = MDNormalizer()
        extractor = RecommendationExtractor(
            model_name=args.model_name,
            config={
                'use_llm': not args.no_llm,
                'enable_dynamic_batch': True,
                'max_tokens': 8192
            }
        )
        indexer = None if args.debug_only else GuidelineIndexer(db, vector_store)
        
        result = process_single_guideline(
            file_path, normalizer, extractor, indexer, 
            force=args.force, save_debug=args.debug or args.debug_only,
            debug_only=args.debug_only, db=db
        )
        
        if db:
            db.close()
        print_summary([result])
        return
    
    input_dir = Path(args.input_dir)
    if not input_dir.exists():
        logger.error(f"目录不存在: {args.input_dir}")
        sys.exit(1)
    
    max_files = args.max_files
    if args.test and not max_files:
        max_files = 3
    
    results = process_all_guidelines(
        input_dir=input_dir,
        model_name=args.model_name,
        use_llm=not args.no_llm,
        with_vector=args.with_vector,
        force=args.force,
        save_debug=args.debug or args.debug_only,
        debug_only=args.debug_only,
        max_files=max_files
    )
    
    print_summary(results)


if __name__ == "__main__":
    main()

'''
nohup python scripts/clinical/process_guidelines.py --with-vector --debug > process_guidelines-0128-zqh.log 2>&1 &
3563712
'''