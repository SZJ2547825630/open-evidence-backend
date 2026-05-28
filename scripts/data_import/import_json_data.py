import json
import sys
import os
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))

from sqlalchemy.orm import Session
from app.db.base import SessionLocal
from app.models.rag_data import ArticlesMetadata, DocExtraction, QueryExtraction

# 数据文件目录
DATA_DIR = Path(__file__).resolve().parents[2] / "data"

def load_json(filename):
    file_path = DATA_DIR / filename
    if not file_path.exists():
        print(f"❌ 文件未找到: {file_path}")
        return None
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)

def import_articles_metadata(db: Session):
    data = load_json("articles_metadata_1111_output.json")
    if not data: return

    print(f"🔄 开始导入文献元数据，共 {len(data)} 条...")
    count = 0
    skipped = 0
    
    # 获取已存在的 paper_index 集合，避免重复查询数据库
    existing_indices = {
        res[0] for res in db.query(ArticlesMetadata.paper_index).all()
    }

    for item in data:
        p_index = item.get("Paper_Index")
        
        # 1. 检查是否已存在
        if str(p_index) in existing_indices:
            print(f"❌ 文献元数据已存在: {p_index}")
            skipped += 1
            continue
            
        # 2. 处理 analysis_type 为空的情况
        a_type = item.get("analysis_type")
        if not a_type:
            # print(f"⚠️  警告: Paper {p_index} 缺少 analysis_type，已默认为 'PICO'")
            a_type = 'PICO'

        # 3. 构建对象
        article = ArticlesMetadata(
            paper_index=p_index,
            title=item.get("Title"),
            abstract=item.get("Abstract"),
            doi=item.get("Digital Object Identifier"), 
            doc_name=item.get("doc_name"),
            doc_type=item.get("doc_type"),
            analysis_type=a_type,  # 使用处理后的值
            published=item.get("Published"),
            authors=item.get("Authors"), 
            publication_types=item.get("Publication Types")
        )
        db.add(article)
        existing_indices.add(str(p_index)) # 更新本地缓存
        count += 1
        
        # 批量提交，防止内存溢出
        if count % 100 == 0:
            db.commit()
            print(f"   已处理 {count} 条 (跳过 {skipped} 条)...")

    db.commit()
    print(f"✅ 文献元数据导入完成: 新增 {count} 条，跳过 {skipped} 条重复数据。")

def import_doc_extractions(db: Session):
    data = load_json("doc_extractions.json")
    if not data: return
    
    items = data.get("querys", []) if isinstance(data, dict) else data
    print(f"🔄 开始导入文档抽取结果，共 {len(items)} 条摘要...")
    count = 0
    
    # 简单的去重检查
    
    for item in items:
        raw_idx = item.get("idx", "")
        abstract_hash = raw_idx.replace("abstract-", "")
        abstract_text = item.get("passage")
        
        analysis_types = ['PICO', 'PI-Co', 'PCC']
        
        for a_type in analysis_types:
            key_name = f"{a_type}_extraction"
            extractions = item.get(key_name)
            
            if extractions and isinstance(extractions, list):
                for idx, result in enumerate(extractions):
                    # 检查是否存在
                    exists = db.query(DocExtraction).filter_by(
                        abstract_hash=abstract_hash,
                        analysis_type=a_type,
                        extraction_index=idx
                    ).first()
                    
                    if exists: continue

                    doc_ex = DocExtraction(
                        abstract_hash=abstract_hash,
                        abstract_text=abstract_text,
                        doi=None, 
                        analysis_type=a_type,
                        extraction_index=idx,
                        extraction_result=result
                    )
                    db.add(doc_ex)
                    count += 1
    
    db.commit()
    print(f"✅ 文档抽取结果导入完成，新增 {count} 条记录。")

def import_query_extractions(db: Session):
    data = load_json("query_extractions.json")
    if not data: return
    
    items = data.get("querys", []) if isinstance(data, dict) else data
    print(f"🔄 开始导入查询抽取结果，源数据 {len(items)} 条...")
    count = 0

    for item in items:
        raw_idx = item.get("idx", "")
        query_hash = raw_idx.replace("query-", "")
        query_text = item.get("passage")
        types = ['PICO', 'PI-Co', 'PCC']
        
        for a_type in types:
            # Extraction
            ext_key = f"{a_type}_extraction"
            ext_data = item.get(ext_key)
            if ext_data:
                exists = db.query(QueryExtraction).filter_by(
                    query_hash=query_hash, analysis_type=a_type, result_type='extraction'
                ).first()
                if not exists:
                    q_ex = QueryExtraction(
                        query_hash=query_hash,
                        query_text=query_text,
                        analysis_type=a_type,
                        result_type='extraction',
                        extraction_result=ext_data
                    )
                    db.add(q_ex)
                    count += 1

            # Rewrite
            rw_key = f"{a_type}_rewrite"
            rw_data = item.get(rw_key)
            if rw_data and isinstance(rw_data, dict):
                expanded_text = rw_data.get("expanded_query")
                exists = db.query(QueryExtraction).filter_by(
                    query_hash=query_hash, analysis_type=a_type, result_type='rewrite'
                ).first()
                if not exists and expanded_text:
                    q_rw = QueryExtraction(
                        query_hash=query_hash,
                        query_text=query_text,
                        analysis_type=a_type,
                        result_type='rewrite',
                        rewrite_result=expanded_text
                    )
                    db.add(q_rw)
                    count += 1

    db.commit()
    print(f"✅ 查询抽取结果导入完成，新增 {count} 条记录。")

if __name__ == "__main__":
    db = SessionLocal()
    try:
        import_articles_metadata(db)
        import_doc_extractions(db)
        import_query_extractions(db)
    except Exception as e:
        print(f"❌ 发生错误: {e}")
        import traceback
        traceback.print_exc()
    finally:
        db.close()