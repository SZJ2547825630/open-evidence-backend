import os
import json
import datetime
from typing import List, Dict, Set
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker
import chromadb
from chromadb.config import Settings
from urllib.parse import urlparse

# ================= 配置部分 =================
DB_URL = "mysql+pymysql://root:open_evidence_1234@localhost:23306/open-evidence"
CHROMA_HOST = "localhost"
CHROMA_PORT = 28000
OUTPUT_FILE = "db_alignment_report.json"

# ================= 数据库连接 =================
try:
    engine = create_engine(DB_URL)
    SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    print("✅ MySQL 连接成功")
except Exception as e:
    print(f"❌ MySQL 连接失败: {e}")
    exit(1)

# ================= ChromaDB 连接 =================
try:
    chroma_client = chromadb.HttpClient(host=CHROMA_HOST, port=CHROMA_PORT)
    print(f"✅ ChromaDB 连接成功 ({CHROMA_HOST}:{CHROMA_PORT})")
except Exception as e:
    print(f"❌ ChromaDB 连接失败: {e}")
    exit(1)

def get_all_chroma_ids(collection_name: str) -> Set[str]:
    """获取 ChromaDB 指定集合中的所有 ID"""
    try:
        col = chroma_client.get_collection(collection_name)
        # 获取所有 ID，默认 get() 会返回所有数据，这里只取 ids
        # 注意：如果数据量达到百万级，这里需要分页获取 (offset/limit)
        results = col.get(include=[]) 
        return set(results['ids'])
    except Exception as e:
        print(f"⚠️ 无法获取集合 {collection_name}: {e}")
        return set()

def get_mysql_chunk_ids(session, collection_name: str) -> Set[str]:
    """获取 MySQL 中指定集合名称对应的所有 vector_chunk_id"""
    query = text("""
        SELECT vcc.vector_chunk_id 
        FROM vector_collection_chunks vcc
        JOIN vector_collections vc ON vcc.collection_id = vc.collection_id
        WHERE vc.collection_name = :col_name
    """)
    result = session.execute(query, {"col_name": collection_name})
    return set(row[0] for row in result)

def check_doi_coverage(session, collection_mapping: Dict[str, List[str]]):
    """
    检查 articles_metadata 中的 DOI 是否在向量库中有对应的块
    collection_mapping: {"PICO": ["doc_PICO", "evidence_PICO"], ...}
    """
    coverage_report = {}
    
    # 获取所有分析类型
    analysis_types = ["PICO", "PI-Co", "PCC"]
    
    for a_type in analysis_types:
        # 获取该类型下所有的 DOI
        query = text("SELECT doi FROM articles_metadata WHERE analysis_type = :a_type")
        dois = [row[0] for row in session.execute(query, {"a_type": a_type})]
        
        if not dois:
            continue
            
        coverage_report[a_type] = {
            "total_metadata_dois": len(dois),
            "missing_in_vector_store": []
        }
        
        # 确定需要检查的向量集合名称
        target_cols = []
        if a_type == "PICO":
            target_cols = ["doc_PICO", "evidence_PICO"]
        elif a_type == "PI-Co":
            target_cols = ["doc_PI-Co", "evidence_PI-Co"]
        # PCC 等其他类型逻辑类推...
        
        if not target_cols:
            continue

        # 检查每个 DOI 是否在 vector_collection_chunks 中存在记录
        # 这里只要在任一相关集合中找到记录即可
        for doi in dois:
            chunk_exists = False
            check_query = text("""
                SELECT 1 FROM vector_collection_chunks vcc
                JOIN vector_collections vc ON vcc.collection_id = vc.collection_id
                WHERE vcc.doi = :doi AND vc.collection_name IN :cols
                LIMIT 1
            """)
            res = session.execute(check_query, {"doi": doi, "cols": tuple(target_cols)})
            if res.fetchone():
                chunk_exists = True
            
            if not chunk_exists:
                coverage_report[a_type]["missing_in_vector_store"].append(doi)
                
    return coverage_report

def main():
    session = SessionLocal()
    report = {
        "timestamp": datetime.datetime.now().isoformat(),
        "summary": {},
        "details": {},
        "metadata_coverage": {}
    }

    print("\n🔍 开始执行数据对齐检查...")

    # 1. 获取 ChromaDB 中实际存在的集合列表
    chroma_collections_objs = chroma_client.list_collections()
    chroma_col_names = [c.name for c in chroma_collections_objs]
    print(f"📦 ChromaDB 发现集合: {chroma_col_names}")

    # 2. 针对每个集合进行 ID 对齐检查
    total_mismatches = 0
    
    for col_name in chroma_col_names:
        print(f"   👉 检查集合: {col_name} ...")
        
        chroma_ids = get_all_chroma_ids(col_name)
        mysql_ids = get_mysql_chunk_ids(session, col_name)
        
        # 计算差集
        in_chroma_not_in_mysql = list(chroma_ids - mysql_ids)
        in_mysql_not_in_chroma = list(mysql_ids - chroma_ids)
        
        is_aligned = len(in_chroma_not_in_mysql) == 0 and len(in_mysql_not_in_chroma) == 0
        
        col_stats = {
            "status": "ALIGNED" if is_aligned else "MISMATCH",
            "count_chroma": len(chroma_ids),
            "count_mysql": len(mysql_ids),
            "missing_in_mysql_count": len(in_chroma_not_in_mysql),
            "missing_in_chroma_count": len(in_mysql_not_in_chroma),
            # 详细 ID 列表
            "details": {
                "ids_in_chroma_missing_in_mysql": in_chroma_not_in_mysql,
                "ids_in_mysql_missing_in_chroma": in_mysql_not_in_chroma
            }
        }
        
        report["details"][col_name] = col_stats
        
        if not is_aligned:
            total_mismatches += 1
            print(f"      ⚠️ 不对齐! Chroma多余: {len(in_chroma_not_in_mysql)}, MySQL多余: {len(in_mysql_not_in_chroma)}")
        else:
            print(f"      ✅ 对齐")

    # 3. 检查文献覆盖率 (从 Metadata -> Vector)
    print("   👉 检查文献 DOI 覆盖率...")
    # 定义简单的映射关系，依据你的指南文档
    collection_map = {
        "PICO": ["doc_type_doc_PICO", "doc_type_evidence_PICO"],
        "PI-Co": ["doc_type_doc_PI-Co", "doc_type_evidence_PI-Co"]
    }
    coverage_stats = check_doi_coverage(session, collection_map)
    report["metadata_coverage"] = coverage_stats

    # 4. 生成摘要
    report["summary"] = {
        "total_collections_checked": len(chroma_col_names),
        "collections_with_mismatches": total_mismatches,
        "database_url": DB_URL.split("@")[-1], # 隐藏密码
        "chroma_host": f"{CHROMA_HOST}:{CHROMA_PORT}"
    }

    # 5. 输出报告
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4, ensure_ascii=False)
    
    session.close()
    print(f"\n📄 检查完成。详细报告已保存至: {os.path.abspath(OUTPUT_FILE)}")
    
    # 打印简要结论
    if total_mismatches > 0:
        print("❌ 发现数据不对齐，请查看报告 JSON 文件中的 'details' 字段。")
    else:
        print("✅ 所有集合数据对齐一致。")

if __name__ == "__main__":
    main()