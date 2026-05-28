import sys
import chromadb
from pathlib import Path
from sqlalchemy import text

# --- 路径修正 ---
sys.path.append(str(Path(__file__).resolve().parents[2]))

from sqlalchemy.orm import Session
from app.db.base import SessionLocal
from app.models.rag_data import VectorCollection, VectorCollectionChunk

# ChromaDB 连接配置
CHROMA_HOST = '10.146.58.232'
CHROMA_PORT = 28000

def get_chroma_client():
    print(f"🔌 连接 ChromaDB ({CHROMA_HOST}:{CHROMA_PORT})...")
    return chromadb.HttpClient(host=CHROMA_HOST, port=CHROMA_PORT)

def parse_vector_id(collection_name: str, vector_id: str):
    """
    解析 ID，兼容标准格式、脏数据格式以及 'None' DOI 格式。
    """
    # 1. 确定并去除前缀
    prefix = ""
    # 情况 A: 完全匹配 (如 doc_type_doc_PICO_)
    if vector_id.startswith(collection_name + "_"):
        prefix = collection_name + "_"
    # 情况 B: 去掉 doc_type_ 前缀 (如 PICO_ 对应集合 doc_type_PICO)
    elif collection_name.startswith("doc_type_"):
        short_name = collection_name.replace("doc_type_", "", 1)
        if vector_id.startswith(short_name + "_"):
            prefix = short_name + "_"
    
    if not prefix:
        return None, None, 0, 0

    content = vector_id[len(prefix):] # 获取去掉了前缀的核心内容

    # -----------------------------------------------
    # 策略 A: 标准格式 (Strict)
    # 期望: DOI_category_chunk_para (例如 evidence 集合通常是这种)
    # 同时也处理 DOI 为 "None" 的情况 (None_paragraph_0_0)
    # -----------------------------------------------
    try:
        parts = content.rsplit('_', 3)
        if len(parts) == 4:
            doi = parts[0]
            # 简单的验证: 
            # 1. 排除包含 'markdown' 的文件路径（这些通常切分错误，交给策略 B）
            # 2. 我们不再强制要求包含 '/'，因为 'None' 也是一种 DOI（虽然是脏数据）
            if "markdown" not in doi: 
                category = parts[1]
                # 尝试转换后两段为数字，如果成功，说明这极大概率是标准格式
                chunk_idx = int(parts[2])
                para_idx = int(parts[3])
                return doi, category, chunk_idx, para_idx
    except:
        pass # 解析失败，继续尝试下一个策略

    # -----------------------------------------------
    # 策略 B: 针对混乱 ID 的兜底 (Fallback)
    # 例子: 10.1001/jama.2010.884_10.1001_jama..._副本/markdown/..._0
    # 逻辑: DOI 通常在开头，直到遇到第一个 "_" 为止
    # -----------------------------------------------
    try:
        # 1. 提取 DOI: 找到第一个下划线，左边的就是 DOI
        split_index = content.find('_')
        if split_index != -1:
            possible_doi = content[:split_index]
            
            # 验证: 对于这种混乱格式，我们还是要求 DOI 像个样（包含 /）
            # 否则容易把 "None_paragraph..." 误判为这里，虽然这里也能处理，但最好由策略 A 处理
            if '/' in possible_doi:
                doi = possible_doi
                
                # 2. 提取 Chunk Index: 尝试取最后一个下划线后面的数字
                try:
                    last_underscore_index = content.rfind('_')
                    chunk_str = content[last_underscore_index + 1:]
                    chunk_idx = int(chunk_str)
                except ValueError:
                    chunk_idx = 0 
                
                return doi, "document_blob", chunk_idx, 0
    except:
        pass

    return None, None, 0, 0

def sync_collections(db: Session, client: chromadb.HttpClient):
    print("🔍 正在获取集合列表...")
    try:
        all_cols = client.list_collections()
    except Exception as e:
        print(f"❌ 无法列出集合，请检查服务连接: {e}")
        return

    if not all_cols:
        print("⚠️  ChromaDB 是空的，没有发现任何集合。")
        return

    print(f"✅ 发现 {len(all_cols)} 个集合。")

    for col_obj in all_cols:
        name = col_obj.name if hasattr(col_obj, 'name') else col_obj
        print(f"\n📦 处理集合: {name}")

        # 确定集合类型
        c_type = "自动同步集合"
        if "doc" in name and "evidence" not in name: c_type = "文档级索引"
        elif "evidence" in name: c_type = "证据级索引"
        elif name in ['PICO', 'PI-Co', 'PCC', 'doc_type_PICO', 'doc_type_PI-Co']: c_type = "全量索引"
        
        # A. 确保集合在 MySQL 中存在
        collection_obj = db.query(VectorCollection).filter_by(collection_name=name).first()
        if not collection_obj:
            collection_obj = VectorCollection(collection_name=name, collection_type=c_type)
            db.add(collection_obj)
            db.commit()
            print(f"   ➕ MySQL: 创建新集合记录 (ID: {collection_obj.collection_id})")

        # B. 从 Chroma 获取 ID
        try:
            chroma_col = client.get_collection(name)
            chroma_data = chroma_col.get(include=[]) 
            all_ids = chroma_data['ids']
            print(f"   🔢 Chroma: 包含 {len(all_ids)} 条向量")
        except Exception as e:
            print(f"   ❌ 读取集合数据失败: {e}")
            continue

        if not all_ids: continue

        # C. 增量检查
        existing_ids = {
            r[0] for r in db.query(VectorCollectionChunk.vector_chunk_id)
            .filter_by(collection_id=collection_obj.collection_id).all()
        }
        
        new_ids = [vid for vid in all_ids if vid not in existing_ids]
        
        if not new_ids:
            print("   ✅ 数据已是最新，无需同步。")
            continue
            
        print(f"   📥 同步中: 发现 {len(new_ids)} 条新数据...")

        # D. 批量插入
        batch = []
        BATCH_SIZE = 1000
        success_count = 0
        fail_parse_count = 0

        for vid in new_ids:
            doi, cat, c_idx, p_idx = parse_vector_id(name, vid)
            
            if not doi: 
                fail_parse_count += 1
                if fail_parse_count <= 3:
                    print(f"   ⚠️  [解析失败] {vid}")
                continue

            chunk = VectorCollectionChunk(
                collection_id=collection_obj.collection_id,
                vector_chunk_id=vid,
                doi=doi,
                chunk_category=cat,
            )
            batch.append(chunk)

            if len(batch) >= BATCH_SIZE:
                db.bulk_save_objects(batch)
                db.commit()
                success_count += len(batch)
                batch = []
                print(f"   ...已入库 {success_count} 条", end='\r')
        
        if batch:
            db.bulk_save_objects(batch)
            db.commit()
            success_count += len(batch)
        
        print(f"   ✅ 同步完成: 成功 {success_count} 条", end="")
        if fail_parse_count > 0:
            print(f", ⚠️  跳过 {fail_parse_count} 条 (仍无法解析)")
        else:
            print("")

def check_alignment(db: Session):
    print("\n🔍 检查对齐情况 (Chroma DOI vs Metadata DOI)...")
    sql = text("""
        SELECT COUNT(DISTINCT vcc.doi) 
        FROM vector_collection_chunks vcc
        LEFT JOIN articles_metadata am ON vcc.doi = am.doi
        WHERE am.id IS NULL
    """)
    result = db.execute(sql).scalar()
    
    if result > 0:
        print(f"⚠️  警告: 发现 {result} 个 DOI 存在于向量库但在元数据表中找不到。")
        print("   (这在初始化阶段可能是正常的，如果元数据 JSON 覆盖不全。)")
    else:
        print("✨ 数据完美对齐。")

if __name__ == "__main__":
    db = SessionLocal()
    client = get_chroma_client()
    try:
        sync_collections(db, client)
        check_alignment(db)
        print("\n🏁 同步逻辑执行完毕。请运行 check_report.py 查看最终对齐报告。")
    except Exception as e:
        print(f"❌ 发生全局错误: {e}")
    finally:
        db.close()