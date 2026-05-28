"""
import_from_json_to_db.py

支持两种输入：
1) experiment.json（实验生成）
2) export_from_db_to_json 生成的导出 JSON

JSON → doc_extractions
"""

import os
import sys
import json
import argparse

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(THIS_DIR)
sys.path.insert(0, PROJECT_ROOT)

from app.db.base import SessionLocal
from app.models.rag_data import DocExtraction, AnalysisType


def main():
    parser = argparse.ArgumentParser("JSON 回写 doc_extractions")
    parser.add_argument(
        "--json",
        required=True,
        help="experiment.json 或导出的 doc_extractions JSON",
    )
    parser.add_argument("--force", action="store_true", help="添加后强制先清空再追加，否则仅追加")
    args = parser.parse_args()

    with open(args.json, "r", encoding="utf-8") as f:
        payload = json.load(f)

    if "data" not in payload:
        raise ValueError("非法 JSON：缺少 data 字段")

    records = payload["data"]

    db = SessionLocal()

    inserted_rows = 0
    deleted_rows = 0
    skipped_rows = 0

    for rec in records:
        is_experiment = "status" in rec

        # ---------- 实验 JSON ----------
        if is_experiment:
            if rec.get("status") != "ok":
                skipped_rows += 1
                continue

            meta = rec["meta"]
            abstract_text = rec["input"]["abstract"]

        # ---------- 导出 JSON ----------
        else:
            meta = rec["meta"]
            abstract_text = rec["abstract"]

        at_enum = AnalysisType(meta["analysis_type"])
        abstract_hash = meta["abstract_hash"]
        doi = meta.get("doi")

        results = rec["result"]
        if not isinstance(results, list):
            results = [results]

        if args.force:
            deleted = db.query(DocExtraction).filter(
                DocExtraction.abstract_hash == abstract_hash,
                DocExtraction.analysis_type == at_enum,
            ).delete()
            deleted_rows += deleted

        for idx, r in enumerate(results):
            row = DocExtraction(
                abstract_hash=abstract_hash,
                abstract_text=abstract_text,
                doi=doi,
                analysis_type=at_enum,
                extraction_index=idx,
                extraction_result=r,
            )
            db.add(row)
            inserted_rows += 1

    db.commit()
    db.close()

    # ---------- 明确日志 ----------
    print("========== 导入完成 ==========")
    print(f"📥 输入文件：{args.json}")
    print(f"🗑 删除旧行数：{deleted_rows}")
    print(f"✅ 新写入行数：{inserted_rows}")
    if skipped_rows > 0:
        print(f"⚠️ 跳过记录数（非 ok 实验项）：{skipped_rows}")

    if inserted_rows == 0:
        print("❗ 警告：本次未写入任何 doc_extractions 行")


if __name__ == "__main__":
    main()

'''
python -m scripts.doc_pico_extraction.import_from_json_to_db \
  --json outputs/db_export/deepseek_doc_extractions.json \
  --force
'''