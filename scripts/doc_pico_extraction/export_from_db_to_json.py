"""
export_from_db_to_json.py
doc_extractions → 单一 JSON（大数组 + 全局 meta）
"""

import os
import sys
import json
import argparse
from collections import defaultdict
from datetime import datetime

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(THIS_DIR)
sys.path.insert(0, PROJECT_ROOT)

from app.db.base import SessionLocal
from app.models.rag_data import DocExtraction


def main():
    parser = argparse.ArgumentParser("导出 doc_extractions 为单一 JSON")
    parser.add_argument("--out-json", required=True, help="输出 JSON 文件路径")
    parser.add_argument(
        "--model-name",
        required=True,
        help="生成该批抽取结果的模型名称，例如 deepseek-chat",
    )
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    db = SessionLocal()

    grouped = defaultdict(list)

    for row in db.query(DocExtraction).all():
        grouped[row.abstract_hash].append(row)

    data = []

    for abstract_hash, rows in grouped.items():
        rows = sorted(rows, key=lambda r: r.extraction_index)

        data.append({
            "meta": {
                "abstract_hash": abstract_hash,
                "analysis_type": rows[0].analysis_type.value,
                "doi": rows[0].doi,
            },
            "abstract": rows[0].abstract_text,
            "result": [r.extraction_result for r in rows],
        })

    db.close()

    output = {
        "export_meta": {
            "source": "doc_extractions",
            "model_name": args.model_name,
            "exported_at": datetime.utcnow().isoformat() + "Z",
            "total_docs": len(data),
        },
        "data": data,
    }

    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(f"✅ 已导出 {len(data)} 条文献到 {args.out_json}")
    print(f"📌 抽取模型：{args.model_name}")


if __name__ == "__main__":
    main()

'''
python -m scripts.doc_pico_extraction.export_from_db_to_json \
  --out-json outputs/db_export/deepseek_doc_extractions.json \
  --model-name deepseek-chat
'''