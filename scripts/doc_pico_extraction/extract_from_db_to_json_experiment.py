"""
extract_from_db_to_json_experiment.py

ArticlesMetadata
  → 优先读取 doc_extractions
  → 否则调用 LLM 抽取
  → 统一输出 experiment.json / experiment.jsonl
"""

import os
import sys
import json
import time
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, Any
from datetime import datetime
from collections import defaultdict

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(THIS_DIR)
sys.path.insert(0, PROJECT_ROOT)

from app.db.base import SessionLocal
from app.models.rag_data import ArticlesMetadata, AnalysisType, DocExtraction
from app.utils.file_process.pico_process.document_extractor import DocumentExtractor

from scripts.utils.hash_utils import md5_hex
from scripts.utils.checkpoint import Checkpoint


# ---------- analysis_type 映射 ----------

def analysis_type_to_extractor_str(a):
    if a is None:
        return None
    if isinstance(a, AnalysisType):
        v = a.value
    else:
        v = str(a)

    if v in ("PICO", "PI-Co", "PCC"):
        return v

    vv = v.replace("_", "-")
    if vv == "PI-Co":
        return "PI-Co"

    return None


# ---------- IO utils ----------

def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)


def append_jsonl(path: str, obj: Dict[str, Any]):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def load_jsonl(path: str):
    if not os.path.exists(path):
        return []
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data


# ---------- DB read ----------

def load_existing_doc_extraction(db, art: ArticlesMetadata):
    if not art.abstract:
        return None

    abstract_hash = md5_hex(art.abstract)

    rows = (
        db.query(DocExtraction)
        .filter(
            DocExtraction.abstract_hash == abstract_hash,
            DocExtraction.analysis_type == art.analysis_type,
        )
        .order_by(DocExtraction.extraction_index.asc())
        .all()
    )

    if not rows:
        return None

    if len(rows) == 1:
        return rows[0].extraction_result

    return [r.extraction_result for r in rows]


# ---------- LLM call ----------

def extract_one(extractor, art, qps_sleep: float):
    at_str = analysis_type_to_extractor_str(art.analysis_type)
    if not at_str:
        raise ValueError(f"非法 analysis_type: {art.analysis_type}")

    res = extractor.extract_document(
        title=art.title or "",
        abstract=art.abstract or "",
        doi=art.doi or "",
        analysis_type=at_str,
        use_cache=False,
        db=None,
    )

    if qps_sleep > 0:
        time.sleep(qps_sleep)

    return res


# ---------- main ----------

def main():
    parser = argparse.ArgumentParser("实验抽取（DB → JSONL → JSON）")
    parser.add_argument("--model-config", required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--qps-sleep", type=float, default=0.2)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    ensure_dir(args.out_dir)
    ensure_dir(os.path.dirname(args.checkpoint))

    jsonl_path = os.path.join(args.out_dir, "experiment.jsonl")
    final_json_path = os.path.join(args.out_dir, "experiment.json")

    ckpt = Checkpoint(args.checkpoint)

    extractor = DocumentExtractor(
        model_config_path=args.model_config,
        default_model_name=args.model_name,
        use_db=False,
    )

    db = SessionLocal()

    stats = {
        "total_seen": 0,
        "submitted": 0,
        "ok": 0,
        "error": 0,
        "skipped": defaultdict(int),
    }

    q = db.query(ArticlesMetadata).order_by(ArticlesMetadata.id.asc())
    futures = {}

    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for art in q:
                stats["total_seen"] += 1

                if args.limit and stats["submitted"] >= args.limit:
                    break

                if not art.abstract or not art.abstract.strip():
                    stats["skipped"]["abstract_empty"] += 1
                    continue

                abstract_hash = md5_hex(art.abstract)

                # ---------- 优先 DB ----------
                existing = load_existing_doc_extraction(db, art)
                if existing is not None:
                    stats["ok"] += 1
                    stats["skipped"]["from_db"] += 1

                    append_jsonl(jsonl_path, {
                        "status": "ok",
                        "source": "db",
                        "meta": {
                            "article_id": art.id,
                            "doi": art.doi,
                            "analysis_type": art.analysis_type.value,
                            "abstract_hash": abstract_hash,
                            "model_name": "from_db",
                        },
                        "input": {
                            "title": art.title,
                            "abstract": art.abstract,
                        },
                        "result": existing,
                    })
                    continue

                # ---------- checkpoint ----------
                if ckpt.seen(abstract_hash):
                    stats["skipped"]["checkpoint_seen"] += 1
                    continue

                fut = pool.submit(extract_one, extractor, art, args.qps_sleep)
                futures[fut] = art
                stats["submitted"] += 1

            for fut in as_completed(futures):
                art = futures[fut]
                abstract_hash = md5_hex(art.abstract)

                try:
                    res = fut.result()
                    stats["ok"] += 1

                    append_jsonl(jsonl_path, {
                        "status": "ok",
                        "source": "llm",
                        "meta": {
                            "article_id": art.id,
                            "doi": art.doi,
                            "analysis_type": art.analysis_type.value,
                            "abstract_hash": abstract_hash,
                            "model_name": args.model_name,
                        },
                        "input": {
                            "title": art.title,
                            "abstract": art.abstract,
                        },
                        "result": res,
                    })

                    ckpt.mark(art.id, abstract_hash)

                except Exception as e:
                    stats["error"] += 1
                    append_jsonl(jsonl_path, {
                        "status": "error",
                        "article_id": art.id,
                        "analysis_type": str(art.analysis_type),
                        "error": str(e),
                    })

                ckpt.flush()

    finally:
        db.close()

    # ---------- 合并 JSON ----------

    records = load_jsonl(jsonl_path)
    ok_records = [r for r in records if r.get("status") == "ok"]
    error_records = [r for r in records if r.get("status") == "error"]

    final = {
        "experiment_meta": {
            "model_name": args.model_name,
            "generated_at": datetime.utcnow().isoformat() + "Z",
            "stats": {
                "total_seen": stats["total_seen"],
                "submitted": stats["submitted"],
                "ok": stats["ok"],
                "error": stats["error"],
                "skipped": dict(stats["skipped"]),
            },
        },
        "data": ok_records,
        "errors": error_records,
    }

    with open(final_json_path, "w", encoding="utf-8") as f:
        json.dump(final, f, ensure_ascii=False, indent=2)

    print("========== 实验完成 ==========")
    print(f"📄 结果文件：{final_json_path}")
    print(f"📊 统计信息：{final['experiment_meta']['stats']}")
    print(f"📌 JSONL 日志：{jsonl_path}")


if __name__ == "__main__":
    main()

'''
python -m scripts.doc_pico_extraction.extract_from_db_to_json_experiment \
  --model-config /home/zhengqianhe/rag/open-evidence-backend/app/utils/file_process/pico_process/model_config.json \
  --model-name deepseek-chat \
  --out-dir outputs/experiments/deepseek-chat \
  --checkpoint cache/experiments/deepseek-chat.ckpt \
  --workers 4

'''