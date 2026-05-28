"""
将指南问题对应 DOI 导入 GuidelineQuestion.normalized_dois。

默认读取:
tests/test_retrieval/中国高血压临床实践指南_问题_DOI.json
"""
import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# 确保项目根目录在 sys.path 中
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.db.base import SessionLocal  # noqa: E402
from app.models.guideline_question import GuidelineQuestion  # noqa: E402
from app.utils.doi import normalize_dois  # noqa: E402


def _safe_load_json(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"JSON 文件不存在: {path}")

    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError("JSON 顶层必须是数组")

    return data


def _build_lookup(json_rows: List[Dict[str, Any]]) -> Tuple[Dict[str, List[str]], Dict[str, List[str]]]:
    """
    构建两套映射：
    1) question 文本 -> normalized dois
    2) question_id -> normalized dois
    """
    by_question: Dict[str, List[str]] = {}
    by_question_id: Dict[str, List[str]] = {}

    for item in json_rows:
        question = str(item.get("question", "")).strip()
        question_id = str(item.get("question_id", "")).strip()
        dois = normalize_dois(item.get("dois", []) or [])

        if question:
            by_question[question] = dois
        if question_id:
            by_question_id[question_id] = dois

    return by_question, by_question_id


def _parse_existing_dois(value: Optional[str]) -> List[str]:
    if not value:
        return []
    try:
        parsed = json.loads(value)
        if isinstance(parsed, list):
            return normalize_dois(parsed)
    except Exception:
        return []
    return []


def run_import(json_path: Path, guideline_name: Optional[str], dry_run: bool) -> None:
    json_rows = _safe_load_json(json_path)
    by_question, by_question_id = _build_lookup(json_rows)

    db = SessionLocal()
    try:
        query = db.query(GuidelineQuestion)
        if guideline_name:
            query = query.filter(GuidelineQuestion.guideline_name == guideline_name)

        db_questions = query.order_by(GuidelineQuestion.id.asc()).all()
        if not db_questions:
            print("[WARN] 数据库中没有找到符合条件的 GuidelineQuestion 记录")
            return

        print(f"[INFO] JSON 记录数: {len(json_rows)}")
        print(f"[INFO] 待处理数据库问题数: {len(db_questions)}")
        print(f"[INFO] 匹配策略: question 文本精确匹配 -> question_id(对应 question_number) 回退匹配")
        print("-" * 100)

        matched = 0
        updated = 0
        unchanged = 0
        no_match = 0
        empty_dois = 0

        for row in db_questions:
            q_text = (row.question or "").strip()
            q_num = (row.question_number or "").strip()
            source = ""
            dois = by_question.get(q_text)
            if dois is not None:
                source = "question"
            else:
                dois = by_question_id.get(q_num)
                if dois is not None:
                    source = "question_id"

            if dois is None:
                no_match += 1
                print(f"[NO_MATCH] id={row.id} q_no={q_num} question={q_text[:60]}")
                continue

            matched += 1
            if not dois:
                empty_dois += 1
                print(f"[MATCH_EMPTY_DOIS] id={row.id} q_no={q_num} source={source}")
                continue

            existing = _parse_existing_dois(row.normalized_dois)
            if existing == dois:
                unchanged += 1
                print(f"[MATCH_UNCHANGED] id={row.id} q_no={q_num} source={source} doi_count={len(dois)}")
                continue

            row.normalized_dois = json.dumps(dois, ensure_ascii=False)
            updated += 1
            print(f"[MATCH_UPDATED] id={row.id} q_no={q_num} source={source} doi_count={len(dois)}")

        if dry_run:
            db.rollback()
            print("-" * 100)
            print("[INFO] dry-run 模式，已回滚，不会写入数据库")
        else:
            db.commit()
            print("-" * 100)
            print("[INFO] 导入完成并已提交")

        print(
            f"[SUMMARY] matched={matched}, updated={updated}, unchanged={unchanged}, "
            f"no_match={no_match}, empty_dois={empty_dois}"
        )
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="将 JSON 中问题 DOI 导入 GuidelineQuestion.normalized_dois")
    parser.add_argument(
        "--json",
        default="../tests/test_retrieval/中国高血压临床实践指南_问题_DOI.json",
        help="问题-DOI JSON 文件路径",
    )
    parser.add_argument(
        "--guideline",
        default=None,
        help="可选：仅处理指定指南名称",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="仅打印匹配情况，不写库",
    )
    args = parser.parse_args()

    run_import(
        json_path=Path(args.json),
        guideline_name=args.guideline,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
