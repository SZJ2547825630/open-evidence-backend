"""
指南预设问题导入脚本

功能：
1. 连接数据库并创建 guideline_question / guideline_sub_question 表
2. 读取 JSON 数据文件，写入数据库
3. 支持幂等执行：同一指南 + 问题编号不会重复插入

用法：
    python -m scripts.import_guideline_questions \
        --json data/guideline_subquestions_final_checked.json \
        --guideline "中国高血压临床实践指南"

    # 如需清空该指南的旧数据后重新导入，加 --replace
    python -m scripts.import_guideline_questions \
        --json data/guideline_subquestions_final_checked.json \
        --guideline "中国高血压临床实践指南" \
        --replace
"""
import argparse
import json
import sys
from pathlib import Path

# 确保项目根目录在 sys.path 中
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.db.base import Base, engine, SessionLocal
from app.models.guideline_question import GuidelineQuestion, GuidelineSubQuestion


def create_tables():
    """创建表（如果不存在）"""
    Base.metadata.create_all(bind=engine)
    print("[INFO] 数据库表已就绪")


def load_json(json_path: str) -> list:
    """加载 JSON 文件"""
    path = Path(json_path)
    if not path.exists():
        print(f"[ERROR] 文件不存在: {json_path}")
        sys.exit(1)
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    print(f"[INFO] 已加载 {len(data)} 条原问题记录 ({json_path})")
    return data


def import_data(json_data: list, guideline_name: str, replace: bool = False):
    """将 JSON 数据写入数据库"""
    db = SessionLocal()
    try:
        if replace:
            deleted = db.query(GuidelineQuestion).filter(
                GuidelineQuestion.guideline_name == guideline_name
            ).delete(synchronize_session="fetch")
            db.commit()
            print(f"[INFO] 已删除指南 [{guideline_name}] 的 {deleted} 条旧记录")

        inserted_questions = 0
        inserted_subs = 0
        skipped = 0

        for item in json_data:
            question_number = item["question_number"]
            question_text = item["question"]
            explanation = item.get("recommendation_explanation", "")
            recommendations = item.get("recommendations", [])

            existing = db.query(GuidelineQuestion).filter(
                GuidelineQuestion.guideline_name == guideline_name,
                GuidelineQuestion.question_number == question_number,
            ).first()

            if existing:
                skipped += 1
                continue

            gq = GuidelineQuestion(
                guideline_name=guideline_name,
                question_number=question_number,
                question=question_text,
                recommendation_explanation=explanation if explanation else None,
            )
            db.add(gq)
            db.flush()  # 获取 gq.id
            inserted_questions += 1

            for idx, rec in enumerate(recommendations):
                sub_q_text = rec.get("sub_question", "")
                if not sub_q_text:
                    sub_q_text = question_text

                gsq = GuidelineSubQuestion(
                    question_id=gq.id,
                    sort_order=idx,
                    sub_question=sub_q_text,
                    recommendation=rec.get("recommendation"),
                    recommendation_level=rec.get("level"),
                )
                db.add(gsq)
                inserted_subs += 1

        db.commit()
        print(f"[INFO] 导入完成:")
        print(f"  - 新增原问题: {inserted_questions}")
        print(f"  - 新增子问题: {inserted_subs}")
        if skipped:
            print(f"  - 跳过已存在: {skipped}")

    except Exception as e:
        db.rollback()
        print(f"[ERROR] 导入失败: {e}")
        raise
    finally:
        db.close()


def main():
    parser = argparse.ArgumentParser(description="导入指南预设问题到数据库")
    parser.add_argument(
        "--json",
        default="data/guideline_subquestions_final_checked.json",
        help="JSON 数据文件路径（默认: data/guideline_subquestions_final_checked.json）",
    )
    parser.add_argument(
        "--guideline",
        default="中国高血压临床实践指南",
        help="指南名称（默认: 中国高血压临床实践指南）",
    )
    parser.add_argument(
        "--replace",
        action="store_true",
        help="清空该指南的旧数据后重新导入",
    )
    args = parser.parse_args()

    print(f"[INFO] 指南名称: {args.guideline}")
    print(f"[INFO] 数据文件: {args.json}")
    print(f"[INFO] 替换模式: {'是' if args.replace else '否'}")
    print()

    create_tables()
    json_data = load_json(args.json)
    import_data(json_data, args.guideline, args.replace)


if __name__ == "__main__":
    main()
