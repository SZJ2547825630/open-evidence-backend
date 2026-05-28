"""
验证推荐接口测试结果的脚本
检查结果文件的完整性、错误项和缺失项

路径规则与 tests/test_recommend.py 一致：默认可检查 tests/data/test_recommend_results.json；
指定 --question-file 时检查 tests/data/test_recommend_runs/<stem>/test_recommend_results.json。

自动化：
  --guideline-batches  与 run_recommend_guideline_batches.sh 使用相同两份问题文件依次校验；
  可多次 -q 指定多个问题文件，各自按 stem 推导结果路径。
  --delete-errors      检测后从结果 JSON 中删除 success 为 false 的记录，并同步同目录下
                       test_recommend_progress.json 中的 processed_question_keys，便于重跑。
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

_TESTS_DIR = Path(__file__).parent
_DATA_DIR = _TESTS_DIR / "data"
DEFAULT_QUESTIONS_FILE = _TESTS_DIR / "test_retrieval" / "中国高血压临床实践指南_问题_DOI.json"
DEFAULT_RESULTS_FILE = _DATA_DIR / "test_recommend_results.json"
RUNS_SUBDIR = "test_recommend_runs"

# 与 tests/run_recommend_guideline_batches.sh / test_recommend.py 中两份 guideline 输入一致
GUIDELINE_BATCH_QUESTION_FILES: Tuple[Path, ...] = (
    _DATA_DIR / "guideline_questions_only.json",
    _DATA_DIR / "guideline_sub_questions_only.json",
)


def resolve_check_paths(
    question_file: Optional[Path],
    results_file: Optional[Path],
) -> Tuple[Path, Path]:
    """
    解析用于校验的「问题文件」与「结果文件」路径（与 test_recommend.resolve_output_paths 对齐）。
    """
    _DATA_DIR.mkdir(parents=True, exist_ok=True)
    if results_file is not None:
        q = (
            question_file.resolve()
            if question_file is not None
            else DEFAULT_QUESTIONS_FILE
        )
        return q, results_file.resolve()
    if question_file is None:
        return DEFAULT_QUESTIONS_FILE, DEFAULT_RESULTS_FILE
    q = question_file.resolve()
    run_dir = _DATA_DIR / RUNS_SUBDIR / q.stem
    return q, run_dir / "test_recommend_results.json"


def get_question_key(question_id: str, question: str) -> str:
    """生成问题的唯一标识键（与 test_recommend.py 保持一致）"""
    return f"{question_id}|||{question}"


def normalize_questions(raw: List[Dict]) -> List[Dict]:
    """统一 question_id / question_number（与 test_recommend.py 一致）"""
    out: List[Dict] = []
    for i, item in enumerate(raw):
        row = dict(item)
        if "question_id" not in row:
            row["question_id"] = str(row.get("question_number", i + 1))
        else:
            row["question_id"] = str(row["question_id"])
        out.append(row)
    return out


def should_skip_for_empty_reference_numbers(question_data: Dict) -> bool:
    """与 test_recommend.py 一致：仅当显式含 reference_numbers 且为空时视为不参与跑批。"""
    if "reference_numbers" not in question_data:
        return False
    ref = question_data.get("reference_numbers") or []
    return len(ref) == 0


def load_questions(questions_file: Path) -> List[Dict]:
    """加载并规范化问题列表"""
    if not questions_file.exists():
        raise FileNotFoundError(f"问题文件不存在: {questions_file}")

    with open(questions_file, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return normalize_questions(raw)


def load_results(results_file: Path) -> List[Dict]:
    """加载测试结果"""
    if not results_file.exists():
        raise FileNotFoundError(f"结果文件不存在: {results_file}")

    with open(results_file, "r", encoding="utf-8") as f:
        return json.load(f)


def save_results(results_file: Path, results: List[Dict]) -> None:
    """写回结果文件（与 test_recommend.py 格式一致）"""
    results_file.parent.mkdir(parents=True, exist_ok=True)
    with open(results_file, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)


def sync_progress_after_delete_errors(
    results_path: Path, keys_to_remove: Set[str]
) -> bool:
    """
    从同目录 test_recommend_progress.json 的 processed_question_keys 中移除给定键。
    返回是否写入了进度文件。
    """
    progress_path = results_path.parent / "test_recommend_progress.json"
    if not progress_path.exists() or not keys_to_remove:
        return False
    with open(progress_path, "r", encoding="utf-8") as f:
        progress = json.load(f)
    keys = set(progress.get("processed_question_keys", []))
    before = len(keys)
    keys -= keys_to_remove
    if len(keys) == before:
        return False
    progress["processed_question_keys"] = list(keys)
    progress["last_update_time"] = datetime.now().isoformat()
    with open(progress_path, "w", encoding="utf-8") as f:
        json.dump(progress, f, ensure_ascii=False, indent=2)
    return True


def run_single_check(
    questions_path: Path, results_path: Path, *, delete_errors: bool = False
) -> None:
    """对一对问题/结果文件执行完整校验并打印报告。"""
    print("=" * 80)
    print("推荐接口测试结果验证")
    print("=" * 80)
    print(f"原始问题文件: {questions_path}")
    print(f"测试结果文件: {results_path}")
    print("-" * 80)

    try:
        questions = load_questions(questions_path)
        print(f"✓ 成功加载原始问题文件，共 {len(questions)} 个问题")
    except Exception as e:
        print(f"✗ 加载原始问题文件失败: {e}")
        sys.exit(1)

    try:
        results = load_results(results_path)
        print(f"✓ 成功加载测试结果文件，共 {len(results)} 条记录")
    except Exception as e:
        print(f"✗ 加载测试结果文件失败: {e}")
        sys.exit(1)

    print("-" * 80)

    # 1. 统计结果文件中的问题总数
    print("\n【1. 问题总数统计】")
    print(f"结果文件中的问题总数: {len(results)}")

    # 2. 检查是否有错误的项目
    print("\n【2. 错误项目检查】")
    error_items = []
    for result in results:
        if not result.get("success", False):
            error_items.append(result)

    if error_items:
        print(f"✗ 发现 {len(error_items)} 个错误项目:")
        for item in error_items:
            question_id = item.get("question_id", "未知")
            question = item.get("question", "未知")
            error_msg = item.get("error_message", "未知错误")
            print(f"  - 问题ID: {question_id}")
            print(f"    问题: {question[:80]}..." if len(question) > 80 else f"    问题: {question}")
            print(f"    错误信息: {error_msg}")
            print()
    else:
        print("✓ 未发现错误项目，所有项目均成功处理")

    if delete_errors and error_items:
        keys_to_remove = {
            get_question_key(str(r.get("question_id", "")), r.get("question", ""))
            for r in error_items
        }
        filtered = [r for r in results if r.get("success", False)]
        removed = len(results) - len(filtered)
        save_results(results_path, filtered)
        progress_updated = sync_progress_after_delete_errors(results_path, keys_to_remove)
        results = filtered
        error_items = []
        print()
        print(
            f"【已删除失败记录】共移除 {removed} 条（success=false），已写回: {results_path}"
        )
        if progress_updated:
            print(
                f"  已同步进度文件，已从 processed_question_keys 移除对应 {len(keys_to_remove)} 个键。"
            )
        else:
            print(
                "  未找到可更新的 test_recommend_progress.json，或键集无变化（进度未改写）。"
            )

    # 3. 检查原文件中哪些项目没有纳入
    print("\n【3. 缺失项目检查】")

    original_keys: Set[str] = set()
    original_questions_dict: Dict[str, Dict] = {}

    for q in questions:
        question_id = q.get("question_id", "")
        question = q.get("question", "")

        if should_skip_for_empty_reference_numbers(q):
            continue
        key = get_question_key(question_id, question)
        original_keys.add(key)
        original_questions_dict[key] = q

    print(f"原始问题文件中应跑批的问题数: {len(original_keys)}")

    result_keys: Set[str] = set()
    for r in results:
        question_id = r.get("question_id", "")
        question = r.get("question", "")
        key = get_question_key(question_id, question)
        result_keys.add(key)

    print(f"结果文件中的问题数: {len(result_keys)}")

    missing_keys = original_keys - result_keys
    missing_count = len(missing_keys)

    if missing_keys:
        print(f"\n✗ 发现 {missing_count} 个缺失的问题:")
        print("-" * 80)
        for i, key in enumerate(sorted(missing_keys, key=lambda k: int(k.split("|||")[0]) if k.split("|||")[0].isdigit() else 999999), 1):
            question_id, question = key.split("|||", 1)
            q_data = original_questions_dict[key]
            reference_numbers = q_data.get("reference_numbers", [])
            print(f"{i}. 问题ID: {question_id}")
            print(f"   问题: {question}")
            print(f"   reference_numbers: {reference_numbers}")
            print()
    else:
        print("\n✓ 所有问题均已纳入结果文件，无缺失")

    extra_keys = result_keys - original_keys
    if extra_keys:
        print(f"\n⚠ 发现 {len(extra_keys)} 个结果文件中存在但原文件中不存在的问题:")
        for key in sorted(extra_keys, key=lambda k: int(k.split("|||")[0]) if k.split("|||")[0].isdigit() else 999999):
            question_id, question = key.split("|||", 1)
            print(f"  - 问题ID: {question_id}")
            print(f"    问题: {question[:80]}..." if len(question) > 80 else f"    问题: {question}")
            print()

    print("\n" + "=" * 80)
    print("【验证摘要】")
    print("=" * 80)
    print(f"原始问题总数（应跑批）: {len(original_keys)}")
    print(f"结果文件中的问题总数: {len(result_keys)}")
    print(f"成功处理的问题数: {len([r for r in results if r.get('success', False)])}")
    print(f"失败的问题数: {len(error_items)}")
    print(f"缺失的问题数: {missing_count}")
    if extra_keys:
        print(f"额外的问题数: {len(extra_keys)}")

    if len(original_keys) > 0:
        completion_rate = (len(result_keys) / len(original_keys)) * 100
        print(f"完成率: {completion_rate:.2f}%")

    print("=" * 80)


def _build_check_jobs(
    parser: argparse.ArgumentParser,
    args: argparse.Namespace,
) -> List[Tuple[Path, Path]]:
    """根据 CLI 解析出 (questions_path, results_path) 列表。"""
    if args.guideline_batches:
        if args.question_files:
            parser.error("--guideline-batches 不能与 --question-file 同时使用")
        if args.results_file is not None:
            parser.error("--guideline-batches 不能与 --results-file 同时使用（每份结果路径由问题文件 stem 自动推导）")
        return [resolve_check_paths(p, None) for p in GUIDELINE_BATCH_QUESTION_FILES]

    if args.question_files:
        qlist = args.question_files
        if len(qlist) > 1 and args.results_file is not None:
            parser.error("指定多个 --question-file 时不能使用 --results-file（请省略 -r，按各 stem 推导结果）")
        jobs: List[Tuple[Path, Path]] = []
        for q in qlist:
            rf = args.results_file if len(qlist) == 1 else None
            jobs.append(resolve_check_paths(q, rf))
        return jobs

    return [resolve_check_paths(None, args.results_file)]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="校验推荐接口跑批结果（路径与 test_recommend.py 一致）"
    )
    parser.add_argument(
        "--guideline-batches",
        action="store_true",
        help="依次校验与 run_recommend_guideline_batches.sh 相同的两份问题（tests/data/guideline_*）及对应结果目录",
    )
    parser.add_argument(
        "--question-file",
        "-q",
        type=Path,
        action="append",
        dest="question_files",
        metavar="PATH",
        help="问题 JSON，可重复指定；与 test_recommend --question-file 一致时结果对应 tests/data/test_recommend_runs/<stem>/",
    )
    parser.add_argument(
        "--results-file",
        "-r",
        type=Path,
        default=None,
        help="结果 JSON；仅在与单个 -q 联用或默认模式时使用；多份 -q 时不可使用",
    )
    parser.add_argument(
        "--delete-errors",
        action="store_true",
        help="检测后删除结果文件中 success 为 false 的记录，并尽量同步同目录进度文件以便重跑失败题",
    )
    args = parser.parse_args()

    jobs = _build_check_jobs(parser, args)

    for idx, (questions_path, results_path) in enumerate(jobs):
        if idx > 0:
            print("\n" + "#" * 80 + "\n")
        run_single_check(
            questions_path, results_path, delete_errors=args.delete_errors
        )


if __name__ == "__main__":
    main()
