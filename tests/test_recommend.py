"""
测试推荐接口的脚本
从JSON文件读取问题，通过HTTP请求访问/recommend端点，并保存结果
支持断点续传功能，支持多线程并发请求以加速。
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock
from typing import Dict, List, Optional, Tuple

import requests
from datetime import datetime

# 配置
BASE_URL = os.getenv("API_BASE_URL", "http://10.148.168.232:8082")
API_ENDPOINT = f"{BASE_URL}/api/v1/evidence/recommend"
_TESTS_DIR = Path(__file__).parent
_DATA_DIR = _TESTS_DIR / "data"
# 未指定 --question-file 时沿用原默认问题文件；结果与进度写入 tests/data/
DEFAULT_QUESTIONS_FILE = _TESTS_DIR / "test_retrieval" / "中国高血压临床实践指南_问题_DOI.json"
DEFAULT_RESULTS_FILE = _DATA_DIR / "test_recommend_results.json"
DEFAULT_PROGRESS_FILE = _DATA_DIR / "test_recommend_progress.json"
# 指定问题文件时，结果与进度写入 tests/data 下独立子目录
RUNS_SUBDIR = "test_recommend_runs"
TIMEOUT = 600  # HTTP 请求超时时间（秒）
DEFAULT_MAX_WORKERS = 8  # 默认并发线程数


def resolve_output_paths(question_file: Optional[Path]) -> Tuple[Path, Path, Path]:
    """
    解析问题文件、结果文件、进度文件路径。

    未传入 question_file 时：默认问题文件不变；结果与进度写入 tests/data/。
    传入时：在 tests/data/test_recommend_runs/<问题文件 stem>/ 下存放，互不干扰。
    """
    _DATA_DIR.mkdir(parents=True, exist_ok=True)
    if question_file is None:
        return DEFAULT_QUESTIONS_FILE, DEFAULT_RESULTS_FILE, DEFAULT_PROGRESS_FILE
    q = question_file.resolve()
    run_dir = _DATA_DIR / RUNS_SUBDIR / q.stem
    run_dir.mkdir(parents=True, exist_ok=True)
    return q, run_dir / "test_recommend_results.json", run_dir / "test_recommend_progress.json"


def get_question_key(question_id: str, question: str) -> str:
    """
    生成问题的唯一标识键

    Args:
        question_id: 问题ID
        question: 问题内容

    Returns:
        唯一标识键
    """
    return f"{question_id}|||{question}"


def normalize_questions(raw: List[Dict]) -> List[Dict]:
    """
    统一字段：支持 question_id 或 question_number 作为问题标识（与旧 JSON 兼容）。
    """
    out: List[Dict] = []
    for i, item in enumerate(raw):
        row = dict(item)
        if "question_id" not in row:
            row["question_id"] = str(row.get("question_number", i + 1))
        else:
            row["question_id"] = str(row["question_id"])
        out.append(row)
    return out


def load_questions(questions_file: Path) -> List[Dict]:
    """加载问题列表"""
    if not questions_file.exists():
        raise FileNotFoundError(f"问题文件不存在: {questions_file}")

    with open(questions_file, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return normalize_questions(raw)


def should_skip_for_empty_reference_numbers(question_data: Dict) -> bool:
    """
    仅当 JSON 中显式包含 reference_numbers 且为空时跳过（保持旧数据行为）。
    未包含该字段时（如 guideline_questions_only.json）不因此跳过。
    """
    if "reference_numbers" not in question_data:
        return False
    ref = question_data.get("reference_numbers") or []
    return len(ref) == 0


def load_progress(progress_file: Path) -> Dict:
    """加载进度信息"""
    if progress_file.exists():
        with open(progress_file, "r", encoding="utf-8") as f:
            progress = json.load(f)
            # 向后兼容：如果存在旧的 processed_question_ids，转换为新的格式
            if "processed_question_ids" in progress and "processed_question_keys" not in progress:
                # 旧格式，清空已处理列表（因为无法从question_id重建完整键）
                progress["processed_question_keys"] = []
                print("警告: 检测到旧格式的进度文件，已处理列表已清空（需要重新处理）")
            return progress
    return {
        "processed_question_keys": [],
        "last_processed_index": -1,
        "start_time": None,
        "last_update_time": None
    }


def save_progress(progress_file: Path, progress: Dict):
    """保存进度信息"""
    progress["last_update_time"] = datetime.now().isoformat()
    with open(progress_file, "w", encoding="utf-8") as f:
        json.dump(progress, f, ensure_ascii=False, indent=2)


def load_results(results_file: Path) -> List[Dict]:
    """加载已有结果"""
    if results_file.exists():
        with open(results_file, "r", encoding="utf-8") as f:
            return json.load(f)
    return []


def save_results(results_file: Path, results: List[Dict]):
    """保存结果"""
    with open(results_file, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)


def _snippet(text: Optional[str], limit: int = 2500) -> str:
    """截断长文本，便于写入错误信息。"""
    if not text:
        return ""
    t = text.strip()
    if len(t) <= limit:
        return t
    return t[:limit] + f"…(共 {len(text)} 字符，已截断)"


def _format_http_error_response(response: requests.Response) -> str:
    """非 2xx 时组装可读错误说明。"""
    body = _snippet(response.text or "", 2500)
    ct = response.headers.get("Content-Type", "")
    cl = response.headers.get("Content-Length", "")
    final_url = getattr(response, "url", "") or API_ENDPOINT
    parts = [
        f"HTTP {response.status_code} {response.reason}",
        f"url={final_url}",
        f"Content-Type={ct!r}",
    ]
    if cl:
        parts.append(f"Content-Length={cl}")
    if body:
        parts.append(f"body={body!r}")
    else:
        parts.append("body=(空)")
    return " | ".join(parts)


def _format_request_exception(exc: BaseException, *, prefix: str = "") -> str:
    """连接失败、TLS、代理等：带上异常类型与可能的响应体。"""
    name = type(exc).__name__
    base = f"{prefix}{name}: {exc}"
    resp = getattr(exc, "response", None)
    if resp is not None:
        try:
            body = _snippet(getattr(resp, "text", None) or "", 1500)
            extra = f" | 附带响应 HTTP {resp.status_code} {getattr(resp, 'reason', '')} body={body!r}"
        except Exception:
            extra = ""
        return base + extra
    return base


def call_recommend_api(query: str, model_name: str = "openai/gpt-4.1") -> Tuple[bool, str, Optional[str]]:
    """
    调用推荐API

    Args:
        query: 查询问题
        model_name: 模型名称

    Returns:
        (是否成功, 响应内容, 错误信息)
    """
    response: Optional[requests.Response] = None
    try:
        payload = {
            "query": query,
            "model_name": model_name,
        }

        response = requests.post(
            API_ENDPOINT,
            json=payload,
            stream=True,
            timeout=TIMEOUT,
            headers={"Accept": "text/event-stream"},
        )

        if response.status_code != 200:
            return False, "", _format_http_error_response(response)

        # 读取流式响应（SSE格式）
        full_response = ""
        try:
            for line in response.iter_lines(decode_unicode=True):
                if line:
                    if line.startswith("data: "):
                        data_str = line[6:]
                        if data_str.strip():
                            full_response += data_str
                    elif line.strip() and not line.startswith(":"):
                        full_response += line + "\n"
        except requests.exceptions.Timeout as e:
            return (
                False,
                full_response,
                "流式读取超时 | "
                f"已收集 {len(full_response)} 字符 | "
                + _format_request_exception(e),
            )
        except requests.exceptions.RequestException as e:
            return (
                False,
                full_response,
                "流式读取中断 | "
                f"已收集 {len(full_response)} 字符 | "
                + _format_request_exception(e),
            )

        if not full_response.strip():
            final_url = getattr(response, "url", "") or API_ENDPOINT
            ct = response.headers.get("Content-Type", "")
            return (
                False,
                "",
                f"HTTP 200 但无有效响应体（无 SSE data 内容或为空）| url={final_url} | Content-Type={ct!r}",
            )

        return True, full_response, None

    except requests.exceptions.Timeout as e:
        return False, "", f"连接或首包超时（{TIMEOUT}秒）| " + _format_request_exception(e)
    except requests.exceptions.RequestException as e:
        return False, "", "请求未正常完成 | " + _format_request_exception(e)
    except Exception as e:
        return False, "", f"未知错误: {type(e).__name__}: {e}"
    finally:
        if response is not None:
            response.close()


def process_one_question(
    index: int, question_data: Dict, total: int
) -> Tuple[int, str, str, str, bool, str, Optional[str], float]:
    """
    单个问题的处理逻辑（供线程池调用）。

    Returns:
        (index, question_id, question, question_key, success, response_content, error_msg, elapsed_time)
    """
    question_id = question_data.get("question_id", str(index + 1))
    question = question_data.get("question", "")
    question_key = get_question_key(question_id, question)
    start_time = time.time()
    success, response_content, error_msg = call_recommend_api(question)
    elapsed_time = time.time() - start_time
    return (index, question_id, question, question_key, success, response_content, error_msg, elapsed_time)


def main(
    questions_file: Path,
    results_file: Path,
    progress_file: Path,
    max_workers: int = DEFAULT_MAX_WORKERS,
):
    """主函数（多线程并发版本）"""
    print(f"开始测试推荐接口（并发线程数: {max_workers}）")
    print(f"API端点: {API_ENDPOINT}")
    print(f"问题文件: {questions_file}")
    print(f"结果文件: {results_file}")
    print(f"进度文件: {progress_file}")
    print("-" * 80)

    # 加载数据
    try:
        questions = load_questions(questions_file)
        print(f"共加载 {len(questions)} 个问题")
    except Exception as e:
        print(f"加载问题文件失败: {e}")
        sys.exit(1)

    # 加载进度和结果
    progress = load_progress(progress_file)
    results = load_results(results_file)

    # 创建结果字典，方便查找（使用question_id+question作为唯一键）
    results_dict: Dict[str, Dict] = {}
    for r in results:
        key = get_question_key(r["question_id"], r["question"])
        results_dict[key] = r

    # 从进度文件中获取已处理的问题键集合（用于快速查找）
    processed_keys = set(progress.get("processed_question_keys", []))
    for r in results:
        key = get_question_key(r["question_id"], r["question"])
        processed_keys.add(key)

    total = len(questions)

    # 构建待处理列表：(index, question_data)，并统计跳过数量
    to_process: List[Tuple[int, Dict]] = []
    skipped_no_ref_count = 0
    skipped_count = 0
    for i, question_data in enumerate(questions):
        question_id = question_data.get("question_id", str(i + 1))
        question = question_data.get("question", "")
        if should_skip_for_empty_reference_numbers(question_data):
            skipped_no_ref_count += 1
            continue
        question_key = get_question_key(question_id, question)
        if question_key in processed_keys or question_key in results_dict:
            skipped_count += 1
            continue
        to_process.append((i, question_data))

    processed_count = len(processed_keys)
    if processed_count > 0:
        print(f"检测到进度文件，已处理 {processed_count} 个问题，剩余 {len(to_process)} 个待处理...")
        if progress.get("start_time"):
            print(f"上次开始时间: {progress['start_time']}")
    else:
        progress["start_time"] = datetime.now().isoformat()
        save_progress(progress_file, progress)

    if not to_process:
        print("没有待处理的问题，退出。")
        print(f"已跳过（无reference_numbers）: {skipped_no_ref_count}, 已跳过（已处理）: {skipped_count}")
        return

    print(f"本次待处理: {len(to_process)} 个问题，使用 {max_workers} 个线程并发")
    print("-" * 80)

    lock = Lock()
    success_count = 0
    error_count = 0
    completed_count = 0

    try:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_task = {
                executor.submit(
                    process_one_question,
                    i,
                    question_data,
                    total,
                ): (i, question_data)
                for i, question_data in to_process
            }

            for future in as_completed(future_to_task):
                i, question_data = future_to_task[future]
                try:
                    (
                        _idx,
                        question_id,
                        question,
                        question_key,
                        success,
                        response_content,
                        error_msg,
                        elapsed_time,
                    ) = future.result()
                except Exception as e:
                    with lock:
                        error_count += 1
                        completed_count += 1
                    print(f"[{completed_count}/{len(to_process)}] 问题 {question_id} 异常: {e}")
                    continue

                result = {
                    "question_id": question_id,
                    "question": question,
                    "response": response_content,
                    "success": success,
                    "error_message": error_msg if not success else None,
                    "response_length": len(response_content),
                    "elapsed_time": round(elapsed_time, 2),
                    "timestamp": datetime.now().isoformat(),
                }

                with lock:
                    results.append(result)
                    results_dict[question_key] = result
                    processed_keys.add(question_key)
                    progress["processed_question_keys"] = list(processed_keys)
                    save_results(results_file, results)
                    save_progress(progress_file, progress)
                    completed_count += 1
                    if success:
                        success_count += 1
                    else:
                        error_count += 1

                status = "✓ 成功" if success else "✗ 失败"
                print(
                    f"[{completed_count}/{len(to_process)}] 问题 {question_id} {status} (耗时: {elapsed_time:.2f}秒)"
                )
                if not success:
                    if error_msg:
                        detail = error_msg if len(error_msg) <= 3000 else error_msg[:3000] + "…"
                        print(f"    失败原因: {detail}")
                    else:
                        print("    失败原因: （未返回错误信息）")

    except KeyboardInterrupt:
        print("\n\n用户中断，正在保存进度...")
        with lock:
            save_results(results_file, results)
            progress["processed_question_keys"] = list(processed_keys)
            save_progress(progress_file, progress)
        print("进度已保存")
        sys.exit(0)
    except Exception as e:
        print(f"\n\n发生错误: {e}")
        with lock:
            save_results(results_file, results)
            progress["processed_question_keys"] = list(processed_keys)
            save_progress(progress_file, progress)
        print("进度已保存")
        raise

    # 完成统计
    print("\n" + "=" * 80)
    print("测试完成！")
    print(f"总问题数: {total}")
    print(f"成功: {success_count}")
    print(f"失败: {error_count}")
    print(f"已跳过（已处理）: {skipped_count}")
    print(f"已跳过（无reference_numbers）: {skipped_no_ref_count}")
    print(f"已处理总数: {len(processed_keys)}")
    print(f"结果已保存到: {results_file}")
    print(f"进度已保存到: {progress_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="测试推荐接口（支持多线程并发）")
    parser.add_argument(
        "--question-file",
        "-q",
        type=Path,
        default=None,
        help="问题 JSON 路径；省略则使用默认检索问题文件，结果写入 tests/data/test_recommend_results.json",
    )
    parser.add_argument(
        "--workers",
        "-w",
        type=int,
        default=DEFAULT_MAX_WORKERS,
        help=f"并发线程数（默认: {DEFAULT_MAX_WORKERS}）",
    )
    args = parser.parse_args()
    q_path, r_path, p_path = resolve_output_paths(args.question_file)
    main(q_path, r_path, p_path, max_workers=args.workers)

