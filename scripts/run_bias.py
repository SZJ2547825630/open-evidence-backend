#!/usr/bin/env python3
"""
批量处理论文偏倚风险评估脚本

从 articles_metadata_updated_filtered.json 读取论文元数据，
对每篇论文调用 assess_single_evidence 进行偏倚风险评估，
并定期保存结果到 JSON 文件。

论文原文文件从 guideline_reference_classified 目录中读取，根据 doc_name 字段获取。

支持多线程并行处理以加速评估。

流程：
1. run_bias.py 获取偏倚结果
2. check_bias_data.py 检查偏倚结果，筛选出成功和失败的项目
3. generate_reasoning.py 为成功项目生成 reasoning 字段
4. check_and_clean_error_reasoning.py 检查并清理 reasoning 字段中的错误
5. bias_result_db.py 将偏倚结果保存到数据库
"""

import json
import sys
import argparse
from pathlib import Path
from typing import Dict, List, Any, Optional
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock
import time

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from app.models.evidence_entity import Paper, RCTRisk, StudyDesign
from app.services.evidence_bias_assessment import assess_single_evidence
from app.utils.logger import get_logger

logger = get_logger(__name__)

# 配置文件路径
SCRIPT_DIR = Path(__file__).parent
PROJECT_ROOT = SCRIPT_DIR.parent
METADATA_FILE = SCRIPT_DIR / "data" / "all_papers_metadata.json"
# doc_name 已包含从项目根目录起算的完整相对路径，因此 OUTPUT_DIR 指向项目根目录
OUTPUT_DIR = PROJECT_ROOT
RESULTS_FILE = SCRIPT_DIR / "data" / "bias_assessment_results.json"

# 每处理多少篇论文保存一次结果
SAVE_INTERVAL = 10

# 默认并行处理的线程数（可通过命令行参数覆盖）
DEFAULT_MAX_WORKERS = 4


def serialize_enum(obj):
    """将枚举类型转换为可序列化的值"""
    if isinstance(obj, (RCTRisk, StudyDesign)):
        return obj.value
    elif isinstance(obj, dict):
        return {k: serialize_enum(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [serialize_enum(item) for item in obj]
    return obj


def load_metadata() -> List[Dict[str, Any]]:
    """加载论文元数据"""
    try:
        with open(METADATA_FILE, 'r', encoding='utf-8') as f:
            metadata = json.load(f)
        logger.info(f"成功加载 {len(metadata)} 篇论文的元数据")
        return metadata
    except FileNotFoundError:
        logger.error(f"元数据文件不存在: {METADATA_FILE}")
        raise
    except json.JSONDecodeError as e:
        logger.error(f"解析元数据文件时发生错误: {e}")
        raise


def load_existing_results() -> Dict[str, Dict[str, Any]]:
    """加载已处理的结果，避免重复处理。使用 strip 后的 paper_id 作为 key，避免元数据 DOI 首尾空格导致重复处理。"""
    if not RESULTS_FILE.exists():
        return {}

    try:
        with open(RESULTS_FILE, 'r', encoding='utf-8') as f:
            results = json.load(f)
        logger.info(f"加载了 {len(results)} 条已处理的结果")
        out = {}
        for result in results:
            pid = result.get('paper_id')
            if pid is not None and str(pid).strip():
                out[str(pid).strip()] = result
        return out
    except Exception as e:
        logger.warning(f"加载已处理结果时发生错误: {e}，将从头开始处理")
        return {}


def save_results(results: List[Dict[str, Any]]):
    """保存结果到 JSON 文件"""
    try:
        # 序列化枚举类型
        serialized_results = serialize_enum(results)

        with open(RESULTS_FILE, 'w', encoding='utf-8') as f:
            json.dump(serialized_results, f, ensure_ascii=False, indent=2)
        logger.info(f"成功保存 {len(results)} 条结果到 {RESULTS_FILE}")
    except Exception as e:
        logger.error(f"保存结果时发生错误: {e}")
        raise


def read_markdown_file(doc_name: str) -> Optional[str]:
    """读取 markdown 文件内容"""
    # doc_name 是相对路径，需要加上 guideline_reference_classified 目录
    file_path = OUTPUT_DIR / doc_name

    if not file_path.exists():
        logger.warning(f"文件不存在: {file_path}")
        return None

    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        return content
    except Exception as e:
        logger.error(f"读取文件 {file_path} 时发生错误: {e}")
        return None


def process_paper(paper_metadata: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """
    处理单篇论文（线程安全版本，不依赖 existing_results）

    Args:
        paper_metadata: 论文元数据

    Returns:
        处理结果字典，包含 paper_id, title, bias_detail_result, error（如果有错误）
    """
    # 检查是否有 Digital Object Identifier，并统一 strip 避免与 existing_results 匹配失败
    paper_id = paper_metadata.get("Digital Object Identifier")
    paper_id = (paper_id or "").strip() or None
    if not paper_id:
        title = paper_metadata.get("Title", "Unknown Title")
        error_msg = "论文缺少 Digital Object Identifier"
        logger.warning(f"{error_msg}，跳过: {title}")
        return {
            'paper_id': None,
            'title': title,
            'bias_detail_result': None,
            'error': error_msg,
            'processed_at': datetime.now().isoformat()
        }

    title = paper_metadata.get("Title", "Unknown Title")
    if isinstance(title, dict):
        title = title.get('#text', '') or title.get('text', '') or str(title)
    doc_name = paper_metadata.get("doc_name")

    if not doc_name:
        error_msg = f"论文缺少 doc_name 字段"
        logger.warning(f"{error_msg} (ID: {paper_id})")
        return {
            'paper_id': paper_id,
            'title': title,
            'bias_detail_result': None,
            'error': error_msg,
            'processed_at': datetime.now().isoformat()
        }

    # 读取 markdown 文件
    paper_text = read_markdown_file(doc_name)
    if not paper_text:
        error_msg = f"无法读取论文的 markdown 文件: {doc_name}"
        logger.warning(f"{error_msg} (ID: {paper_id})")
        return {
            'paper_id': paper_id,
            'title': title,
            'bias_detail_result': None,
            'error': error_msg,
            'processed_at': datetime.now().isoformat()
        }

    # 创建 Paper 对象
    try:
        paper = Paper(paper_id=paper_id, paper_text=paper_text)
    except Exception as e:
        error_msg = f"创建 Paper 对象时发生错误: {str(e)}"
        logger.error(f"{error_msg} (ID: {paper_id})")
        return {
            'paper_id': paper_id,
            'title': title,
            'bias_detail_result': None,
            'error': error_msg,
            'processed_at': datetime.now().isoformat()
        }

    # 调用偏倚风险评估
    try:
        logger.info(f"开始评估论文: {paper_id} - {title[:50]}...")
        assessment_result = assess_single_evidence(paper)

        if not assessment_result.get('success'):
            error_msg = assessment_result.get('error_message', 'Unknown error')
            logger.error(f"论文 {paper_id} 评估失败: {error_msg}")
            return {
                'paper_id': paper_id,
                'title': title,
                'bias_detail_result': None,
                'error': error_msg,
                'processed_at': datetime.now().isoformat()
            }

        # 被排除的论文（如 Study Protocol）仍需写入数据库以便检索阶段过滤，
        # 但不参与 GRADE 分级和偏倚评估，GRADE 字段使用 N/A 占位。
        if assessment_result.get('is_excluded'):
            exclude_reason = assessment_result.get('exclude_reason', '已排除')
            paper_obj = assessment_result.get('paper')
            study_design_val = None
            if paper_obj and hasattr(paper_obj, 'study_design') and paper_obj.study_design:
                study_design_val = paper_obj.study_design.value if isinstance(paper_obj.study_design, StudyDesign) else str(paper_obj.study_design)
            logger.info(f"论文 {paper_id} 已排除 (类型: {study_design_val}, 原因: {exclude_reason})，将写入 DB 供检索过滤")
            return {
                'paper_id': paper_id,
                'title': title,
                'study_design': study_design_val,
                'grade_initial_level': 'N/A',
                'grade_final_level': 'N/A',
                'overall_risk': None,
                'is_excluded': True,
                'exclude_reason': exclude_reason,
                'bias_detail_result': None,
                'processed_at': datetime.now().isoformat()
            }

        # 提取评估结果
        paper_obj = assessment_result.get('paper')
        bias_detail_result = assessment_result.get('bias_detail_result')

        # 提取论文类型、等级等信息
        study_design = None
        grade_initial_level = None
        grade_final_level = None
        overall_risk = None

        if paper_obj:
            # 提取 study_design
            if hasattr(paper_obj, 'study_design') and paper_obj.study_design:
                if isinstance(paper_obj.study_design, StudyDesign):
                    study_design = paper_obj.study_design.value
                else:
                    study_design = str(paper_obj.study_design)

            # 提取 grade_initial_level
            if hasattr(paper_obj, 'grade_initial_level'):
                grade_initial_level = paper_obj.grade_initial_level

            # 提取 grade_final_level
            if hasattr(paper_obj, 'grade_final_level'):
                grade_final_level = paper_obj.grade_final_level

            # 提取 overall_risk
            if hasattr(paper_obj, 'overall_risk') and paper_obj.overall_risk:
                if isinstance(paper_obj.overall_risk, RCTRisk):
                    overall_risk = paper_obj.overall_risk.value
                else:
                    overall_risk = str(paper_obj.overall_risk)

        result = {
            'paper_id': paper_id,
            'title': title,
            'study_design': study_design,
            'grade_initial_level': grade_initial_level,
            'grade_final_level': grade_final_level,
            'overall_risk': overall_risk,
            'bias_detail_result': bias_detail_result,
            'processed_at': datetime.now().isoformat()
        }

        logger.info(f"论文 {paper_id} 评估完成 (类型: {study_design}, 初始等级: {grade_initial_level}, 最终等级: {grade_final_level})")
        return result

    except Exception as e:
        logger.error(f"评估论文 {paper_id} 时发生异常: {e}", exc_info=True)
        return {
            'paper_id': paper_id,
            'title': title,
            'bias_detail_result': None,
            'error': str(e),
            'processed_at': datetime.now().isoformat()
        }


def main(max_workers: int = DEFAULT_MAX_WORKERS, save_interval: int = SAVE_INTERVAL):
    """
    主函数（多线程并行版本）

    Args:
        max_workers: 并行处理的线程数，默认为 DEFAULT_MAX_WORKERS
        save_interval: 每处理多少篇论文保存一次结果，默认为 SAVE_INTERVAL
    """
    logger.info("=" * 80)
    logger.info("开始批量处理论文偏倚风险评估（多线程并行模式）")
    logger.info(f"并行线程数: {max_workers}")
    logger.info("=" * 80)

    # 加载元数据
    metadata = load_metadata()

    # 加载已处理的结果
    existing_results = load_existing_results()

    # 过滤出需要处理的论文（未处理过的）
    # 注意：即使没有 Digital Object Identifier 的论文也会被处理，以便记录错误
    papers_to_process = [
        paper for paper in metadata
        if not paper.get("Digital Object Identifier") or
        paper.get("Digital Object Identifier").strip() not in existing_results
    ]

    total_papers = len(papers_to_process)
    logger.info(f"需要处理 {total_papers} 篇论文")

    if total_papers == 0:
        logger.info("没有需要处理的论文，退出")
        return

    # 初始化结果列表（包含已处理的结果）
    all_results = list(existing_results.values())

    # 线程安全的计数器和锁
    lock = Lock()
    processed_count = 0
    success_count = 0
    error_count = 0
    start_time = time.time()

    def process_with_callback(paper_metadata: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """处理论文并更新统计（线程安全）"""
        nonlocal processed_count, success_count, error_count
        try:
            result = process_paper(paper_metadata)
            if result:
                with lock:
                    all_results.append(result)
                    # 更新已处理结果字典，避免重复处理（用 strip 后的 id 作 key，与 load 时一致）
                    paper_id = result.get('paper_id')
                    if paper_id and str(paper_id).strip():
                        existing_results[str(paper_id).strip()] = result

                    # 更新统计信息
                    processed_count += 1
                    if result.get('bias_detail_result') is not None:
                        success_count += 1
                    elif result.get('error'):
                        error_count += 1

                    # 检查是否需要保存
                    current_count = processed_count
                    current_success = success_count
                    current_error = error_count

                # 在锁外记录日志和保存，避免长时间持有锁
                if current_count % save_interval == 0:
                    logger.info(f"已处理 {current_count} 篇论文（成功: {current_success}, 失败: {current_error}），保存中间结果...")
                    with lock:
                        save_results(all_results)

            return result
        except Exception as e:
            logger.error(f"处理论文时发生异常: {e}", exc_info=True)
            paper_id = paper_metadata.get("Digital Object Identifier", "Unknown")
            error_result = {
                'paper_id': paper_id if paper_id else None,
                'title': paper_metadata.get("Title", "Unknown Title"),
                'bias_detail_result': None,
                'error': f"处理异常: {str(e)}",
                'processed_at': datetime.now().isoformat()
            }
            with lock:
                all_results.append(error_result)
                processed_count += 1
                error_count += 1
            return error_result

    try:
        # 使用线程池并行处理
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # 提交所有任务
            future_to_paper = {
                executor.submit(process_with_callback, paper): paper
                for paper in papers_to_process
            }

            # 处理完成的任务并显示进度
            completed = 0
            for future in as_completed(future_to_paper):
                completed += 1
                paper = future_to_paper[future]
                paper_id = paper.get("Digital Object Identifier", "Unknown")

                try:
                    result = future.result()
                    if result:
                        status = "成功" if result.get('bias_detail_result') else "失败"
                        logger.info(f"[{completed}/{total_papers}] 论文 {paper_id[:30]}... {status}")
                    else:
                        logger.info(f"[{completed}/{total_papers}] 论文 {paper_id[:30]}... 跳过")
                except Exception as e:
                    logger.error(f"获取任务结果时发生错误: {e}", exc_info=True)

        # 最后保存一次
        logger.info("处理完成，保存最终结果...")
        with lock:
            save_results(all_results)

        elapsed_time = time.time() - start_time
        skipped_count = total_papers - processed_count

        logger.info("=" * 80)
        logger.info("批量处理完成")
        logger.info(f"总计: {total_papers} 篇论文")
        logger.info(f"成功: {success_count} 篇")
        logger.info(f"失败: {error_count} 篇（已记录错误信息）")
        logger.info(f"跳过: {skipped_count} 篇（已处理过）")
        logger.info(f"总耗时: {elapsed_time:.2f} 秒 ({elapsed_time/60:.2f} 分钟)")
        if processed_count > 0:
            logger.info(f"平均每篇: {elapsed_time/processed_count:.2f} 秒")
        logger.info(f"结果已保存到: {RESULTS_FILE}")
        logger.info("=" * 80)

    except KeyboardInterrupt:
        logger.warning("\n用户中断处理，保存当前结果...")
        with lock:
            save_results(all_results)
        logger.info(f"已保存 {len(all_results)} 条结果到 {RESULTS_FILE}")
    except Exception as e:
        logger.error(f"处理过程中发生错误: {e}", exc_info=True)
        logger.info("保存当前结果...")
        with lock:
            save_results(all_results)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="批量处理论文偏倚风险评估（支持多线程并行）"
    )
    parser.add_argument(
        "--workers",
        "-w",
        type=int,
        default=DEFAULT_MAX_WORKERS,
        help=f"并行处理的线程数（默认: {DEFAULT_MAX_WORKERS}）"
    )
    parser.add_argument(
        "--save-interval",
        "-s",
        type=int,
        default=SAVE_INTERVAL,
        help=f"每处理多少篇论文保存一次结果（默认: {SAVE_INTERVAL}）"
    )

    args = parser.parse_args()

    main(max_workers=args.workers, save_interval=args.save_interval)

'''
# 0. 确认在 open-evidence-backend conda 环境下
conda activate open-evidence-backend

# 1. 清空旧的中间结果（全量重跑）
rm -f scripts/data/bias_assessment_results.json

# 2. 运行偏倚评估（最耗时，调 LLM，支持断点续跑）
python scripts/run_bias.py -w 4

# 3. 检查数据完整度，筛出失败项
python scripts/check_bias_data.py

# 4. 为 A/B 级论文生成 reasoning
python scripts/generate_reasoning.py

# 5. 检查 reasoning 质量（如有错误，清除后回到第 4 步重跑）
python scripts/check_and_clean_error_reasoning.py

# 6. 清空数据库旧表数据（因为 bias_result_db.py 会跳过已存在的 paper_id）
#    需要先手动清表：TRUNCATE papers_bias_detail; TRUNCATE papers_bias_assessment;

# 7. 写入数据库
python scripts/bias_result_db.py

'''