#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
检索召回率评估脚本

读取问题-DOI JSON文件，逐个调用检索接口，计算Top-K召回率
"""

import json
import requests
import time
from typing import List, Dict, Any, Set, Optional
from pathlib import Path
from datetime import datetime
import argparse
from tqdm import tqdm
import logging
import statistics

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('evaluation.log', encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


def normalize_doi(doi: str) -> str:
    """
    归一化DOI格式（统一大小写和格式）
    
    Args:
        doi: 原始DOI字符串
        
    Returns:
        归一化后的DOI字符串
    """
    if not doi:
        return ""
    # 转换为小写，去除空格
    doi = doi.lower().strip()
    # 统一连字符格式（可能使用不同的Unicode字符）
    doi = doi.replace('‑', '-')  # 替换非断字连字符
    doi = doi.replace('–', '-')  # 替换短破折号
    doi = doi.replace('—', '-')  # 替换长破折号
    return doi


def calculate_recall_at_k(retrieved_dois: List[str], ground_truth_dois: Set[str], k: Optional[int] = None) -> float:
    """
    计算Top-K召回率（如果k为None，则计算所有召回区块的召回率）
    
    Args:
        retrieved_dois: 检索返回的DOI列表（按分数排序）
        ground_truth_dois: 标准答案DOI集合
        k: Top-K值，如果为None则使用所有检索到的DOI
        
    Returns:
        召回率（0-1之间）
    """
    if not ground_truth_dois:
        return 0.0
    
    # 归一化标准答案DOI
    normalized_ground_truth = {normalize_doi(doi) for doi in ground_truth_dois}
    
    # 归一化检索到的DOI（如果k为None，使用所有DOI）
    if k is None:
        normalized_retrieved = [normalize_doi(doi) for doi in retrieved_dois]
    else:
        normalized_retrieved = [normalize_doi(doi) for doi in retrieved_dois[:k]]
    
    # 计算交集
    matched = set(normalized_retrieved) & normalized_ground_truth
    
    # 召回率 = 匹配数量 / 标准答案数量
    recall = len(matched) / len(normalized_ground_truth) if normalized_ground_truth else 0.0
    
    return recall


def call_retrieval_api(
    base_url: str,
    query: str,
    analysis_types: List[str],
    search_types: List[str],
    retrieval_strategy: str,
    doc_result_filter_threshold: float,
    sparse_retrieval_method: str,
    chunk_result_filter_threshold: float,
    evaluate_guideline: bool = True,
    endpoint: str = "complete",
    timeout: int = 300,
    max_retries: int = 2
) -> Dict[str, Any]:
    """
    调用检索接口（带重试机制）
    
    Args:
        base_url: API基础URL
        query: 查询问题
        analysis_types: 分析类型列表
        search_types: 检索类型列表
        retrieval_strategy: 检索策略
        doc_result_filter_threshold: 文档检索过滤阈值
        sparse_retrieval_method: 稀疏检索方法
        chunk_result_filter_threshold: 证据区块检索过滤阈值
        timeout: 请求超时时间（秒）
        max_retries: 最大重试次数（默认2次，即最多尝试3次）
        
    Returns:
        API响应结果，如果所有重试都失败则返回 None
    """
    endpoint = (endpoint or "complete").strip().lstrip("/")
    if endpoint not in {"complete", "complete_evaluate"}:
        raise ValueError(f"Unsupported endpoint: {endpoint!r}. Use 'complete' or 'complete_evaluate'.")
    url = f"{base_url}/api/v1/evidence/retrieve/{endpoint}"
    
    payload = {
        "query": query,
        "analysis_types": analysis_types,
        "search_types": search_types,
        "retrieval_strategy": retrieval_strategy,
        "doc_result_filter_threshold": doc_result_filter_threshold,
        "sparse_retrieval_method": sparse_retrieval_method,
        "chunk_result_filter_threshold": chunk_result_filter_threshold,
        "evaluate_guideline": evaluate_guideline,
    }
    
    # 重试逻辑
    for attempt in range(max_retries + 1):  # 0, 1, 2 共3次尝试
        try:
            if attempt > 0:
                wait_time = 2 ** attempt  # 指数退避：2秒, 4秒
                logger.info(f"第 {attempt + 1} 次尝试（等待 {wait_time} 秒后重试）...")
                time.sleep(wait_time)
            
            response = requests.post(url, json=payload, timeout=timeout)
            response.raise_for_status()
            return response.json()
            
        except requests.exceptions.Timeout as e:
            logger.warning(f"请求超时（尝试 {attempt + 1}/{max_retries + 1}）: {e}")
            if attempt == max_retries:
                logger.error(f"所有重试均失败（超时）: {e}")
                return None
                
        except requests.exceptions.ConnectionError as e:
            logger.warning(f"连接错误（尝试 {attempt + 1}/{max_retries + 1}）: {e}")
            if attempt == max_retries:
                logger.error(f"所有重试均失败（连接错误）: {e}")
                return None
                
        except requests.exceptions.HTTPError as e:
            # HTTP错误（如4xx, 5xx）通常不需要重试，除非是5xx服务器错误
            if response.status_code >= 500:
                logger.warning(f"服务器错误 {response.status_code}（尝试 {attempt + 1}/{max_retries + 1}）: {e}")
                if attempt == max_retries:
                    logger.error(f"所有重试均失败（HTTP {response.status_code}）: {e}")
                    return None
            else:
                # 4xx错误通常不需要重试
                logger.error(f"客户端错误（HTTP {response.status_code}）: {e}")
                return None
                
        except requests.exceptions.RequestException as e:
            logger.warning(f"请求异常（尝试 {attempt + 1}/{max_retries + 1}）: {e}")
            if attempt == max_retries:
                logger.error(f"所有重试均失败: {e}")
                return None
    
    return None


def evaluate_retrieval(
    json_file_path: str,
    base_url: str,
    analysis_types: List[str],
    search_types: List[str],
    retrieval_strategy: str,
    doc_result_filter_threshold: float,
    sparse_retrieval_method: str,
    chunk_result_filter_threshold: float,
    evaluate_guideline: bool,
    endpoint: str,
    output_dir: str = "."
):
    """
    评估检索召回率
    
    Args:
        json_file_path: 问题-DOI JSON文件路径
        base_url: API基础URL
        analysis_types: 分析类型列表
        search_types: 检索类型列表
        retrieval_strategy: 检索策略
        doc_result_filter_threshold: 文档检索过滤阈值
        sparse_retrieval_method: 稀疏检索方法
        chunk_result_filter_threshold: 证据区块检索过滤阈值
        output_dir: 输出目录
    """
    # 读取JSON文件
    with open(json_file_path, 'r', encoding='utf-8') as f:
        questions_data = json.load(f)
    
    print(f"共加载 {len(questions_data)} 个问题")
    
    # 生成文件名后缀（包含参数值）
    param_suffix = (
        f"endpoint_{endpoint}_doc_thresh{doc_result_filter_threshold}"
        f"_sparse_{sparse_retrieval_method}_chunk_thresh{chunk_result_filter_threshold}"
    )
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # 输出文件路径
    results_file = Path(output_dir) / f"retrieval_results_{param_suffix}_{timestamp}.json"
    stats_file = Path(output_dir) / f"recall_stats_{param_suffix}_{timestamp}.json"
    
    # 存储结果
    all_results = []
    all_stats = []
    failed_questions = []  # 记录失败的问题
    
    # 总体统计
    total_recall_at_5 = 0.0
    total_recall_at_10 = 0.0
    total_recall_at_15 = 0.0
    total_recall_at_20 = 0.0
    total_recall_at_all = 0.0  # 所有召回区块的召回率
    valid_questions = 0
    
    # 使用 tqdm 显示进度
    with tqdm(total=len(questions_data), desc="评估进度", unit="问题") as pbar:
        # 逐个处理问题
        for idx, question_data in enumerate(questions_data, 1):
            question_id = question_data.get("question_id", str(idx))
            question = question_data.get("question", "")
            ground_truth_dois = set(question_data.get("dois", []))
            
            pbar.set_description(f"处理问题 {question_id}")
            
            # 跳过没有标准答案DOI的问题
            if not ground_truth_dois:
                logger.info(f"问题 {question_id}: 跳过（没有标准答案DOI）")
                pbar.update(1)
                continue
            
            # 调用API（带重试）
            logger.info(f"问题 {question_id}: 开始调用检索接口...")
            start_time = time.time()
            api_response = call_retrieval_api(
                base_url=base_url,
                query=question,
                analysis_types=analysis_types,
                search_types=search_types,
                retrieval_strategy=retrieval_strategy,
                doc_result_filter_threshold=doc_result_filter_threshold,
                sparse_retrieval_method=sparse_retrieval_method,
                chunk_result_filter_threshold=chunk_result_filter_threshold,
                evaluate_guideline=evaluate_guideline,
                endpoint=endpoint,
            )
            elapsed_time = time.time() - start_time
            
            # 如果API调用失败，记录并跳过（不计入统计）
            if api_response is None:
                error_msg = f"问题 {question_id}: API调用失败（所有重试均失败），跳过该问题"
                logger.error(error_msg)
                failed_questions.append({
                    "question_id": question_id,
                    "question": question,
                    "error": "API调用失败（所有重试均失败）",
                    "elapsed_time": elapsed_time
                })
                pbar.update(1)
                continue
        
            # 提取检索到的DOI列表
            documents = api_response.get("documents", [])
            retrieved_dois = [doc.get("doi", "") for doc in documents if doc.get("doi")]
            
            logger.info(f"问题 {question_id}: 检索到 {len(retrieved_dois)} 个文档，标准答案有 {len(ground_truth_dois)} 个DOI")
            
            # 计算各级召回率（包括所有召回区块）
            recall_at_5 = calculate_recall_at_k(retrieved_dois, ground_truth_dois, 5)
            recall_at_10 = calculate_recall_at_k(retrieved_dois, ground_truth_dois, 10)
            recall_at_15 = calculate_recall_at_k(retrieved_dois, ground_truth_dois, 15)
            recall_at_20 = calculate_recall_at_k(retrieved_dois, ground_truth_dois, 20)
            recall_at_all = calculate_recall_at_k(retrieved_dois, ground_truth_dois, None)  # 所有召回区块
            
            logger.info(f"问题 {question_id}: 召回率 - Top-5={recall_at_5:.2%}, Top-10={recall_at_10:.2%}, Top-15={recall_at_15:.2%}, Top-20={recall_at_20:.2%}, All={recall_at_all:.2%}")
        
            # 计算匹配的DOI
            normalized_retrieved = {normalize_doi(doi) for doi in retrieved_dois}
            normalized_ground_truth = {normalize_doi(doi) for doi in ground_truth_dois}
            matched_dois = normalized_retrieved & normalized_ground_truth
            
            # 保存该问题的结果
            question_result = {
                "question_id": question_id,
                "question": question,
                "ground_truth_dois": list(ground_truth_dois),
                "retrieved_dois": retrieved_dois,
                "matched_dois": list(matched_dois),
                "recall_at_5": recall_at_5,
                "recall_at_10": recall_at_10,
                "recall_at_15": recall_at_15,
                "recall_at_20": recall_at_20,
                "recall_at_all": recall_at_all,  # 所有召回区块的召回率
                "total_documents": len(documents),
                "total_evidence_chunks": api_response.get("total_evidence_chunks", 0),
                "elapsed_time": elapsed_time,
                "api_response": api_response  # 保存完整的API响应
            }
            all_results.append(question_result)
            
            # 保存该问题的统计信息
            question_stats = {
                "question_id": question_id,
                "question": question,
                "ground_truth_dois": list(ground_truth_dois),
                "retrieved_dois": retrieved_dois,
                "matched_dois": list(matched_dois),
                "recall_at_5": recall_at_5,
                "recall_at_10": recall_at_10,
                "recall_at_15": recall_at_15,
                "recall_at_20": recall_at_20,
                "recall_at_all": recall_at_all,  # 所有召回区块的召回率
                "total_documents": len(documents),
                "total_evidence_chunks": api_response.get("total_evidence_chunks", 0),
                "elapsed_time": elapsed_time
            }
            all_stats.append(question_stats)
            
            # 累加总体统计（只统计成功的问题）
            total_recall_at_5 += recall_at_5
            total_recall_at_10 += recall_at_10
            total_recall_at_15 += recall_at_15
            total_recall_at_20 += recall_at_20
            total_recall_at_all += recall_at_all
            valid_questions += 1
            
            # 更新进度条
            pbar.update(1)
            
            # 避免请求过快
            time.sleep(0.5)
    
    # 计算平均召回率和其他统计信息
    if valid_questions > 0:
        # 平均值
        avg_recall_at_5 = total_recall_at_5 / valid_questions
        avg_recall_at_10 = total_recall_at_10 / valid_questions
        avg_recall_at_15 = total_recall_at_15 / valid_questions
        avg_recall_at_20 = total_recall_at_20 / valid_questions
        avg_recall_at_all = total_recall_at_all / valid_questions
        
        # 收集所有问题的召回率列表（用于计算统计信息）
        recall_at_5_list = [stat['recall_at_5'] for stat in all_stats]
        recall_at_10_list = [stat['recall_at_10'] for stat in all_stats]
        recall_at_15_list = [stat['recall_at_15'] for stat in all_stats]
        recall_at_20_list = [stat['recall_at_20'] for stat in all_stats]
        recall_at_all_list = [stat['recall_at_all'] for stat in all_stats]
        
        # 计算统计信息（最大值、最小值、中位数、标准差）
        def calculate_stats(recall_list: List[float]) -> Dict[str, float]:
            """计算召回率列表的统计信息"""
            if not recall_list:
                return {
                    "min": 0.0,
                    "max": 0.0,
                    "median": 0.0,
                    "std_dev": 0.0
                }
            return {
                "min": min(recall_list),
                "max": max(recall_list),
                "median": statistics.median(recall_list),
                "std_dev": statistics.stdev(recall_list) if len(recall_list) > 1 else 0.0
            }
        
        stats_at_5 = calculate_stats(recall_at_5_list)
        stats_at_10 = calculate_stats(recall_at_10_list)
        stats_at_15 = calculate_stats(recall_at_15_list)
        stats_at_20 = calculate_stats(recall_at_20_list)
        stats_at_all = calculate_stats(recall_at_all_list)
    else:
        avg_recall_at_5 = avg_recall_at_10 = avg_recall_at_15 = avg_recall_at_20 = avg_recall_at_all = 0.0
        stats_at_5 = stats_at_10 = stats_at_15 = stats_at_20 = stats_at_all = {
            "min": 0.0,
            "max": 0.0,
            "median": 0.0,
            "std_dev": 0.0
        }
    
    # 构建统计摘要
    summary = {
        "parameters": {
            "analysis_types": analysis_types,
            "search_types": search_types,
            "retrieval_strategy": retrieval_strategy,
            "doc_result_filter_threshold": doc_result_filter_threshold,
            "sparse_retrieval_method": sparse_retrieval_method,
            "chunk_result_filter_threshold": chunk_result_filter_threshold
        },
        "summary": {
            "total_questions": len(questions_data),
            "valid_questions": valid_questions,
            "failed_questions": len(failed_questions),
            "average_recall_at_5": avg_recall_at_5,
            "average_recall_at_10": avg_recall_at_10,
            "average_recall_at_15": avg_recall_at_15,
            "average_recall_at_20": avg_recall_at_20,
            "average_recall_at_all": avg_recall_at_all,  # 所有召回区块的平均召回率
            "statistics": {
                "recall_at_5": {
                    "average": avg_recall_at_5,
                    "min": stats_at_5["min"],
                    "max": stats_at_5["max"],
                    "median": stats_at_5["median"],
                    "std_dev": stats_at_5["std_dev"]
                },
                "recall_at_10": {
                    "average": avg_recall_at_10,
                    "min": stats_at_10["min"],
                    "max": stats_at_10["max"],
                    "median": stats_at_10["median"],
                    "std_dev": stats_at_10["std_dev"]
                },
                "recall_at_15": {
                    "average": avg_recall_at_15,
                    "min": stats_at_15["min"],
                    "max": stats_at_15["max"],
                    "median": stats_at_15["median"],
                    "std_dev": stats_at_15["std_dev"]
                },
                "recall_at_20": {
                    "average": avg_recall_at_20,
                    "min": stats_at_20["min"],
                    "max": stats_at_20["max"],
                    "median": stats_at_20["median"],
                    "std_dev": stats_at_20["std_dev"]
                },
                "recall_at_all": {
                    "average": avg_recall_at_all,
                    "min": stats_at_all["min"],
                    "max": stats_at_all["max"],
                    "median": stats_at_all["median"],
                    "std_dev": stats_at_all["std_dev"]
                }
            }
        },
        "question_stats": all_stats,
        "failed_questions": failed_questions  # 记录失败的问题
    }
    
    # 保存结果文件
    print(f"\n保存结果文件...")
    with open(results_file, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    print(f"  召回结果文件: {results_file}")
    
    with open(stats_file, 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"  统计结果文件: {stats_file}")
    
    # 打印摘要
    print(f"\n{'='*60}")
    print(f"评估完成！")
    print(f"{'='*60}")
    print(f"总问题数: {len(questions_data)}")
    print(f"有效问题数: {valid_questions}")
    print(f"失败问题数: {len(failed_questions)}")
    
    if failed_questions:
        print(f"\n失败的问题列表:")
        for failed in failed_questions:
            print(f"  - 问题 {failed['question_id']}: {failed['question'][:50]}... (错误: {failed['error']})")
    
    print(f"\n平均召回率统计（基于 {valid_questions} 个有效问题）:")
    print(f"{'='*60}")
    print(f"{'指标':<12} {'平均值':<10} {'最小值':<10} {'最大值':<10} {'中位数':<10} {'标准差':<10}")
    print(f"{'-'*60}")
    print(f"{'Top-5':<12} {avg_recall_at_5:>9.2%} {stats_at_5['min']:>9.2%} {stats_at_5['max']:>9.2%} {stats_at_5['median']:>9.2%} {stats_at_5['std_dev']:>9.4f}")
    print(f"{'Top-10':<12} {avg_recall_at_10:>9.2%} {stats_at_10['min']:>9.2%} {stats_at_10['max']:>9.2%} {stats_at_10['median']:>9.2%} {stats_at_10['std_dev']:>9.4f}")
    print(f"{'Top-15':<12} {avg_recall_at_15:>9.2%} {stats_at_15['min']:>9.2%} {stats_at_15['max']:>9.2%} {stats_at_15['median']:>9.2%} {stats_at_15['std_dev']:>9.4f}")
    print(f"{'Top-20':<12} {avg_recall_at_20:>9.2%} {stats_at_20['min']:>9.2%} {stats_at_20['max']:>9.2%} {stats_at_20['median']:>9.2%} {stats_at_20['std_dev']:>9.4f}")
    print(f"{'All':<12} {avg_recall_at_all:>9.2%} {stats_at_all['min']:>9.2%} {stats_at_all['max']:>9.2%} {stats_at_all['median']:>9.2%} {stats_at_all['std_dev']:>9.4f}")
    print(f"{'='*60}")
    
    # 打印详细的平均召回率信息
    print(f"\n详细平均召回率（仅统计成功的问题）:")
    print(f"  Top-5:  {avg_recall_at_5:.4f} ({avg_recall_at_5:.2%})")
    print(f"  Top-10: {avg_recall_at_10:.4f} ({avg_recall_at_10:.2%})")
    print(f"  Top-15: {avg_recall_at_15:.4f} ({avg_recall_at_15:.2%})")
    print(f"  Top-20: {avg_recall_at_20:.4f} ({avg_recall_at_20:.2%})")
    print(f"  All:    {avg_recall_at_all:.4f} ({avg_recall_at_all:.2%}) - 所有召回区块")
    print(f"{'='*60}")
    
    # 记录失败问题到日志
    if failed_questions:
        logger.warning(f"共有 {len(failed_questions)} 个问题请求失败:")
        for failed in failed_questions:
            logger.warning(f"  问题 {failed['question_id']}: {failed['question']} - {failed['error']}")


def main():
    parser = argparse.ArgumentParser(description="检索召回率评估脚本")
    
    def str2bool(v: str) -> bool:
        """Parse common string representations of booleans."""
        if isinstance(v, bool):
            return v
        v = str(v).strip().lower()
        if v in {"true", "t", "1", "yes", "y", "on"}:
            return True
        if v in {"false", "f", "0", "no", "n", "off"}:
            return False
        raise argparse.ArgumentTypeError(f"Invalid boolean value: {v!r}. Use true/false.")
    parser.add_argument(
        "--json-file",
        type=str,
        default="tests/test_retrieval/中国高血压临床实践指南_问题_DOI.json",
        help="问题-DOI JSON文件路径"
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default="http://120.46.150.36:19091",
        help="API基础URL"
    )
    parser.add_argument(
        "--analysis-types",
        nargs="+",
        default=["PICO", "PI-Co", "PCC"],
        help="分析类型列表"
    )
    parser.add_argument(
        "--search-types",
        nargs="+",
        default=["research", "summary"],
        help="检索类型列表"
    )
    parser.add_argument(
        "--retrieval-strategy",
        type=str,
        default="multi_path",
        help="检索策略"
    )
    parser.add_argument(
        "--doc-result-filter-threshold",
        type=float,
        default=0.55,
        help="文档检索过滤阈值"
    )
    parser.add_argument(
        "--sparse-retrieval-method",
        type=str,
        default="splade",
        choices=["bm25", "splade"],
        help="稀疏检索方法"
    )
    parser.add_argument(
        "--chunk-result-filter-threshold",
        type=float,
        default=0.55,
        help="证据区块检索过滤阈值"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=".",
        help="输出目录"
    )
    parser.add_argument(
        "--endpoint",
        type=str,
        default="complete",
        choices=["complete", "complete_evaluate"],
        help="调用的检索接口：complete（走产品规则，文档数受 research/summary 数量限制）或 "
             "complete_evaluate（评估模式：不应用 search_type 数量限制与 RCT 后处理，返回更多文档以公平算 Recall，故可能看到 200+ 文档）"
    )
    parser.add_argument(
        "--evaluate_guideline",
        type=str2bool,
        default=True,
        help="是否启用指南评估（从问题缓存中补充缺失的DOIs）。可选 true/false，默认 true"
    )
    
    args = parser.parse_args()
    
    evaluate_retrieval(
        json_file_path=args.json_file,
        base_url=args.base_url,
        analysis_types=args.analysis_types,
        search_types=args.search_types,
        retrieval_strategy=args.retrieval_strategy,
        doc_result_filter_threshold=args.doc_result_filter_threshold,
        sparse_retrieval_method=args.sparse_retrieval_method,
        chunk_result_filter_threshold=args.chunk_result_filter_threshold,
        evaluate_guideline=args.evaluate_guideline,
        endpoint=args.endpoint,
        output_dir=args.output_dir
    )


if __name__ == "__main__":
    main()

