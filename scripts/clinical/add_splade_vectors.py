#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
为临床版指南数据补充 SPLADE 稀疏向量

功能：
- 读取 ChromaDB 中 recommendation_Guideline collection 的现有数据
- 为每条记录生成 SPLADE 稀疏向量
- 更新 metadata 中的 splade_vectors 字段（不改变其他字段）

用法:
    python scripts/clinical/add_splade_vectors.py                    # 处理所有缺少SPLADE向量的记录
    python scripts/clinical/add_splade_vectors.py --force            # 强制重新生成所有SPLADE向量
    python scripts/clinical/add_splade_vectors.py --dry-run          # 仅预览，不实际更新
    python scripts/clinical/add_splade_vectors.py --batch-size 50    # 设置批处理大小
    python scripts/clinical/add_splade_vectors.py --test             # 测试模式，仅处理前10条
"""

# ⚠️ 必须在导入任何 CUDA 相关库之前设置
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "4,5,6"

import argparse
import json
import logging
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Any

project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root))

from dotenv import load_dotenv
load_dotenv(project_root / ".env")

import chromadb
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# 配置
COLLECTION_NAME = "recommendation_Guideline"
SPLADE_MAX_LENGTH = 512  # SPLADE 模型的最大序列长度


class SPLADEVectorGenerator:
    """SPLADE 向量生成器"""
    
    def __init__(self, splade_model_path: Optional[str] = None, device: str = "cuda"):
        """
        初始化 SPLADE 编码器
        
        Args:
            splade_model_path: SPLADE 模型路径
            device: 计算设备 (cuda/cpu)
        """
        self.splade_encoder = None
        self.tokenizer = None
        self._init_splade_encoder(splade_model_path, device)
    
    def _init_splade_encoder(self, splade_model_path: Optional[str], device: str):
        """初始化 SPLADE 编码器"""
        try:
            from app.services.RAG_services.RAG_Model.encoders import SparseEncoder
            from app.services.RAG_services.RAG_Model.encoders.sparse_encoder import SPLADEEncoder
            
            # 如果未指定路径，尝试从环境变量或默认路径获取
            if not splade_model_path:
                splade_model_path = os.getenv("SPLADE_MODEL_PATH")
            
            if not splade_model_path:
                # 尝试常见路径
                default_paths = [
                    "/home/pengshiyao/RAG_X/RAG_platfrom/paper/openEvidence-backend/open-evidence-backend/app/services/RAG_services/model/splade-v3",
                    project_root / "app/services/RAG_services/model/splade-v3",
                ]
                for path in default_paths:
                    if Path(path).exists():
                        splade_model_path = str(path)
                        break
            
            if not splade_model_path or not Path(splade_model_path).exists():
                raise FileNotFoundError(f"SPLADE 模型路径不存在: {splade_model_path}")
            
            logger.info(f"加载 SPLADE 模型: {splade_model_path}")
            
            # 创建 SPLADE 编码器
            sparse_encoder = SparseEncoder(
                method="splade",
                splade_model_path=splade_model_path,
                device=device
            )
            
            if isinstance(sparse_encoder.encoder, SPLADEEncoder):
                self.splade_encoder = sparse_encoder.encoder
                self.tokenizer = self.splade_encoder.tokenizer
                logger.info("SPLADE 编码器初始化成功")
            else:
                raise RuntimeError("未能创建 SPLADE 编码器")
                
        except Exception as e:
            logger.error(f"初始化 SPLADE 编码器失败: {e}")
            raise
    
    def _count_tokens(self, text: str) -> int:
        """计算文本的 token 数"""
        if self.tokenizer:
            return len(self.tokenizer.encode(text, add_special_tokens=False))
        # 回退方案：使用字符数估算
        return len(text) // 2
    
    def _split_text_for_splade(self, text: str) -> List[str]:
        """
        将长文本切分为适合 SPLADE 的子块
        
        Args:
            text: 原始文本
        
        Returns:
            子块列表
        """
        chunk_tokens = self._count_tokens(text)
        
        if chunk_tokens <= SPLADE_MAX_LENGTH:
            return [text]
        
        # 按句子切分
        sentence_pattern = r'([.!?。！？\n]+)'
        sentences = re.split(sentence_pattern, text)
        
        # 合并分隔符和句子
        sentence_list = []
        for i in range(0, len(sentences) - 1, 2):
            if i + 1 < len(sentences):
                sentence = sentences[i] + sentences[i + 1]
            else:
                sentence = sentences[i]
            sentence = sentence.strip()
            if sentence:
                sentence_list.append(sentence)
        
        # 如果没有句子，使用简单的字符切分
        if not sentence_list:
            # 按 400 字符切分（保守估计）
            return [text[i:i+400] for i in range(0, len(text), 400)]
        
        # 按句子组合，确保每个子块不超过 SPLADE_MAX_LENGTH tokens
        sub_chunks = []
        current_chunk = ""
        current_tokens = 0
        
        for sentence in sentence_list:
            sentence_tokens = self._count_tokens(sentence)
            
            # 如果单个句子超过限制，简单截断
            if sentence_tokens > SPLADE_MAX_LENGTH:
                if current_chunk:
                    sub_chunks.append(current_chunk)
                    current_chunk = ""
                    current_tokens = 0
                # 截断长句子
                sub_chunks.append(sentence[:800])  # 保守截断
                continue
            
            if current_tokens + sentence_tokens > SPLADE_MAX_LENGTH:
                if current_chunk:
                    sub_chunks.append(current_chunk)
                current_chunk = sentence
                current_tokens = sentence_tokens
            else:
                if current_chunk:
                    current_chunk += " " + sentence
                else:
                    current_chunk = sentence
                current_tokens += sentence_tokens
        
        if current_chunk:
            sub_chunks.append(current_chunk)
        
        return sub_chunks if sub_chunks else [text[:800]]
    
    def generate_splade_vectors(self, text: str, use_msgpack: bool = True) -> Optional[str]:
        """
        为文本生成 SPLADE 向量
        
        Args:
            text: 输入文本
            use_msgpack: 是否使用 msgpack 编码
        
        Returns:
            JSON 格式的 SPLADE 向量字符串，失败返回 None
        """
        if not self.splade_encoder:
            logger.error("SPLADE 编码器未初始化")
            return None
        
        try:
            # 切分文本
            sub_chunks = self._split_text_for_splade(text)
            
            # 生成 SPLADE 向量
            splade_vectors = self.splade_encoder.encode_to_metadata(sub_chunks, use_msgpack=use_msgpack)
            
            if splade_vectors:
                return json.dumps(splade_vectors, ensure_ascii=False)
            return None
            
        except Exception as e:
            logger.warning(f"生成 SPLADE 向量失败: {e}")
            return None


def get_chroma_client():
    """获取 ChromaDB 客户端"""
    host = os.getenv("CHROMA_HOST", "localhost")
    port = int(os.getenv("CHROMA_PORT", "28000"))
    logger.info(f"连接 ChromaDB: {host}:{port}")
    return chromadb.HttpClient(host=host, port=port)


def add_splade_vectors_to_collection(
    collection_name: str = COLLECTION_NAME,
    force: bool = False,
    dry_run: bool = False,
    batch_size: int = 100,
    max_items: Optional[int] = None,
    splade_model_path: Optional[str] = None,
    device: str = "cuda"
) -> Dict[str, int]:
    """
    为 collection 中的记录补充 SPLADE 向量
    
    Args:
        collection_name: ChromaDB collection 名称
        force: 是否强制重新生成（即使已有 SPLADE 向量）
        dry_run: 仅预览，不实际更新
        batch_size: 批处理大小
        max_items: 最大处理数量（用于测试）
        splade_model_path: SPLADE 模型路径
        device: 计算设备
    
    Returns:
        统计信息字典
    """
    stats = {
        "total": 0,
        "already_has_splade": 0,
        "need_update": 0,
        "updated": 0,
        "failed": 0
    }
    
    # 初始化 SPLADE 生成器
    if not dry_run:
        logger.info("初始化 SPLADE 向量生成器...")
        generator = SPLADEVectorGenerator(splade_model_path, device)
    else:
        generator = None
    
    # 连接 ChromaDB
    client = get_chroma_client()
    
    try:
        collection = client.get_collection(collection_name)
    except Exception as e:
        logger.error(f"Collection '{collection_name}' 不存在: {e}")
        return stats
    
    total_count = collection.count()
    stats["total"] = total_count
    logger.info(f"Collection '{collection_name}' 共有 {total_count} 条记录")
    
    if max_items:
        total_count = min(total_count, max_items)
        logger.info(f"测试模式：仅处理前 {total_count} 条记录")
    
    # 分批获取和处理
    to_update_ids = []
    to_update_metadatas = []
    
    for offset in tqdm(range(0, total_count, batch_size), desc="扫描记录"):
        limit = min(batch_size, total_count - offset)
        
        results = collection.get(
            limit=limit,
            offset=offset,
            include=["documents", "metadatas"]
        )
        
        for i, (doc_id, document, metadata) in enumerate(zip(
            results['ids'],
            results['documents'],
            results['metadatas']
        )):
            has_splade = metadata.get('splade_vectors') is not None
            
            if has_splade and not force:
                stats["already_has_splade"] += 1
                continue
            
            stats["need_update"] += 1
            
            if dry_run:
                continue
            
            # 生成 SPLADE 向量
            splade_vectors_str = generator.generate_splade_vectors(document)
            
            if splade_vectors_str:
                # 准备更新数据
                to_update_ids.append(doc_id)
                new_metadata = metadata.copy()
                new_metadata['splade_vectors'] = splade_vectors_str
                to_update_metadatas.append(new_metadata)
                stats["updated"] += 1
            else:
                stats["failed"] += 1
            
            # 批量更新
            if len(to_update_ids) >= batch_size:
                _batch_update(collection, to_update_ids, to_update_metadatas)
                to_update_ids = []
                to_update_metadatas = []
    
    # 处理剩余的更新
    if to_update_ids and not dry_run:
        _batch_update(collection, to_update_ids, to_update_metadatas)
    
    return stats


def _batch_update(collection, ids: List[str], metadatas: List[Dict]):
    """批量更新 ChromaDB 记录的 metadata"""
    try:
        collection.update(
            ids=ids,
            metadatas=metadatas
        )
        logger.debug(f"批量更新 {len(ids)} 条记录")
    except Exception as e:
        logger.error(f"批量更新失败: {e}")
        # 尝试逐条更新
        for doc_id, metadata in zip(ids, metadatas):
            try:
                collection.update(ids=[doc_id], metadatas=[metadata])
            except Exception as single_e:
                logger.error(f"单条更新失败 (id={doc_id}): {single_e}")


def print_summary(stats: Dict[str, int], dry_run: bool = False):
    """打印处理摘要"""
    print("\n" + "=" * 60)
    print("SPLADE 向量补充摘要")
    print("=" * 60)
    print(f"总记录数: {stats['total']}")
    print(f"已有 SPLADE 向量: {stats['already_has_splade']}")
    print(f"需要更新: {stats['need_update']}")
    
    if dry_run:
        print(f"\n[DRY RUN] 未实际执行更新")
    else:
        print(f"成功更新: {stats['updated']}")
        print(f"更新失败: {stats['failed']}")
    
    print("=" * 60)


def verify_splade_vectors(collection_name: str = COLLECTION_NAME, sample_size: int = 5):
    """验证 SPLADE 向量是否已添加"""
    client = get_chroma_client()
    
    try:
        collection = client.get_collection(collection_name)
    except Exception as e:
        logger.error(f"Collection '{collection_name}' 不存在: {e}")
        return
    
    print(f"\n{'='*60}")
    print(f"验证 SPLADE 向量")
    print(f"{'='*60}")
    
    # 获取样本
    results = collection.get(
        limit=sample_size,
        include=["metadatas"]
    )
    
    has_splade_count = 0
    for i, (doc_id, metadata) in enumerate(zip(results['ids'], results['metadatas']), 1):
        has_splade = 'splade_vectors' in metadata and metadata['splade_vectors']
        if has_splade:
            has_splade_count += 1
            splade_preview = metadata['splade_vectors'][:80] + "..." if len(metadata['splade_vectors']) > 80 else metadata['splade_vectors']
        else:
            splade_preview = "❌ 无"
        
        print(f"\n{i}. ID: {doc_id[:50]}...")
        print(f"   rec_id: {metadata.get('rec_id', 'N/A')}")
        print(f"   splade_vectors: {splade_preview}")
    
    print(f"\n样本中有 SPLADE 向量: {has_splade_count}/{sample_size}")
    
    # 统计总数
    total = collection.count()
    
    # 分批统计有 SPLADE 的数量
    has_splade_total = 0
    batch_size = 1000
    for offset in range(0, total, batch_size):
        results = collection.get(
            limit=batch_size,
            offset=offset,
            include=["metadatas"]
        )
        for metadata in results['metadatas']:
            if metadata.get('splade_vectors'):
                has_splade_total += 1
    
    print(f"\n总计: {has_splade_total}/{total} 条记录有 SPLADE 向量 ({has_splade_total*100/total:.1f}%)")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="为临床版指南数据补充 SPLADE 稀疏向量",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument(
        "--collection",
        type=str,
        default=COLLECTION_NAME,
        help=f"ChromaDB collection 名称（默认: {COLLECTION_NAME}）"
    )
    
    parser.add_argument(
        "--force",
        action="store_true",
        help="强制重新生成所有 SPLADE 向量（即使已存在）"
    )
    
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="仅预览，不实际更新"
    )
    
    parser.add_argument(
        "--batch-size",
        type=int,
        default=100,
        help="批处理大小（默认: 100）"
    )
    
    parser.add_argument(
        "--test",
        action="store_true",
        help="测试模式，仅处理前 10 条记录"
    )
    
    parser.add_argument(
        "--max-items",
        type=int,
        default=None,
        help="最大处理数量"
    )
    
    parser.add_argument(
        "--splade-model-path",
        type=str,
        default=None,
        help="SPLADE 模型路径"
    )
    
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        choices=["cuda", "cpu"],
        help="计算设备（默认: cuda）"
    )
    
    parser.add_argument(
        "--verify",
        action="store_true",
        help="仅验证 SPLADE 向量状态"
    )
    
    args = parser.parse_args()
    
    if args.verify:
        verify_splade_vectors(args.collection)
        return
    
    max_items = args.max_items
    if args.test and not max_items:
        max_items = 10
    
    stats = add_splade_vectors_to_collection(
        collection_name=args.collection,
        force=args.force,
        dry_run=args.dry_run,
        batch_size=args.batch_size,
        max_items=max_items,
        splade_model_path=args.splade_model_path,
        device=args.device
    )
    
    print_summary(stats, args.dry_run)


if __name__ == "__main__":
    main()
