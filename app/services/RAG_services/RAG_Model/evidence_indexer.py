"""
证据索引器

专门处理文献和证据区块的索引逻辑
"""
import os
from typing import List, Dict, Any, Optional
from sqlalchemy.orm import Session
import logging
from tqdm import tqdm

from .vector_store import VectorStore
from .text_indexer import TextIndexer

logger = logging.getLogger(__name__)


class EvidenceIndexer:
    """
    证据索引器
    
    专门处理文献和证据区块的索引逻辑，从 EvidenceRetriever 中分离出来
    """
    
    def __init__(
        self,
        vector_store: VectorStore,
        indexer: TextIndexer,
        document_extractor: Optional[Any] = None,  # DocumentExtractor
        md_parser: Optional[Any] = None,  # MDParser
        enable_document_extraction: bool = True
    ):
        """
        初始化证据索引器
        
        Args:
            vector_store: 向量库管理器
            indexer: 文本索引器
            document_extractor: 文档抽取器（可选）
            md_parser: MD解析器（可选，用于证据区块索引）
            enable_document_extraction: 是否启用文档抽取功能
        """
        self.vector_store = vector_store
        self.indexer = indexer
        self.document_extractor = document_extractor
        self.md_parser = md_parser
        self.enable_document_extraction = enable_document_extraction
    
    def index_literature(
        self,
        db: Session,
        metadata_json_path: str,
        doc_base_path: Optional[str] = None,
        evidence_type: str = "doc",
        analysis_types: Optional[List[str]] = None
    ) -> Dict[str, int]:
        """
        索引文献到向量库（从JSON文件读取并同步到数据库）
        
        Args:
            db: 数据库会话（必需）
            metadata_json_path: 元数据JSON文件路径（必需）
            doc_base_path: 文献原文件的基础路径（如果 doc_name 是相对路径）
            evidence_type: 证据类型（"doc" 或 "evidence"），用于向量库分类，默认为 "doc"
            analysis_types: 分析类型列表（可选，用于过滤）
            
        Returns:
            每个 {evidence_type}_{analysis_type} 索引的句子数量统计
        """
        # 从JSON文件读取元数据
        logger.info(f"从JSON文件读取文献元信息: {metadata_json_path}")
        try:
            from app.services.RAG_services.rag_data_service import (
                load_metadata_from_json,
                validate_and_normalize_metadata,
                validate_and_log_dois,
                sync_metadata_to_db
            )
            
            # 1. 读取JSON文件
            metadata_list = load_metadata_from_json(metadata_json_path)
            
            # 2. 验证数据（提前发现脏数据，格式不匹配的直接过滤，不导入向量库）
            validation_result = validate_and_normalize_metadata(metadata_list)
            metadata_list = validation_result['valid_metadata']
            invalid_count = validation_result['invalid_count']
            
            if invalid_count > 0:
                logger.warning(f"数据验证结果: 发现 {invalid_count} 条脏数据已过滤（格式不匹配，不会导入向量库），有效数据 {len(metadata_list)} 条")
            
            # 3. 验证DOI（空值和重复检查）
            doi_validation_result = validate_and_log_dois(metadata_list)
            metadata_list = doi_validation_result['valid_metadata']
            empty_doi_count = doi_validation_result['empty_doi_count']
            duplicate_doi_count = doi_validation_result['duplicate_doi_count']
            
            if empty_doi_count > 0 or duplicate_doi_count > 0:
                logger.warning(f"DOI验证结果: 空DOI {empty_doi_count} 条，重复DOI {duplicate_doi_count} 个")
            
            # 4. 同步到数据库（不存在则写入，有差异则更新）
            try:
                sync_result = sync_metadata_to_db(db, metadata_list)
                logger.info(f"数据库同步结果: 新增 {sync_result['added']} 条，更新 {sync_result.get('updated', 0)} 条，跳过 {sync_result['skipped']} 条，错误 {sync_result['errors']} 条")
                
                # 如果有错误，记录警告但继续处理
                if sync_result.get('errors', 0) > 0:
                    logger.warning(f"数据库同步过程中有 {sync_result['errors']} 条记录失败，但将继续进行索引")
            except Exception as sync_e:
                logger.error(f"数据库同步失败: {sync_e}，但将继续进行索引（使用原始元数据列表）")
                import traceback
                logger.error(traceback.format_exc())
                # 即使同步失败，也继续索引流程（使用原始 metadata_list）
            
            # 5. 过滤分析类型（如果指定）
            if analysis_types:
                metadata_list = [
                    m for m in metadata_list 
                    if m.get("analysis_type", "") in analysis_types
                ]
                logger.info(f"按分析类型过滤后剩余 {len(metadata_list)} 条记录")
            
            logger.info(f"准备索引 {len(metadata_list)} 条文献元信息")
        except Exception as e:
            logger.error(f"从JSON文件读取文献元信息失败: {e}")
            import traceback
            logger.debug(traceback.format_exc())
            return {}
        
        stats = {}
        BATCH_SIZE = 200  # 在 metadata_list 层面进行批次管理
        db_collection_type = "证据级索引" if evidence_type == "evidence" else "文档级索引"
        
        # 按批次处理 metadata_list
        total_metadata = len(metadata_list)
        logger.info(f"开始索引，共 {total_metadata} 个文档，将分 {((total_metadata + BATCH_SIZE - 1) // BATCH_SIZE)} 批处理")
        
        for batch_start in range(0, total_metadata, BATCH_SIZE):
            batch_end = min(batch_start + BATCH_SIZE, total_metadata)
            batch_metadata_list = metadata_list[batch_start:batch_end]
            batch_num = batch_start // BATCH_SIZE + 1
            total_batches = (total_metadata + BATCH_SIZE - 1) // BATCH_SIZE
            
            logger.info(f"处理批次 {batch_num}/{total_batches} ({batch_start+1}-{batch_end}/{total_metadata})")
            
            # 第一步：收集当前批次所有文档的 chunk 信息并生成 ID
            all_chunks_data = {}  # 存储所有 chunk 的数据，按 vector_collection_type 分组
            # 结构：{vector_collection_type: {'texts': [], 'metadatas': [], 'ids': [], 'chunk_info_list': []}}
            
            logger.info(f"批次 {batch_num}: 第一步 - 收集所有文档的 chunk 信息...")
            for metadata in tqdm(batch_metadata_list, desc=f"批次{batch_num}-解析文档", unit="文档", leave=False):
                # 只处理特定类型的文献
                doc_type = metadata.get("doc_type", "")
                if doc_type not in ["Reliable research","Summary of evidence","Reliable guideline"]:
                    logger.debug(f"跳过非目标类型文献: {metadata.get('Title', 'Unknown')}, doc_type={doc_type}")
                    continue
            
                # 根据 doc_type 确定 evidence_type（用于向量库分类）
                if doc_type == "Summary of evidence":
                    doc_evidence_type = "summary"
                elif doc_type == "Reliable guideline":
                    doc_evidence_type = "guideline"
                else:
                    doc_evidence_type = evidence_type  # 使用传入的默认值（通常是 "doc"）
                
                # 获取 analysis_type，作为向量库分类依据
                analysis_type = metadata.get("analysis_type", "")
                if not analysis_type or analysis_type not in ["PICO", "PI-Co", "PCC"]:
                    logger.warning(f"文献缺少有效的 analysis_type: {metadata.get('Title', 'Unknown')}, analysis_type={analysis_type}")
                    continue

                # 读取原文件内容（摘要）
                doc_name = metadata.get("doc_name", "")
                if not doc_name:
                    logger.warning(f"文献缺少 doc_name: {metadata.get('Title', 'Unknown')}")
                    continue

                # 构建完整文件路径
                if doc_base_path:
                    doc_path = os.path.join(doc_base_path, doc_name)
                else:
                    doc_path = doc_name

                # 读取文件内容 先默认使用摘要（不考虑优先使用文件，如果不存在则使用 Abstract）
                doc_content = metadata.get("Abstract", "")  # 默认使用 Abstract

                # TODO 如果没有摘要或者内容为空，则使用文件
                if not doc_content or not doc_content.strip():
                    logger.debug(f"文档内容为空，使用文件: {doc_path}")
                    try:
                        if os.path.exists(doc_path):
                            with open(doc_path, 'r', encoding='utf-8') as f:
                                file_content = f.read()
                                if file_content and file_content.strip():
                                    doc_content = file_content
                                    logger.debug(f"使用文件内容: {doc_path}")
                                else:
                                    logger.warning(f"文件内容为空: {doc_path}")
                        else:
                            logger.warning(f"文件不存在: {doc_path}")
                    except Exception as e:
                        logger.warning(f"打开文档失败: {metadata.get('Title', 'Unknown')}，错误原因{str(e)}")

                if not doc_content or not doc_content.strip():
                    logger.warning(f"文档内容为空，跳过: {metadata.get('Title', 'Unknown')}, DOI={metadata.get('Digital Object Identifier', 'Unknown')}")
                    continue
            
                # 获取文档信息
                original_doc_type = metadata.get("doc_type", "")
                doi = metadata.get("Digital Object Identifier", "")
                doc_title = metadata.get("Title", "")
                doc_abstract = doc_content if doc_content else metadata.get("Abstract", "")
            
                # 进行文档抽取（如果启用）
                if self.enable_document_extraction and self.document_extractor:
                    try:
                        # 先检查缓存
                        cached_extraction = self.document_extractor.get_extraction_by_abstract(
                            abstract=doc_abstract,
                            analysis_type=analysis_type,
                            db=db
                        )
                        if cached_extraction:
                            logger.debug(f"从缓存获取文档抽取结果（DOI: {doi}, {analysis_type}），已有 {len(cached_extraction)} 个结果")
                        else:
                            # 缓存中没有，进行抽取
                            logger.info(f"开始抽取文档（DOI: {doi}, {analysis_type}）...")
                            extraction_result = self.document_extractor.extract_document(
                                title=doc_title,
                                abstract=doc_abstract,
                                doi=doi,
                                analysis_type=analysis_type,
                                use_cache=True,
                                db=db
                            )
                            if extraction_result:
                                logger.info(f"文档抽取完成（DOI: {doi}, {analysis_type}），抽取到 {len(extraction_result)} 个结果并已缓存")
                            else:
                                logger.warning(f"文档抽取结果为空（DOI: {doi}, {analysis_type}）")
                    except Exception as e:
                        logger.warning(f"文档抽取失败（DOI: {doi}, {analysis_type}）: {e}")
                        # 抽取失败不影响索引流程，继续执行
            
                # 切分文本为 chunks
                chunks = self.indexer._split_text(doc_abstract)
                if not chunks:
                    logger.warning(f"文档 {doc_name} 未能切分出文本块，跳过")
                    continue
                
                # 确定区块粒度类型：如果进行了切分（chunks长度>1），使用"sentence"，否则使用"paragraph"
                chunk_granularity = "sentence" if len(chunks) > 1 else "paragraph"
                
                # 构建向量库分类类型：{evidence_type}_{analysis_type}
                vector_collection_type = f"{doc_evidence_type}_{analysis_type}"
                
                # 初始化该 vector_collection_type 的数据结构（如果不存在）
                if vector_collection_type not in all_chunks_data:
                    all_chunks_data[vector_collection_type] = {
                        'texts': [],
                        'metadatas': [],
                        'ids': [],
                        'chunk_info_list': []  # 用于批量 SPLADE 编码
                    }
                
                # 收集当前文档的所有 chunk
                paragraph_index = 0  # 文献索引中，所有 chunk 都属于同一个段落
                for chunk_idx, chunk_text in enumerate(chunks):
                    # 构建元数据基础信息
                    chunk_metadata = {
                        "doi": str(doi) if doi else "",
                        "doc_name": str(doc_name) if doc_name else "",
                        "doc_title": str(doc_title) if doc_title else "",
                        "doc_type": str(original_doc_type) if original_doc_type else "",
                        "analysis_type": analysis_type,
                        "evidence_type": doc_evidence_type,
                        "chunk_granularity": chunk_granularity,
                        "paragraph_index": paragraph_index,
                        "chunk_index": chunk_idx,
                    }
                    
                    # 添加额外的元信息
                    if metadata.get("Paper_Index"):
                        chunk_metadata["paper_index"] = str(metadata.get("Paper_Index"))
                    if metadata.get("Published"):
                        chunk_metadata["published"] = str(metadata.get("Published"))
                    if metadata.get("Publication Types"):
                        import json
                        chunk_metadata["publication_types"] = json.dumps(metadata.get("Publication Types"), ensure_ascii=False)
                    
                    # 生成唯一ID
                    import hashlib
                    chunk_hash = hashlib.md5(chunk_text.encode('utf-8')).hexdigest()
                    doc_id = f"{vector_collection_type}_{chunk_hash}"
                    
                    # 添加到对应 vector_collection_type 的列表
                    global_chunk_idx = len(all_chunks_data[vector_collection_type]['texts'])
                    all_chunks_data[vector_collection_type]['texts'].append(chunk_text)
                    all_chunks_data[vector_collection_type]['metadatas'].append(chunk_metadata)
                    all_chunks_data[vector_collection_type]['ids'].append(doc_id)
                    all_chunks_data[vector_collection_type]['chunk_info_list'].append({
                        'chunk_text': chunk_text,
                        'chunk_idx': global_chunk_idx,
                        'metadata': chunk_metadata
                    })
            
            if not all_chunks_data:
                logger.warning(f"批次 {batch_num}: 没有收集到任何 chunk 数据")
                continue
            
            logger.info(f"批次 {batch_num}: 收集完成，共 {sum(len(data['texts']) for data in all_chunks_data.values())} 个 chunk，分布在 {len(all_chunks_data)} 个集合类型中")
            
            # 第二步：批量查询向量库，获取已存在的 chunk 信息并合并到 metadata
            logger.info(f"批次 {batch_num}: 第二步 - 批量查询向量库，获取已存在的 chunk 信息...")
            for vector_collection_type, data in all_chunks_data.items():
                try:
                    ids = data['ids']
                    metadatas = data['metadatas']
                    
                    # 批量查询已存在的 chunk
                    try:
                        collection_name = vector_collection_type
                        chroma_collection = self.vector_store.client.get_collection(name=collection_name)
                        
                        # 批量查询已存在的 chunk（去重）
                        unique_ids = list(dict.fromkeys(ids))  # 去重
                        if unique_ids:
                            existing_result = chroma_collection.get(ids=unique_ids, include=['metadatas'])
                            existing_ids_list = existing_result.get('ids', [])
                            existing_metadatas_list = existing_result.get('metadatas', [])
        
                            # 构建 ID 到 metadata 的映射
                            id_to_existing_meta = {}
                            for idx, existing_id in enumerate(existing_ids_list):
                                if idx < len(existing_metadatas_list):
                                    id_to_existing_meta[existing_id] = existing_metadatas_list[idx]
                            
                            # 将已存在的 metadata 合并到对应的 chunk_metadata 中
                            merged_count = 0
                            for chunk_idx, doc_id in enumerate(ids):
                                if doc_id in id_to_existing_meta:
                                    existing_meta = id_to_existing_meta[doc_id]
                                    if existing_meta:
                                        # 合并已存在的字段到当前 metadata（保留本地的新值，但补充缺失的字段）
                                        for key, value in existing_meta.items():
                                            # 如果本地 metadata 中没有该字段，或者该字段为空，则使用已存在的值
                                            if key not in metadatas[chunk_idx] or not metadatas[chunk_idx].get(key):
                                                metadatas[chunk_idx][key] = value
                                        merged_count += 1
                            
                            if merged_count > 0:
                                logger.info(f"批次 {batch_num} - {vector_collection_type}: 合并了 {merged_count}/{len(ids)} 个已存在 chunk 的 metadata")
                        else:
                            logger.debug(f"批次 {batch_num} - {vector_collection_type}: 没有需要查询的 ID")
                    except Exception as query_e:
                        # 集合不存在或查询失败，继续处理（所有 chunk 都是新的）
                        logger.debug(f"批次 {batch_num} - {vector_collection_type}: 查询已存在的 chunk 时出错: {query_e}，将作为新 chunk 处理")
                except Exception as e:
                    logger.warning(f"批次 {batch_num} - {vector_collection_type}: 合并已存在 metadata 时出错: {e}")
                    continue
            
            # 第三步：批量生成 SPLADE 向量（只对没有 splade_vectors 的 chunk）
            if self.indexer.config.enable_sparse_encoding and self.indexer.sparse_encoder:
                from .encoders.sparse_encoder import SPLADEEncoder
                if isinstance(self.indexer.sparse_encoder.encoder, SPLADEEncoder):
                    logger.info(f"批次 {batch_num}: 第三步 - 批量生成 SPLADE 向量...")
                    for vector_collection_type, data in all_chunks_data.items():
                        try:
                            chunk_info_list = data['chunk_info_list']
                            metadatas = data['metadatas']
                            
                            # 批量处理所有 chunk 的 SPLADE 编码（只处理没有 splade_vectors 的 chunk）
                            splade_max_length = 512
                            all_splade_sub_chunks = []  # 所有需要编码的子块
                            chunk_to_subchunks_map = []  # 记录每个 chunk 对应的子块索引范围
                            
                            for chunk_info in tqdm(chunk_info_list, desc=f"批次{batch_num}-{vector_collection_type} SPLADE", unit="chunk", leave=False):
                                chunk_idx = chunk_info['chunk_idx']
                                
                                # 如果已有 splade_vectors，跳过编码
                                if metadatas[chunk_idx].get('splade_vectors'):
                                    continue
                                
                                chunk_text = chunk_info['chunk_text']
                                
                                # 检查 token 长度
                                chunk_tokens = self.indexer._count_tokens(chunk_text)
                                
                                if chunk_tokens <= splade_max_length:
                                    # 短 chunk，直接编码
                                    all_splade_sub_chunks.append(chunk_text)
                                    chunk_to_subchunks_map.append({
                                        'start_idx': len(all_splade_sub_chunks) - 1,
                                        'end_idx': len(all_splade_sub_chunks),
                                        'chunk_idx': chunk_idx
                                    })
                                else:
                                    # 长 chunk，需要切分
                                    import re
                                    sentence_pattern = r'([.!?。！？\n]+)'
                                    sentences = re.split(sentence_pattern, chunk_text)
                                    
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
                                    
                                    # 按句子组合，确保每个SPLADE子块不超过512 tokens
                                    splade_sub_chunks = []
                                    current_sub_chunk = ""
                                    current_sub_tokens = 0
                                    
                                    for sentence in sentence_list:
                                        sentence_tokens = self.indexer._count_tokens(sentence)
                                        
                                        # 如果单个句子就超过SPLADE限制，使用LangChain切分
                                        if sentence_tokens > splade_max_length:
                                            logger.warning(f"单个句子超过SPLADE限制 ({sentence_tokens} > {splade_max_length})，使用LangChain切分")
                                            if current_sub_chunk:
                                                splade_sub_chunks.append(current_sub_chunk)
                                                current_sub_chunk = ""
                                                current_sub_tokens = 0
                                            
                                            # 使用LangChain切分这个长句子
                                            sub_chunks = self.indexer.langchain_splitter.split_text(sentence)
                                            splade_sub_chunks.extend(sub_chunks)
                                            continue
                                        
                                        # 如果当前子块加上这个句子会超过SPLADE限制，保存当前子块，开始新子块
                                        if current_sub_tokens + sentence_tokens > splade_max_length:
                                            if current_sub_chunk:
                                                splade_sub_chunks.append(current_sub_chunk)
                                            current_sub_chunk = sentence
                                            current_sub_tokens = sentence_tokens
                                        else:
                                            # 添加到当前子块
                                            if current_sub_chunk:
                                                current_sub_chunk += " " + sentence
                                            else:
                                                current_sub_chunk = sentence
                                            current_sub_tokens += sentence_tokens
                                    
                                    # 添加最后一个子块
                                    if current_sub_chunk:
                                        splade_sub_chunks.append(current_sub_chunk)
                                    
                                    # 记录这个 chunk 的子块范围
                                    if splade_sub_chunks:
                                        start_idx = len(all_splade_sub_chunks)
                                        all_splade_sub_chunks.extend(splade_sub_chunks)
                                        chunk_to_subchunks_map.append({
                                            'start_idx': start_idx,
                                            'end_idx': len(all_splade_sub_chunks),
                                            'chunk_idx': chunk_idx
                                        })
                                    else:
                                        logger.warning(f"区块 {chunk_idx} 无法切分为SPLADE子块")
                                        chunk_to_subchunks_map.append({
                                            'start_idx': -1,
                                            'end_idx': -1,
                                            'chunk_idx': chunk_idx
                                        })
                            
                            # 批量编码所有 SPLADE 子块（分批处理，避免显存溢出）
                            if all_splade_sub_chunks:
                                # 设置编码批次大小，限制显存占用
                                # 根据实际测试：800 个子块尝试分配 44.85 GiB，显存占用过大
                                # 考虑到模型本身占用和预留空间，设置每批 200 个子块（约 0.3GB + 模型占用）
                                # 确保总显存占用不超过 35GB
                                SPLADE_ENCODE_BATCH_SIZE = 100
                                total_sub_chunks = len(all_splade_sub_chunks)
                                total_encode_batches = (total_sub_chunks + SPLADE_ENCODE_BATCH_SIZE - 1) // SPLADE_ENCODE_BATCH_SIZE
                                logger.info(f"批次 {batch_num} - {vector_collection_type}: 批量编码 {total_sub_chunks} 个 SPLADE 子块（将分 {total_encode_batches} 批处理）...")
                                
                                # 存储所有编码结果
                                splade_vectors_all = []
                                
                                # 先测试编码器是否正常工作（使用第一个子块）
                                if all_splade_sub_chunks:
                                    try:
                                        # logger.debug(f"批次 {batch_num} - {vector_collection_type}: 测试SPLADE编码器（使用第一个子块，长度: {len(all_splade_sub_chunks[0])} 字符）...")
                                        test_result = self.indexer.sparse_encoder.encoder.encode_to_metadata(
                                            [all_splade_sub_chunks[0]], 
                                            use_msgpack=True
                                        )
                                        # logger.debug(f"批次 {batch_num} - {vector_collection_type}: SPLADE编码器测试成功，得到 {len(test_result)} 个向量")
                                    except Exception as test_e:
                                        logger.error(f"批次 {batch_num} - {vector_collection_type}: SPLADE编码器测试失败: {test_e}")
                                        import traceback
                                        logger.error(traceback.format_exc())
                                        raise
                                
                                # 分批编码（使用 tqdm 显示进度）
                                encode_batch_ranges = list(range(0, total_sub_chunks, SPLADE_ENCODE_BATCH_SIZE))
                                # logger.debug(f"批次 {batch_num} - {vector_collection_type}: 开始批量编码，共 {len(encode_batch_ranges)} 批")
                                for encode_batch_start in tqdm(encode_batch_ranges, desc=f"批次{batch_num}-{vector_collection_type} SPLADE编码", unit="批", leave=False):
                                    encode_batch_end = min(encode_batch_start + SPLADE_ENCODE_BATCH_SIZE, total_sub_chunks)
                                    encode_batch = all_splade_sub_chunks[encode_batch_start:encode_batch_end]
                                    sub_batch_num = encode_batch_start // SPLADE_ENCODE_BATCH_SIZE + 1
                                    
                                    try:
                                        # logger.debug(f"批次 {batch_num} - {vector_collection_type}: 开始编码子批次 {sub_batch_num}/{total_encode_batches} ({len(encode_batch)} 个子块, {encode_batch_start+1}-{encode_batch_end}/{total_sub_chunks})")
                                        batch_vectors = self.indexer.sparse_encoder.encoder.encode_to_metadata(
                                            encode_batch, 
                                            use_msgpack=True
                                        )
                                        # logger.debug(f"批次 {batch_num} - {vector_collection_type}: 子批次 {sub_batch_num} 编码完成，得到 {len(batch_vectors)} 个向量")
                                        splade_vectors_all.extend(batch_vectors)
                                        # 每 10 批输出一次进度日志
                                        if sub_batch_num % 10 == 0 or sub_batch_num == total_encode_batches:
                                            logger.info(f"批次 {batch_num} - {vector_collection_type}: SPLADE 编码进度 {sub_batch_num}/{total_encode_batches} 批 ({encode_batch_end}/{total_sub_chunks} 个子块)")
                                    except Exception as encode_e:
                                        logger.warning(f"批次 {batch_num} - {vector_collection_type}: 编码子批次 {sub_batch_num} ({len(encode_batch)} 个) 失败: {encode_e}，尝试更小批次（50个一批）")
                                        
                                        # 渐进式降级：先尝试 50 个一批
                                        FALLBACK_BATCH_SIZE = 50
                                        batch_vectors_fallback = []
                                        fallback_success = True
                                        
                                        for fallback_start in range(0, len(encode_batch), FALLBACK_BATCH_SIZE):
                                            fallback_end = min(fallback_start + FALLBACK_BATCH_SIZE, len(encode_batch))
                                            fallback_batch = encode_batch[fallback_start:fallback_end]
                                            
                                            try:
                                                logger.debug(f"批次 {batch_num} - {vector_collection_type}: 尝试更小批次 {fallback_start//FALLBACK_BATCH_SIZE + 1} ({fallback_start+1}-{fallback_end}/{len(encode_batch)})")
                                                fallback_vectors = self.indexer.sparse_encoder.encoder.encode_to_metadata(
                                                    fallback_batch, 
                                                    use_msgpack=True
                                                )
                                                batch_vectors_fallback.extend(fallback_vectors)
                                            except Exception as fallback_e:
                                                logger.warning(f"批次 {batch_num} - {vector_collection_type}: 更小批次也失败: {fallback_e}，退回为单个依次处理")
                                                fallback_success = False
                                                # 更小批次也失败，退回为单个依次处理
                                                for idx, sub_chunk in enumerate(fallback_batch):
                                                    try:
                                                        single_vector = self.indexer.sparse_encoder.encoder.encode_to_metadata(
                                                            [sub_chunk], 
                                                            use_msgpack=True
                                                        )
                                                        if single_vector and len(single_vector) > 0:
                                                            batch_vectors_fallback.append(single_vector[0])
                                                        else:
                                                            batch_vectors_fallback.append(None)
                                                            logger.warning(f"批次 {batch_num} - {vector_collection_type}: 子块 {encode_batch_start + fallback_start + idx + 1} 编码结果为空")
                                                    except Exception as single_e:
                                                        logger.error(f"批次 {batch_num} - {vector_collection_type}: 子块 {encode_batch_start + fallback_start + idx + 1} 单个编码也失败: {single_e}")
                                                        batch_vectors_fallback.append(None)
                                        
                                        splade_vectors_all.extend(batch_vectors_fallback)
                                        success_count = sum(1 for v in batch_vectors_fallback if v is not None)
                                        if fallback_success:
                                            logger.info(f"批次 {batch_num} - {vector_collection_type}: 子批次 {sub_batch_num} 更小批次处理完成，成功 {success_count}/{len(batch_vectors_fallback)} 个")
                                        else:
                                            logger.info(f"批次 {batch_num} - {vector_collection_type}: 子批次 {sub_batch_num} 单个处理完成，成功 {success_count}/{len(batch_vectors_fallback)} 个")
                                
                                logger.info(f"批次 {batch_num} - {vector_collection_type}: SPLADE 批量编码完成，共编码 {len(splade_vectors_all)} 个向量（成功 {sum(1 for v in splade_vectors_all if v is not None)} 个）")
                                
                                # 将编码结果分配给对应的 metadata
                                logger.info(f"批次 {batch_num} - {vector_collection_type}: 开始将编码结果分配给 {len(chunk_to_subchunks_map)} 个 chunk 的 metadata...")
                                import json
                                encoded_count = 0
                                skipped_count = 0
                                for mapping in tqdm(chunk_to_subchunks_map, desc=f"批次{batch_num}-{vector_collection_type} 分配向量", unit="chunk", leave=False):
                                    chunk_idx = mapping['chunk_idx']
                                    start_idx = mapping['start_idx']
                                    end_idx = mapping['end_idx']
                                    
                                    if start_idx >= 0 and end_idx > start_idx:
                                        # 提取该 chunk 对应的 SPLADE 向量
                                        chunk_splade_vectors = splade_vectors_all[start_idx:end_idx]
                                        # 过滤掉 None（编码失败的子块）
                                        chunk_splade_vectors = [v for v in chunk_splade_vectors if v is not None]
                                        if chunk_splade_vectors:
                                            # 统一存储为splade_vectors（JSON数组字符串）
                                            metadatas[chunk_idx]["splade_vectors"] = json.dumps(
                                                chunk_splade_vectors, 
                                                ensure_ascii=False
                                            )
                                            encoded_count += 1
                                
                                # 统计跳过的数量（已有 splade_vectors 的 chunk）
                                for chunk_idx, meta in enumerate(metadatas):
                                    if meta.get('splade_vectors'):
                                        skipped_count += 1
                                
                                logger.info(f"批次 {batch_num} - {vector_collection_type} SPLADE 向量编码完成: 新编码 {encoded_count} 个 chunk，跳过 {skipped_count} 个已有向量的 chunk，共 {len(metadatas)} 个 chunk")
                            else:
                                # 统计已有 splade_vectors 的数量
                                skipped_count = sum(1 for meta in metadatas if meta.get('splade_vectors'))
                                if skipped_count > 0:
                                    logger.info(f"批次 {batch_num} - {vector_collection_type}: 所有 {skipped_count} 个 chunk 已有 SPLADE 向量，无需编码")
                                else:
                                    logger.warning(f"批次 {batch_num} - {vector_collection_type} 没有需要编码的 SPLADE 子块")
                                
                        except Exception as e:
                            logger.warning(f"批次 {batch_num} - {vector_collection_type}: 批量生成 SPLADE 向量失败: {e}，跳过SPLADE编码")
                            import traceback
                            logger.debug(traceback.format_exc())
                else:
                    logger.warning(f"批次 {batch_num}: 稀疏编码器不是 SPLADE 编码器，将跳过 SPLADE 向量生成")
            
            # 第四步：写入向量库
            logger.info(f"批次 {batch_num}: 第四步 - 写入向量库...")
            for vector_collection_type, data in all_chunks_data.items():
                texts = data['texts']
                metadatas = data['metadatas']
                ids = data['ids']
                
                total_chunks = len(texts)
                logger.info(f"批次 {batch_num} - {vector_collection_type}: 开始写入，共 {total_chunks} 个 chunk")
                
                try:
                    self.vector_store.add_texts(
                        doc_type=vector_collection_type,
                        texts=texts,
                        metadatas=metadatas,
                        ids=ids,
                        db=db,
                        collection_type=db_collection_type
                    )
                    logger.info(f"批次 {batch_num} - {vector_collection_type}: 写入完成，共 {total_chunks} 个 chunk")
                    stats[vector_collection_type] = stats.get(vector_collection_type, 0) + total_chunks
                except Exception as e:
                    logger.error(f"批次 {batch_num} - {vector_collection_type}: 写入失败: {e}")
                    import traceback
                    logger.debug(traceback.format_exc())
                    continue
        
        logger.info(f"索引完成，统计: {stats}")
        return stats
    
    def index_evidence_chunks(
        self,
        db: Session,
        metadata_json_path: str,
        doc_base_path: Optional[str] = None,
        analysis_types: Optional[List[str]] = None
    ) -> Dict[str, int]:
        """
        索引文档内部区块作为证据（从JSON文件读取并同步到数据库）
        
        只索引 doc_type == "Reliable research" 的文档
        存储进名为 evidence_{analysis_type} 的向量库
        使用 {evidence_type}_{analysis_type}_{doi}_{chunk_granularity}_{paragraph_index}_{idx} 作为id
        vector_collection_type 为 evidence_{analysis_type}
        paragraph_index 是段落索引（每个标题下的内容作为一个段落，从0开始）
        idx 是存储区块在文档的解析区块中的序号（chunk_index）
        
        Args:
            db: 数据库会话（必需）
            metadata_json_path: 元数据JSON文件路径（必需）
            doc_base_path: 文献原文件的基础路径（如果 doc_name 是相对路径）
            analysis_types: 分析类型列表（可选，用于过滤）
            
        Returns:
            每个 {evidence_type}_{analysis_type} 索引的区块数量统计
        """
        if not self.md_parser:
            logger.error("MD解析器未初始化，无法进行文档内证据索引")
            return {}
        
        # 从JSON文件读取元数据
        logger.info(f"从JSON文件读取文献元信息: {metadata_json_path}")
        try:
            from app.services.RAG_services.rag_data_service import (
                load_metadata_from_json,
                validate_and_normalize_metadata,
                validate_and_log_dois,
                sync_metadata_to_db
            )
            
            # 1. 读取JSON文件
            metadata_list = load_metadata_from_json(metadata_json_path)
            
            # 2. 验证数据（提前发现脏数据，格式不匹配的直接过滤，不导入向量库）
            validation_result = validate_and_normalize_metadata(metadata_list)
            metadata_list = validation_result['valid_metadata']
            invalid_count = validation_result['invalid_count']
            
            if invalid_count > 0:
                logger.warning(f"数据验证结果: 发现 {invalid_count} 条脏数据已过滤（格式不匹配，不会导入向量库），有效数据 {len(metadata_list)} 条")
            
            # 3. 验证DOI（空值和重复检查）
            doi_validation_result = validate_and_log_dois(metadata_list)
            metadata_list = doi_validation_result['valid_metadata']
            empty_doi_count = doi_validation_result['empty_doi_count']
            duplicate_doi_count = doi_validation_result['duplicate_doi_count']
            
            if empty_doi_count > 0 or duplicate_doi_count > 0:
                logger.warning(f"DOI验证结果: 空DOI {empty_doi_count} 条，重复DOI {duplicate_doi_count} 个")
            
            # 4. 同步到数据库（不存在则写入，有差异则更新）
            try:
                sync_result = sync_metadata_to_db(db, metadata_list)
                logger.info(f"数据库同步结果: 新增 {sync_result['added']} 条，更新 {sync_result.get('updated', 0)} 条，跳过 {sync_result['skipped']} 条，错误 {sync_result['errors']} 条")
                
                # 如果有错误，记录警告但继续处理
                if sync_result.get('errors', 0) > 0:
                    logger.warning(f"数据库同步过程中有 {sync_result['errors']} 条记录失败，但将继续进行索引")
            except Exception as sync_e:
                logger.error(f"数据库同步失败: {sync_e}，但将继续进行索引（使用原始元数据列表）")
                import traceback
                logger.error(traceback.format_exc())
                # 即使同步失败，也继续索引流程（使用原始 metadata_list）
            
            # 5. 过滤分析类型（如果指定）
            if analysis_types:
                metadata_list = [
                    m for m in metadata_list 
                    if m.get("analysis_type", "") in analysis_types
                ]
                logger.info(f"按分析类型过滤后剩余 {len(metadata_list)} 条记录")
            
            logger.info(f"准备索引 {len(metadata_list)} 条文献元信息")
        except Exception as e:
            logger.error(f"从JSON文件读取文献元信息失败: {e}")
            import traceback
            logger.debug(traceback.format_exc())
            return {}
        
        stats = {}
        BATCH_SIZE = 200  # 在 metadata_list 层面进行批次管理
        db_collection_type = "证据级索引"  # evidence_chunks固定为证据级索引
        
        # 按批次处理 metadata_list
        total_metadata = len(metadata_list)
        logger.info(f"开始索引，共 {total_metadata} 个文档，将分 {((total_metadata + BATCH_SIZE - 1) // BATCH_SIZE)} 批处理")
        
        for batch_start in range(0, total_metadata, BATCH_SIZE):
            batch_end = min(batch_start + BATCH_SIZE, total_metadata)
            batch_metadata_list = metadata_list[batch_start:batch_end]
            batch_num = batch_start // BATCH_SIZE + 1
            total_batches = (total_metadata + BATCH_SIZE - 1) // BATCH_SIZE
            
            logger.info(f"处理批次 {batch_num}/{total_batches} ({batch_start+1}-{batch_end}/{total_metadata})")
            
            # 第一步：收集当前批次所有文档的 chunk 信息并生成 ID
            all_chunks_data = {}  # 存储所有 chunk 的数据，按 analysis_type 分组
            # 结构：{vector_collection_type: {'texts': [], 'metadatas': [], 'ids': [], 'chunk_info_list': []}}
            
            logger.info(f"批次 {batch_num}: 第一步 - 收集所有文档的 chunk 信息...")
            for metadata in tqdm(batch_metadata_list, desc=f"批次{batch_num}-解析文档", unit="文档", leave=False):
                # 只处理特定类型的文献
                doc_type = metadata.get("doc_type", "")
                if doc_type not in ["Reliable research","Summary of evidence",""]:
                    logger.debug(f"跳过非目标类型文献: {metadata.get('Title', 'Unknown')}")
                    continue
            
                # 获取 analysis_type
                analysis_type = metadata.get("analysis_type", "")
                if not analysis_type or analysis_type not in ["PICO", "PI-Co", "PCC"]:
                    logger.warning(f"文献缺少有效的 analysis_type: {metadata.get('Title', 'Unknown')}")
                    continue

                # 获取文档路径
                doc_name = metadata.get("doc_name", "")
                if not doc_name:
                    logger.warning(f"文献缺少 doc_name: {metadata.get('Title', 'Unknown')}")
                    continue
            
                # 构建完整文件路径
                if doc_base_path:
                    doc_path = os.path.join(doc_base_path, doc_name)
                else:
                    doc_path = doc_name

                if not os.path.exists(doc_path):
                    logger.warning(f"文档文件不存在: {doc_path}")
                    continue
            
                # 解析MD文件，获取区块
                chunks = self.md_parser.parse_md_file(doc_path)
                if not chunks:
                    logger.debug(f"文档 {doc_name} 未解析出区块，跳过")
                    continue

                # 获取文档信息
                doi = metadata.get("Digital Object Identifier", "")
                doc_title = metadata.get("Title", "")
                original_doc_type = metadata.get("doc_type", "")
            
                # TODO 当前是固定写入evidence向量集合 构建向量库分类类型：evidence_{analysis_type}
                vector_collection_type = f"evidence_{analysis_type}"
            
                # 初始化该 analysis_type 的数据结构（如果不存在）
                if vector_collection_type not in all_chunks_data:
                    all_chunks_data[vector_collection_type] = {
                        'texts': [],
                        'metadatas': [],
                        'ids': [],
                        'chunk_info_list': []  # 用于批量 SPLADE 编码
                    }
                
                # 收集当前文档的所有 chunk
                for chunk_idx, chunk in enumerate(chunks):
                    chunk_text = chunk['text']
                    paragraph_index = chunk.get('paragraph_index', 0)
                
                    # 构建元数据基础信息
                    chunk_metadata = {
                        "doi": str(doi) if doi else "",
                        "doc_name": str(doc_name) if doc_name else "",
                        "doc_title": str(doc_title) if doc_title else "",
                        "doc_type": str(original_doc_type) if original_doc_type else "",
                        "analysis_type": analysis_type,
                        "evidence_type": "evidence",
                        "chunk_granularity": chunk.get('granularity', "paragraph"),
                        "paragraph_index": paragraph_index,
                        "chunk_index": chunk['chunk_index'],
                        "title": chunk['title'],
                    }
                    
                    # 生成唯一ID
                    import hashlib
                    chunk_hash = hashlib.md5(chunk_text.encode('utf-8')).hexdigest()
                    doc_id = f"{vector_collection_type}_{chunk_hash}"
                    
                    # 添加到对应 analysis_type 的列表
                    global_chunk_idx = len(all_chunks_data[vector_collection_type]['texts'])
                    all_chunks_data[vector_collection_type]['texts'].append(chunk_text)
                    all_chunks_data[vector_collection_type]['metadatas'].append(chunk_metadata)
                    all_chunks_data[vector_collection_type]['ids'].append(doc_id)
                    all_chunks_data[vector_collection_type]['chunk_info_list'].append({
                        'chunk_text': chunk_text,
                        'chunk_idx': global_chunk_idx,
                        'metadata': chunk_metadata
                    })
            
            if not all_chunks_data:
                logger.warning(f"批次 {batch_num}: 没有收集到任何 chunk 数据")
                continue
            
            logger.info(f"批次 {batch_num}: 收集完成，共 {sum(len(data['texts']) for data in all_chunks_data.values())} 个 chunk，分布在 {len(all_chunks_data)} 个集合类型中")
            
            # 第二步：批量查询向量库，获取已存在的 chunk 信息并合并到 metadata
            logger.info(f"批次 {batch_num}: 第二步 - 批量查询向量库，获取已存在的 chunk 信息...")
            for vector_collection_type, data in all_chunks_data.items():
                try:
                    ids = data['ids']
                    metadatas = data['metadatas']
                    
                    # 批量查询已存在的 chunk
                    try:
                        collection_name = vector_collection_type
                        chroma_collection = self.vector_store.client.get_collection(name=collection_name)
                        
                        # 批量查询已存在的 chunk（去重）
                        unique_ids = list(dict.fromkeys(ids))  # 去重
                        if unique_ids:
                            existing_result = chroma_collection.get(ids=unique_ids, include=['metadatas'])
                            existing_ids_list = existing_result.get('ids', [])
                            existing_metadatas_list = existing_result.get('metadatas', [])
                            
                            # 构建 ID 到 metadata 的映射
                            id_to_existing_meta = {}
                            for idx, existing_id in enumerate(existing_ids_list):
                                if idx < len(existing_metadatas_list):
                                    id_to_existing_meta[existing_id] = existing_metadatas_list[idx]
                            
                            # 将已存在的 metadata 合并到对应的 chunk_metadata 中
                            merged_count = 0
                            for chunk_idx, doc_id in enumerate(ids):
                                if doc_id in id_to_existing_meta:
                                    existing_meta = id_to_existing_meta[doc_id]
                                    if existing_meta:
                                        # 合并已存在的字段到当前 metadata（保留本地的新值，但补充缺失的字段）
                                        for key, value in existing_meta.items():
                                            # 如果本地 metadata 中没有该字段，或者该字段为空，则使用已存在的值
                                            if key not in metadatas[chunk_idx] or not metadatas[chunk_idx].get(key):
                                                metadatas[chunk_idx][key] = value
                                        merged_count += 1
                            
                            if merged_count > 0:
                                logger.info(f"批次 {batch_num} - {vector_collection_type}: 合并了 {merged_count}/{len(ids)} 个已存在 chunk 的 metadata")
                        else:
                            logger.debug(f"批次 {batch_num} - {vector_collection_type}: 没有需要查询的 ID")
                    except Exception as query_e:
                        # 集合不存在或查询失败，继续处理（所有 chunk 都是新的）
                        logger.debug(f"批次 {batch_num} - {vector_collection_type}: 查询已存在的 chunk 时出错: {query_e}，将作为新 chunk 处理")
                except Exception as e:
                    logger.warning(f"批次 {batch_num} - {vector_collection_type}: 合并已存在 metadata 时出错: {e}")
                    continue
            
            # 第三步：批量生成 SPLADE 向量（只对没有 splade_vectors 的 chunk）
            if self.indexer.config.enable_sparse_encoding and self.indexer.sparse_encoder:
                from .encoders.sparse_encoder import SPLADEEncoder
                if isinstance(self.indexer.sparse_encoder.encoder, SPLADEEncoder):
                    logger.info(f"批次 {batch_num}: 第三步 - 批量生成 SPLADE 向量...")
                    for vector_collection_type, data in all_chunks_data.items():
                        try:
                            chunk_info_list = data['chunk_info_list']
                            metadatas = data['metadatas']
                        
                            # 批量处理所有 chunk 的 SPLADE 编码（只处理没有 splade_vectors 的 chunk）
                            splade_max_length = 512
                            all_splade_sub_chunks = []  # 所有需要编码的子块
                            chunk_to_subchunks_map = []  # 记录每个 chunk 对应的子块索引范围
                            
                            for chunk_info in tqdm(chunk_info_list, desc=f"批次{batch_num}-{vector_collection_type} SPLADE", unit="chunk", leave=False):
                                chunk_idx = chunk_info['chunk_idx']
                                
                                # 如果已有 splade_vectors，跳过编码
                                if metadatas[chunk_idx].get('splade_vectors'):
                                    continue
                                
                                chunk_text = chunk_info['chunk_text']
                                
                                # 检查 token 长度
                                chunk_tokens = self.indexer._count_tokens(chunk_text)
                            
                                if chunk_tokens <= splade_max_length:
                                    # 短 chunk，直接编码
                                    all_splade_sub_chunks.append(chunk_text)
                                    chunk_to_subchunks_map.append({
                                        'start_idx': len(all_splade_sub_chunks) - 1,
                                        'end_idx': len(all_splade_sub_chunks),
                                        'chunk_idx': chunk_idx
                                    })
                                else:
                                    # 长 chunk，需要切分
                                    import re
                                    sentence_pattern = r'([.!?。！？\n]+)'
                                    sentences = re.split(sentence_pattern, chunk_text)
                                    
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
                                    
                                    # 按句子组合，确保每个SPLADE子块不超过512 tokens
                                    splade_sub_chunks = []
                                    current_sub_chunk = ""
                                    current_sub_tokens = 0
                                    
                                    for sentence in sentence_list:
                                        sentence_tokens = self.indexer._count_tokens(sentence)
                                        
                                        # 如果单个句子就超过SPLADE限制，使用LangChain切分
                                        if sentence_tokens > splade_max_length:
                                            logger.warning(f"单个句子超过SPLADE限制 ({sentence_tokens} > {splade_max_length})，使用LangChain切分")
                                            if current_sub_chunk:
                                                splade_sub_chunks.append(current_sub_chunk)
                                                current_sub_chunk = ""
                                                current_sub_tokens = 0
                                            
                                            # 使用LangChain切分这个长句子
                                            sub_chunks = self.indexer.langchain_splitter.split_text(sentence)
                                            splade_sub_chunks.extend(sub_chunks)
                                            continue
                                        
                                        # 如果当前子块加上这个句子会超过SPLADE限制，保存当前子块，开始新子块
                                        if current_sub_tokens + sentence_tokens > splade_max_length:
                                            if current_sub_chunk:
                                                splade_sub_chunks.append(current_sub_chunk)
                                            current_sub_chunk = sentence
                                            current_sub_tokens = sentence_tokens
                                        else:
                                            # 添加到当前子块
                                            if current_sub_chunk:
                                                current_sub_chunk += " " + sentence
                                            else:
                                                current_sub_chunk = sentence
                                            current_sub_tokens += sentence_tokens
                                    
                                    # 添加最后一个子块
                                    if current_sub_chunk:
                                        splade_sub_chunks.append(current_sub_chunk)
                                    
                                    # 记录这个 chunk 的子块范围
                                    if splade_sub_chunks:
                                        start_idx = len(all_splade_sub_chunks)
                                        all_splade_sub_chunks.extend(splade_sub_chunks)
                                        chunk_to_subchunks_map.append({
                                            'start_idx': start_idx,
                                            'end_idx': len(all_splade_sub_chunks),
                                            'chunk_idx': chunk_idx
                                        })
                                    else:
                                        logger.warning(f"区块 {chunk_idx} 无法切分为SPLADE子块")
                                        chunk_to_subchunks_map.append({
                                            'start_idx': -1,
                                            'end_idx': -1,
                                            'chunk_idx': chunk_idx
                                        })
                            
                            # 批量编码所有 SPLADE 子块（分批处理，避免显存溢出）
                            if all_splade_sub_chunks:
                                # 设置编码批次大小，限制显存占用
                                # 根据实际测试：800 个子块尝试分配 44.85 GiB，显存占用过大
                                # 考虑到模型本身占用和预留空间，设置每批 200 个子块（约 0.3GB + 模型占用）
                                # 确保总显存占用不超过 35GB
                                SPLADE_ENCODE_BATCH_SIZE = 100
                                total_sub_chunks = len(all_splade_sub_chunks)
                                total_encode_batches = (total_sub_chunks + SPLADE_ENCODE_BATCH_SIZE - 1) // SPLADE_ENCODE_BATCH_SIZE
                                logger.info(f"批次 {batch_num} - {vector_collection_type}: 批量编码 {total_sub_chunks} 个 SPLADE 子块（将分 {total_encode_batches} 批处理）...")
                                
                                # 存储所有编码结果
                                splade_vectors_all = []
                                
                                # 先测试编码器是否正常工作（使用第一个子块）
                                if all_splade_sub_chunks:
                                    try:
                                        # logger.debug(f"批次 {batch_num} - {vector_collection_type}: 测试SPLADE编码器（使用第一个子块，长度: {len(all_splade_sub_chunks[0])} 字符）...")
                                        test_result = self.indexer.sparse_encoder.encoder.encode_to_metadata(
                                            [all_splade_sub_chunks[0]], 
                                            use_msgpack=True
                                        )
                                        # logger.debug(f"批次 {batch_num} - {vector_collection_type}: SPLADE编码器测试成功，得到 {len(test_result)} 个向量")
                                    except Exception as test_e:
                                        logger.error(f"批次 {batch_num} - {vector_collection_type}: SPLADE编码器测试失败: {test_e}")
                                        import traceback
                                        logger.error(traceback.format_exc())
                                        raise
                                
                                # 分批编码（使用 tqdm 显示进度）
                                encode_batch_ranges = list(range(0, total_sub_chunks, SPLADE_ENCODE_BATCH_SIZE))
                                # logger.debug(f"批次 {batch_num} - {vector_collection_type}: 开始批量编码，共 {len(encode_batch_ranges)} 批")
                                for encode_batch_start in tqdm(encode_batch_ranges, desc=f"批次{batch_num}-{vector_collection_type} SPLADE编码", unit="批", leave=False):
                                    encode_batch_end = min(encode_batch_start + SPLADE_ENCODE_BATCH_SIZE, total_sub_chunks)
                                    encode_batch = all_splade_sub_chunks[encode_batch_start:encode_batch_end]
                                    sub_batch_num = encode_batch_start // SPLADE_ENCODE_BATCH_SIZE + 1
                                    
                                    try:
                                        # logger.debug(f"批次 {batch_num} - {vector_collection_type}: 开始编码子批次 {sub_batch_num}/{total_encode_batches} ({len(encode_batch)} 个子块, {encode_batch_start+1}-{encode_batch_end}/{total_sub_chunks})")
                                        batch_vectors = self.indexer.sparse_encoder.encoder.encode_to_metadata(
                                            encode_batch, 
                                            use_msgpack=True
                                        )
                                        # logger.debug(f"批次 {batch_num} - {vector_collection_type}: 子批次 {sub_batch_num} 编码完成，得到 {len(batch_vectors)} 个向量")
                                        splade_vectors_all.extend(batch_vectors)
                                        # 每 10 批输出一次进度日志
                                        if sub_batch_num % 10 == 0 or sub_batch_num == total_encode_batches:
                                            logger.info(f"批次 {batch_num} - {vector_collection_type}: SPLADE 编码进度 {sub_batch_num}/{total_encode_batches} 批 ({encode_batch_end}/{total_sub_chunks} 个子块)")
                                    except Exception as encode_e:
                                        logger.warning(f"批次 {batch_num} - {vector_collection_type}: 编码子批次 {sub_batch_num}/{total_encode_batches} 失败: {encode_e}，退回为单个依次处理")
                                        # 批次编码失败，退回为单个依次处理
                                        batch_vectors_fallback = []
                                        for idx, sub_chunk in enumerate(encode_batch):
                                            try:
                                                single_vector = self.indexer.sparse_encoder.encoder.encode_to_metadata(
                                                    [sub_chunk], 
                                                    use_msgpack=True
                                                )
                                                if single_vector and len(single_vector) > 0:
                                                    batch_vectors_fallback.append(single_vector[0])
                                                else:
                                                    batch_vectors_fallback.append(None)
                                                    logger.warning(f"批次 {batch_num} - {vector_collection_type}: 子块 {encode_batch_start + idx + 1} 编码结果为空")
                                            except Exception as single_e:
                                                logger.error(f"批次 {batch_num} - {vector_collection_type}: 子块 {encode_batch_start + idx + 1} 单个编码也失败: {single_e}")
                                                batch_vectors_fallback.append(None)
                                        
                                        splade_vectors_all.extend(batch_vectors_fallback)
                                        logger.info(f"批次 {batch_num} - {vector_collection_type}: 子批次 {sub_batch_num} 单个处理完成，成功 {sum(1 for v in batch_vectors_fallback if v is not None)}/{len(batch_vectors_fallback)} 个")
                                
                                logger.info(f"批次 {batch_num} - {vector_collection_type}: SPLADE 批量编码完成，共编码 {len(splade_vectors_all)} 个向量（成功 {sum(1 for v in splade_vectors_all if v is not None)} 个）")
                                
                                # 将编码结果分配给对应的 metadata
                                logger.info(f"批次 {batch_num} - {vector_collection_type}: 开始将编码结果分配给 {len(chunk_to_subchunks_map)} 个 chunk 的 metadata...")
                                import json
                                encoded_count = 0
                                skipped_count = 0
                                for mapping in tqdm(chunk_to_subchunks_map, desc=f"批次{batch_num}-{vector_collection_type} 分配向量", unit="chunk", leave=False):
                                    chunk_idx = mapping['chunk_idx']
                                    start_idx = mapping['start_idx']
                                    end_idx = mapping['end_idx']
                                    
                                    if start_idx >= 0 and end_idx > start_idx:
                                        # 提取该 chunk 对应的 SPLADE 向量
                                        chunk_splade_vectors = splade_vectors_all[start_idx:end_idx]
                                        # 过滤掉 None（编码失败的子块）
                                        chunk_splade_vectors = [v for v in chunk_splade_vectors if v is not None]
                                        if chunk_splade_vectors:
                                            # 统一存储为splade_vectors（JSON数组字符串）
                                            metadatas[chunk_idx]["splade_vectors"] = json.dumps(
                                                chunk_splade_vectors, 
                                                ensure_ascii=False
                                            )
                                            encoded_count += 1
                                
                                # 统计跳过的数量（已有 splade_vectors 的 chunk）
                                for chunk_idx, meta in enumerate(metadatas):
                                    if meta.get('splade_vectors'):
                                        skipped_count += 1
                                
                                logger.info(f"批次 {batch_num} - {vector_collection_type} SPLADE 向量编码完成: 新编码 {encoded_count} 个 chunk，跳过 {skipped_count} 个已有向量的 chunk，共 {len(metadatas)} 个 chunk")
                            else:
                                # 统计已有 splade_vectors 的数量
                                skipped_count = sum(1 for meta in metadatas if meta.get('splade_vectors'))
                                if skipped_count > 0:
                                    logger.info(f"批次 {batch_num} - {vector_collection_type}: 所有 {skipped_count} 个 chunk 已有 SPLADE 向量，无需编码")
                                else:
                                    logger.warning(f"批次 {batch_num} - {vector_collection_type} 没有需要编码的 SPLADE 子块")
                            
                        except Exception as e:
                            logger.warning(f"批次 {batch_num} - {vector_collection_type}: 批量生成 SPLADE 向量失败: {e}，跳过SPLADE编码")
                            import traceback
                            logger.debug(traceback.format_exc())
                else:
                    logger.warning(f"批次 {batch_num}: 稀疏编码器不是 SPLADE 编码器，将跳过 SPLADE 向量生成")
            
            # 第四步：写入向量库
            logger.info(f"批次 {batch_num}: 第四步 - 写入向量库...")
            for vector_collection_type, data in all_chunks_data.items():
                texts = data['texts']
                metadatas = data['metadatas']
                ids = data['ids']
                
                total_chunks = len(texts)
                logger.info(f"批次 {batch_num} - {vector_collection_type}: 开始写入，共 {total_chunks} 个 chunk")
                
                try:
                    self.vector_store.add_texts(
                        doc_type=vector_collection_type,
                        texts=texts,
                        metadatas=metadatas,
                        ids=ids,
                        db=db,
                        collection_type=db_collection_type
                    )
                    logger.info(f"批次 {batch_num} - {vector_collection_type}: 写入完成，共 {total_chunks} 个 chunk")
                    stats[vector_collection_type] = stats.get(vector_collection_type, 0) + total_chunks
                except Exception as e:
                    logger.error(f"批次 {batch_num} - {vector_collection_type}: 写入失败: {e}")
                    import traceback
                    logger.debug(traceback.format_exc())
                    continue
        
        logger.info(f"文档内证据索引完成，统计: {stats}")
        return stats

