#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文本索引器
将文档索引到向量库中，按 doc_type 分类存储
"""

from typing import List, Dict, Any, Optional
import json
import logging
import hashlib
from tqdm import tqdm

# LangChain imports
# LangChain 1.x 中，文本分割器需要单独安装 langchain-text-splitters 包
try:
    # LangChain 1.x: 使用独立的 langchain-text-splitters 包
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError:
    try:
        # LangChain 1.x: 尝试从 langchain.text_splitters 导入（如果内置）
        from langchain.text_splitters import RecursiveCharacterTextSplitter
    except ImportError:
        try:
            # 兼容 LangChain 0.1.x
            from langchain.text_splitter import RecursiveCharacterTextSplitter
        except ImportError:
            raise ImportError(
                "请安装 langchain-text-splitters: poetry add langchain-text-splitters"
                "\n注意：LangChain 1.x 需要单独安装 langchain-text-splitters 包"
            )

# Transformers for token counting
try:
    from transformers import AutoTokenizer
except ImportError:
    AutoTokenizer = None
    logging.warning("transformers 未安装，无法进行 token 长度检查")

from .vector_store import VectorStore
from .config import RAGConfig
from .encoders import SparseEncoder

logger = logging.getLogger(__name__)


class TextIndexer:
    """文本索引器，负责将文档索引到向量库"""

    def __init__(
        self,
        vector_store: VectorStore,
        config: Optional[RAGConfig] = None
    ):
        """
        初始化文本索引器

        Args:
            vector_store: 向量库管理器
            config: RAG 配置
        """
        self.vector_store = vector_store
        self.config = config or RAGConfig()

        # 初始化稀疏编码器（用于索引阶段生成SPLADE向量）
        # 优化：优先使用 vector_store 中已初始化的 SPLADE 编码器（系统启动时已加载）
        # 注意：如果 enable_sparse_encoding = True，需要初始化 SPLADE 编码器（不管 sparse_retrieval_method 是什么）
        # sparse_retrieval_method 只用于检索时选择使用哪种稀疏检索方法
        self.sparse_encoder = None
        if self.config.enable_sparse_encoding:
            # 优先使用 vector_store 中已初始化的 SPLADE 编码器（系统启动时已加载）
            if hasattr(vector_store, 'splade_encoder_for_indexing') and vector_store.splade_encoder_for_indexing:
                self.sparse_encoder = vector_store.splade_encoder_for_indexing
                logger.debug("使用 vector_store 中已初始化的 SPLADE 编码器（系统启动时已加载）")
            elif (hasattr(vector_store, 'sparse_encoder') and 
                  vector_store.sparse_encoder):
                from .encoders.sparse_encoder import SPLADEEncoder
                if isinstance(vector_store.sparse_encoder.encoder, SPLADEEncoder):
                    # 如果 sparse_encoder 是 SPLADE，也可以使用
                    self.sparse_encoder = vector_store.sparse_encoder
                    logger.debug("使用 vector_store 中的 SPLADE 编码器（sparse_encoder）")
                else:
                    # 如果不是 SPLADE，尝试初始化
                    try:
                        from .encoders import SparseEncoder
                        self.sparse_encoder = SparseEncoder(
                            method="splade",
                            splade_model_path=self.config.splade_model_path,
                            device=self.config.use_device
                        )
                        logger.warning("vector_store 中没有 SPLADE 编码器，为索引阶段初始化新的 SPLADE 编码器（建议在系统启动时加载）")
                    except Exception as e:
                        logger.warning(f"初始化 SPLADE 编码器失败: {e}，索引时将跳过 SPLADE 向量生成")
                        self.sparse_encoder = None
            else:
                # vector_store 中没有，尝试初始化（降级方案）
                try:
                    from .encoders import SparseEncoder
                    self.sparse_encoder = SparseEncoder(
                        method="splade",
                        splade_model_path=self.config.splade_model_path,
                        device=self.config.use_device
                    )
                    logger.warning("vector_store 中没有 SPLADE 编码器，为索引阶段初始化新的 SPLADE 编码器（建议在系统启动时加载）")
                except Exception as e:
                    logger.warning(f"初始化 SPLADE 编码器失败: {e}，索引时将跳过 SPLADE 向量生成")
                    self.sparse_encoder = None

        # 初始化 LangChain 文本切分器（用于 sentence_split 方法）
        self.langchain_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.config.sentence_split_chunk_size,
            chunk_overlap=self.config.sentence_split_overlap,
            length_function=len,
            separators=["\n\n", "\n", "。", ".", "！", "!", "？", "?", "；", ";", " ", ""]
        )

        # 初始化 tokenizer（用于 token 长度检查）
        # 优先从 vector_store.embeddings 中获取已有的 tokenizer，避免重复加载
        self.tokenizer = None
        try:
            # 尝试从 vector_store.embeddings 中获取 tokenizer
            if hasattr(vector_store, 'embeddings') and vector_store.embeddings is not None:
                embeddings = vector_store.embeddings

                # HuggingFaceEmbeddings 通常有 client 属性，其中包含 tokenizer
                if hasattr(embeddings, 'client'):
                    # sentence-transformers 的 SentenceTransformer 对象
                    client = embeddings.client
                    if hasattr(client, 'tokenizer'):
                        self.tokenizer = client.tokenizer
                        logger.debug("从 vector_store.embeddings 获取 tokenizer")
                    elif hasattr(client, '_modules') and 'tokenizer' in client._modules:
                        # 尝试从 _modules 中获取
                        self.tokenizer = client._modules.get('tokenizer')
                        if self.tokenizer:
                            logger.debug("从 vector_store.embeddings.client._modules 获取 tokenizer")

                # 如果还是没有获取到，尝试其他方式
                if self.tokenizer is None and hasattr(embeddings, 'model'):
                    # 某些实现可能有 model 属性
                    model = embeddings.model
                    if hasattr(model, 'tokenizer'):
                        self.tokenizer = model.tokenizer
                        logger.debug("从 vector_store.embeddings.model 获取 tokenizer")

            # 如果从 embeddings 中无法获取，尝试直接加载（降级方案）
            if self.tokenizer is None and AutoTokenizer:
                model_name = None
                if hasattr(vector_store, 'embedding_model_name'):
                    model_name = vector_store.embedding_model_name
                elif self.config.embedding_model_name:
                    model_name = self.config.embedding_model_name

                if model_name:
                    try:
                        # 检查是否是本地路径（modelscope 缓存）
                        import os
                        modelscope_cache = os.path.expanduser("~/.cache/modelscope/hub")
                        potential_path = os.path.join(modelscope_cache, model_name)

                        if os.path.exists(potential_path):
                            # 使用 modelscope 缓存路径
                            self.tokenizer = AutoTokenizer.from_pretrained(
                                potential_path,
                                trust_remote_code=True,
                                local_files_only=True
                            )
                            logger.debug(f"从 modelscope 缓存加载 tokenizer: {potential_path}")
                        else:
                            # 尝试直接加载（可能是本地路径或 HuggingFace 模型）
                            self.tokenizer = AutoTokenizer.from_pretrained(
                                model_name,
                                trust_remote_code=True
                            )
                            logger.debug(f"直接加载 tokenizer: {model_name}")
                    except Exception as e:
                        logger.warning(f"无法加载 tokenizer ({model_name}): {e}，将使用字符长度估算")

            if self.tokenizer is None:
                logger.debug("无法获取或加载 tokenizer，将使用字符长度估算")

        except Exception as e:
            logger.warning(f"初始化 tokenizer 失败: {e}，将使用字符长度估算")

    def _count_tokens(self, text: str) -> int:
        """
        计算文本的 token 数量

        Args:
            text: 输入文本

        Returns:
            token 数量
        """
        if self.tokenizer:
            try:
                tokens = self.tokenizer.encode(text, add_special_tokens=False)
                return len(tokens)
            except Exception as e:
                logger.warning(f"使用 tokenizer 计算 token 数量失败: {e}，使用字符长度估算")

        # 降级：使用字符长度估算（粗略估算：1 token ≈ 4 字符）
        return len(text) // 4

    def _split_text(self, text: str) -> List[str]:
        """
        根据配置的切分方法切分文本

        策略：
        1. 如果token长度 <= max_token_length，不切分，保持文本完整性
        2. 如果超过限制，按句子级别切分，最多能容纳几个句子就保留几个句子

        Args:
            text: 输入文本

        Returns:
            切分后的文本列表
        """
        # 计算文本的token长度
        token_count = self._count_tokens(text)

        if token_count <= self.config.max_token_length:
            # 未超过限制，不切分，保持文本完整性
            logger.debug(f"文本 token 长度 ({token_count}) 未超过限制 ({self.config.max_token_length})，不进行切分")
            return [text]

        # 超过限制，需要按句子级别切分
        logger.warning(
            f"文本 token 长度 ({token_count}) 超过限制 ({self.config.max_token_length})，"
            f"将按句子级别切分"
        )

        # 按句子分割文本（支持中英文）
        import re
        # 句子分隔符：句号、问号、感叹号、换行符等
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

        if not sentence_list:
            # 如果没有句子分隔符，使用LangChain切分器作为降级方案
            logger.warning("无法按句子切分，使用LangChain切分器作为降级方案")
            chunks = self.langchain_splitter.split_text(text)
            logger.info(f"文本被切分为 {len(chunks)} 个块")
            return chunks

        # 按句子组合，确保每个chunk不超过max_token_length
        chunks = []
        current_chunk = ""
        current_tokens = 0

        for sentence in sentence_list:
            sentence_tokens = self._count_tokens(sentence)

            # 如果单个句子就超过限制，需要进一步切分（使用LangChain）
            if sentence_tokens > self.config.max_token_length:
                logger.warning(f"单个句子token长度 ({sentence_tokens}) 超过限制，使用LangChain切分器切分")
                if current_chunk:
                    chunks.append(current_chunk)
                    current_chunk = ""
                    current_tokens = 0

                # 使用LangChain切分这个长句子
                sub_chunks = self.langchain_splitter.split_text(sentence)
                chunks.extend(sub_chunks)
                continue

            # 如果当前chunk加上这个句子会超过限制，保存当前chunk，开始新chunk
            if current_tokens + sentence_tokens > self.config.max_token_length:
                if current_chunk:
                    chunks.append(current_chunk)
                current_chunk = sentence
                current_tokens = sentence_tokens
            else:
                # 添加到当前chunk
                if current_chunk:
                    current_chunk += " " + sentence
                else:
                    current_chunk = sentence
                current_tokens += sentence_tokens

        # 添加最后一个chunk
        if current_chunk:
            chunks.append(current_chunk)

        logger.info(f"文本按句子级别切分为 {len(chunks)} 个块")
        return chunks


    def index_document(
        self,
        doi: str,
        doc_name: str,
        doc_title: str,
        doc_abstract: str,
        doc_type: str,
        extra_metadata: Optional[Dict[str, Any]] = None,
        collection_type: Optional[str] = None,
        evidence_type: str = "doc",
        db: Optional[Any] = None,
        db_collection_type: Optional[str] = None
    ) -> int:
        """
        索引单个文档

        Args:
            doi: DOI
            doc_name: 文档名称
            doc_title: 文档标题
            doc_abstract: 文档摘要（段落文本）
            doc_type: 文档类型（原始类型，如 "Reliable research"）
            extra_metadata: 额外的元信息字典（可选）
            collection_type: 向量库分类类型（如 "PICO"、"PI-Co"、"PCC"），如果为 None 则使用 doc_type
            evidence_type: 证据类型（"doc" 或 "evidence"），用于向量库分类，默认为 "doc"

        Returns:
            索引的句子数量
        """
        # 确定用于向量库分类的类型：{evidence_type}_{analysis_type}
        # 如果 collection_type 为 None，则使用 doc_type
        analysis_type = collection_type or doc_type
        # 生成向量库分类类型：{evidence_type}_{analysis_type}
        vector_collection_type = f"{evidence_type}_{analysis_type}"

        if not doc_abstract or not doc_abstract.strip():
            logger.warning(f"文档 {doc_name} 的摘要为空，跳过索引")
            return 0

        # 根据配置的切分方法切分文本
        chunks = self._split_text(doc_abstract)

        if not chunks:
            logger.warning(f"文档 {doc_name} 未能切分出文本块，跳过索引")
            return 0

        # 确定区块粒度类型：如果进行了切分（chunks长度>1），使用"sentence"，否则使用"paragraph"
        chunk_granularity = "sentence" if len(chunks) > 1 else "paragraph"

        # 准备文本、元数据和 ID
        texts = []
        metadatas = []
        ids = []

        # 段落索引：同一个文档的所有 chunk 都属于同一个段落，段落索引为 0
        # 如果未来需要支持多段落文档，可以在这里添加段落识别逻辑
        paragraph_index = 0

        for idx, chunk in enumerate(chunks):
            texts.append(chunk)

            # 基础元数据（确保所有字段都是 ChromaDB 支持的基本类型，以便支持 where 查询）
            metadata = {
                "doi": str(doi) if doi else "",  # 确保是字符串类型，支持 where 查询
                "doc_name": str(doc_name) if doc_name else "",  # 确保是字符串类型
                "doc_title": str(doc_title) if doc_title else "",  # 确保是字符串类型
                "doc_type": str(doc_type) if doc_type else "",  # 确保是字符串类型
                "paragraph_index": paragraph_index,  # 段落索引
                "chunk_index": idx,  # 区块在段落内的索引（用于排序合并）
                "chunk_granularity": chunk_granularity,  # 区块粒度：paragraph 或 sentence（根据是否切分）
            }

            # 添加额外的元信息（如果提供）
            if extra_metadata:
                for key, value in extra_metadata.items():
                    # 跳过已存在的字段，避免覆盖
                    if key not in metadata:
                        # ChromaDB 只支持基本类型（str, int, float, bool），不支持列表和字典
                        if isinstance(value, list):
                            # 将列表转换为 JSON 字符串
                            metadata[key] = json.dumps(value, ensure_ascii=False)
                        elif isinstance(value, dict):
                            # 将字典转换为 JSON 字符串
                            metadata[key] = json.dumps(value, ensure_ascii=False)
                        elif isinstance(value, (str, int, float, bool, type(None))):
                            metadata[key] = value
                        else:
                            # 其他类型转换为字符串
                            metadata[key] = str(value)

            # 如果启用稀疏编码且使用SPLADE，生成SPLADE向量并添加到元数据（统一使用msgpack和数组格式）
            if self.config.enable_sparse_encoding:
                self._add_splade_vectors_to_metadata(metadata, chunk, idx, use_msgpack=True)

            metadatas.append(metadata)

            # 生成唯一 ID（使用向量库分类类型和区块文本的hash值）
            # 格式：{vector_collection_type}_{hashid}
            chunk_hash = hashlib.md5(chunk.encode('utf-8')).hexdigest()
            doc_id = f"{vector_collection_type}_{chunk_hash}"
            ids.append(doc_id)

        # 添加到向量库（使用 collection_type 作为向量库分类依据）
        # 如果提供了db和db_collection_type，则同步到数据库
        self.vector_store.add_texts(
            doc_type=vector_collection_type,  # 使用 collection_type 作为向量库分类
            texts=texts,
            metadatas=metadatas,
            ids=ids,
            db=db,
            collection_type=db_collection_type
        )

        logger.info(
            f"索引文档: {doc_name} (类型: {doc_type}), "
            f"DOI: {doi}, 区块数: {len(texts)}"
        )

        return len(texts)

    def _add_splade_vectors_to_metadata(self, metadata: Dict[str, Any], chunk: str, chunk_idx: int, use_msgpack: bool = True):
        """
        为chunk生成SPLADE向量并添加到metadata
        
        优化：统一使用splade_vectors（JSON数组字符串），即使只有一个向量也存储为数组格式

        注意：一个BGE-m3区块（max_token_length=8192）可能需要多个SPLADE子区块（max_seq_length=512）

        Args:
            metadata: 元数据字典（会被修改）
            chunk: 文本块
            chunk_idx: 区块索引（用于日志）
            use_msgpack: 是否使用msgpack编码（默认True）
        """
        # 检查是否启用稀疏编码
        # 只要 enable_sparse_encoding = True，就生成 SPLADE 向量（不管 sparse_retrieval_method 是什么）
        # sparse_retrieval_method 只用于检索时选择使用哪种稀疏检索方法
        if not self.config.enable_sparse_encoding:
            return
        
        # 检查是否启用稀疏编码
        if not self.config.enable_sparse_encoding:
            return
        
        # 需要 SPLADE 编码器存在
        if not self.sparse_encoder:
            logger.warning("SPLADE 编码器未初始化，将跳过 SPLADE 向量生成")
            return
        
        # 检查编码器是否是 SPLADE 编码器
        from .encoders.sparse_encoder import SPLADEEncoder
        if not isinstance(self.sparse_encoder.encoder, SPLADEEncoder):
            logger.warning("稀疏编码器不是 SPLADE 编码器，将跳过 SPLADE 向量生成")
            # 尝试重新初始化 SPLADE 编码器
            try:
                from .encoders import SparseEncoder
                self.sparse_encoder = SparseEncoder(
                    method="splade",
                    splade_model_path=self.config.splade_model_path,
                    device=self.config.use_device
                )
                logger.info("重新初始化 SPLADE 编码器成功")
            except Exception as e:
                logger.warning(f"重新初始化 SPLADE 编码器失败: {e}，将跳过 SPLADE 向量生成")
                return

        try:
            # SPLADE的max_seq_length是512，需要将chunk切分为多个子块
            splade_max_length = 512
            chunk_tokens = self._count_tokens(chunk)

            if chunk_tokens <= splade_max_length:
                # 如果chunk长度在SPLADE限制内，直接编码（统一使用msgpack）
                splade_vectors = self.sparse_encoder.encoder.encode_to_metadata([chunk], use_msgpack=use_msgpack)
                if splade_vectors:
                    # 统一存储为splade_vectors（JSON数组字符串），即使只有一个向量
                    metadata["splade_vectors"] = json.dumps(splade_vectors, ensure_ascii=False)
                    logger.debug(f"区块 {chunk_idx} 生成了 1 个SPLADE向量（统一存储为数组格式）")
            else:
                # 如果chunk超过SPLADE限制，需要切分为多个子块
                # 按句子级别切分，确保每个子块不超过512 tokens
                import re
                sentence_pattern = r'([.!?。！？\n]+)'
                sentences = re.split(sentence_pattern, chunk)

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
                    sentence_tokens = self._count_tokens(sentence)

                    # 如果单个句子就超过SPLADE限制，使用LangChain切分
                    if sentence_tokens > splade_max_length:
                        logger.warning(f"单个句子超过SPLADE限制 ({sentence_tokens} > {splade_max_length})，使用LangChain切分")
                        if current_sub_chunk:
                            splade_sub_chunks.append(current_sub_chunk)
                            current_sub_chunk = ""
                            current_sub_tokens = 0

                        # 使用LangChain切分这个长句子
                        sub_chunks = self.langchain_splitter.split_text(sentence)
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

                # 对每个SPLADE子块进行编码（统一使用msgpack）
                if splade_sub_chunks:
                    splade_vectors = self.sparse_encoder.encoder.encode_to_metadata(splade_sub_chunks, use_msgpack=use_msgpack)
                    # 统一存储为splade_vectors（JSON数组字符串）
                    if splade_vectors:
                        metadata["splade_vectors"] = json.dumps(splade_vectors, ensure_ascii=False)
                        logger.debug(f"区块 {chunk_idx} 生成了 {len(splade_vectors)} 个SPLADE子向量（统一存储为数组格式）")
                else:
                    logger.warning(f"区块 {chunk_idx} 无法切分为SPLADE子块")

        except Exception as e:
            logger.warning(f"生成SPLADE向量失败（chunk {chunk_idx}）: {e}，跳过SPLADE编码")
            import traceback
            logger.debug(traceback.format_exc())

    def _prepare_document_metadata(
        self,
        doc: Dict[str, Any],
        collection_type_field: str,
        default_evidence_type: str
    ) -> tuple[Optional[str], str, Dict[str, Any]]:
        """
        准备文档的元数据信息（提取公共逻辑）

        Args:
            doc: 文档字典
            collection_type_field: 用于向量库分类的字段名
            default_evidence_type: 默认证据类型

        Returns:
            (collection_type, evidence_type, extra_metadata)
        """
        # 获取向量库分类类型（优先使用指定字段，否则使用 analysis_type）
        collection_type = doc.get(collection_type_field)
        if not collection_type:
            collection_type = doc.get('analysis_type')
            if collection_type:
                logger.warning(f"文档缺少 {collection_type_field}，使用 analysis_type 作为向量库分类: {collection_type}")

        # 获取证据类型（优先使用文档中的，否则使用参数默认值）
        doc_evidence_type = doc.get('evidence_type', default_evidence_type)
        # 支持多种证据类型：doc, evidence, summary 等
        valid_evidence_types = ["doc", "evidence", "summary", "review", "guideline","research"]
        if doc_evidence_type not in valid_evidence_types:
            logger.warning(f"文档的 evidence_type ({doc_evidence_type}) 不在标准列表中 {valid_evidence_types}，但允许使用")
            # 不再强制使用默认值，允许自定义的 evidence_type（如 "summary"）
            # 这样可以支持更多类型的文档索引

        # 提取额外元信息（排除必需字段和 collection_type_field）
        required_fields = ['doi', 'doc_name', 'doc_title', 'doc_abstract', 'doc_type']
        excluded_fields = required_fields + [collection_type_field, 'evidence_type']
        extra_metadata = {
            key: value for key, value in doc.items()
            if key not in excluded_fields
        }

        # 确保 analysis_type 在元数据中（如果存在）
        if collection_type_field in doc and collection_type_field not in extra_metadata:
            extra_metadata[collection_type_field] = doc[collection_type_field]

        # 确保 evidence_type 在元数据中
        if 'evidence_type' not in extra_metadata:
            extra_metadata['evidence_type'] = doc_evidence_type

        return collection_type, doc_evidence_type, extra_metadata

    def index_documents(
        self,
        documents: List[Dict[str, Any]],
        collection_type_field: str = 'analysis_type',
        evidence_type: str = "doc",
        db: Optional[Any] = None,
        db_collection_type: Optional[str] = None
    ) -> Dict[str, int]:
        """
        批量索引文档

        Args:
            documents: 文档列表，每个文档包含：
                - doi: DOI（必需）
                - doc_name: 文档名称（必需）
                - doc_title: 文档标题（必需）
                - doc_abstract: 文档摘要（必需）
                - doc_type: 文档类型（必需，原始类型如 "Reliable research"）
                - analysis_type: 分析类型（可选，用于向量库分类，如 "PICO"、"PI-Co"、"PCC"）
                - evidence_type: 证据类型（可选，用于向量库分类，如 "doc"、"evidence"），如果文档中未指定则使用参数值
                - 其他字段：作为额外元信息存储（如 paper_index, published, publication_types 等）
            collection_type_field: 用于向量库分类的字段名（默认: 'analysis_type'）
            evidence_type: 默认证据类型（"doc" 或 "evidence"），如果文档中未指定则使用此值
            db: 数据库会话（可选，用于同步vector_collections和vector_collection_chunks）
            db_collection_type: 数据库集合类型（"证据级索引" 或 "文档级索引"），用于数据库记录

        Returns:
            每个 collection_type 索引的句子数量统计
        """
        stats = {}
        required_fields = ['doi', 'doc_name', 'doc_title', 'doc_abstract', 'doc_type']

        # 使用 tqdm 显示索引进度
        for doc in tqdm(documents, desc="索引文档", unit="文档"):
            try:
                # 验证必需字段
                for field in required_fields:
                    if field not in doc:
                        raise ValueError(f"文档缺少必需字段: {field}")

                # 准备元数据信息（提取公共逻辑）
                collection_type, doc_evidence_type, extra_metadata = self._prepare_document_metadata(
                    doc, collection_type_field, evidence_type
                )

                if not collection_type:
                    logger.warning(f"文档缺少有效的分类类型，跳过: {doc.get('doc_name', 'Unknown')}")
                    continue

                # 索引文档
                sentence_count = self.index_document(
                    doi=doc['doi'],
                    doc_name=doc['doc_name'],
                    doc_title=doc['doc_title'],
                    doc_abstract=doc['doc_abstract'],
                    doc_type=doc['doc_type'],  # 原始 doc_type
                    extra_metadata=extra_metadata if extra_metadata else None,
                    collection_type=collection_type,  # 用于向量库分类（analysis_type）
                    evidence_type=doc_evidence_type,  # 证据类型
                    db=db,
                    db_collection_type=db_collection_type
                )

                # 更新统计（使用完整的向量库分类类型：{evidence_type}_{analysis_type}）
                vector_collection_type = f"{doc_evidence_type}_{collection_type}"
                stats[vector_collection_type] = stats.get(vector_collection_type, 0) + sentence_count

            except Exception as e:
                logger.error(f"索引文档失败: {doc.get('doc_name', 'Unknown')}, 错误: {e}")
                continue

        logger.info(f"批量索引完成，统计: {stats}")
        return stats

    def index_from_text_format(
        self,
        text_lines: List[str]
    ) -> Dict[str, int]:
        """
        从文本格式索引文档
        文本格式：每行一个文档，格式为：
        DOI\tdoc_name\tdoc_title\tdoc_abstract\tdoc_type

        Args:
            text_lines: 文本行列表

        Returns:
            每个 doc_type 索引的句子数量统计
        """
        documents = []

        for line_idx, line in enumerate(text_lines):
            line = line.strip()
            if not line:
                continue

            try:
                # 按制表符或逗号分割
                parts = line.split('\t')
                if len(parts) < 5:
                    parts = line.split(',')

                if len(parts) < 5:
                    logger.warning(f"第 {line_idx + 1} 行格式不正确，跳过")
                    continue

                doc = {
                    'doi': parts[0].strip(),
                    'doc_name': parts[1].strip(),
                    'doc_title': parts[2].strip(),
                    'doc_abstract': parts[3].strip(),
                    'doc_type': parts[4].strip()
                }

                documents.append(doc)

            except Exception as e:
                logger.error(f"解析第 {line_idx + 1} 行失败: {e}")
                continue

        return self.index_documents(documents)

