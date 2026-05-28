"""
稀疏编码器

管理稀疏编码（BM25和SPLADE），提供统一的接口
"""
from typing import List, Any, Optional, Dict
import json
import logging
import numpy as np
from rank_bm25 import BM25Okapi

# 优化：使用msgpack替代JSON（更紧凑、更快）
try:
    import msgpack
    MSGPACK_AVAILABLE = True
except ImportError:
    MSGPACK_AVAILABLE = False

from .base_encoder import BaseEncoder

logger = logging.getLogger(__name__)

# 在logger初始化后输出警告
if not MSGPACK_AVAILABLE:
    logger.warning("msgpack未安装，将使用JSON存储SPLADE向量。建议安装msgpack以获得更好的性能：pip install msgpack")


class BM25Encoder(BaseEncoder):
    """
    BM25编码器
    
    基于文本动态计算BM25分数，不需要预编码
    """
    
    def __init__(self):
        """初始化BM25编码器"""
        pass
    
    def encode(self, texts: List[str]) -> List[Any]:
        """
        BM25不需要预编码，返回空列表
        
        Args:
            texts: 文本列表
            
        Returns:
            空列表（BM25不需要预编码）
        """
        return []
    
    def calculate_similarity(
        self,
        query_vector: Any,
        doc_vectors: List[Any]
    ) -> List[float]:
        """
        BM25不使用向量计算，应该使用calculate_similarity_from_text
        
        Args:
            query_vector: 未使用
            doc_vectors: 未使用
            
        Returns:
            空列表
        """
        logger.warning("BM25Encoder.calculate_similarity 不应直接调用，请使用 calculate_similarity_from_text")
        return []
    
    def calculate_similarity_from_text(
        self,
        query_text: str,
        doc_texts: List[str]
    ) -> List[float]:
        """
        从文本计算BM25相似度
        
        Args:
            query_text: 查询文本
            doc_texts: 文档文本列表
            
        Returns:
            BM25分数列表
        """
        if not doc_texts:
            return []
        
        # 分词
        tokenized_docs = [self._tokenize(doc) for doc in doc_texts]
        tokenized_query = self._tokenize(query_text)
        
        # 构建BM25索引
        bm25 = BM25Okapi(tokenized_docs)
        
        # 计算分数
        scores = bm25.get_scores(tokenized_query)
        
        # 归一化到0-1范围（BM25分数可能为负或很大）
        # 使用sigmoid函数进行归一化
        normalized_scores = 1 / (1 + np.exp(-scores / 10))
        
        return normalized_scores.tolist()
    
    def _tokenize(self, text: str) -> List[str]:
        """简单的文本分词"""
        # 移除标点符号，转换为小写，按空格分割
        import re
        text = re.sub(r'[^\w\s]', ' ', text.lower())
        return text.split()


class SPLADEEncoder(BaseEncoder):
    """
    SPLADE编码器
    
    使用SPLADE模型进行稀疏编码
    """
    
    def __init__(self, model_path: Optional[str] = None, device: str = "cpu"):
        """
        初始化SPLADE编码器
        
        Args:
            model_path: SPLADE模型路径（可选，如果为None则使用默认模型）
            device: 设备类型（cpu或cuda）
        """
        self.model_path = model_path
        self.device = device
        self.model = None
        self.tokenizer = None
        self._load_model()
    
    def _load_model(self):
        """加载SPLADE模型"""
        try:
            from transformers import AutoModelForMaskedLM, AutoTokenizer
            import torch
            
            # 默认使用naver/splade-v3
            model_name = self.model_path or "naver/splade-v3"
            
            logger.info(f"正在加载SPLADE模型: {model_name}")
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForMaskedLM.from_pretrained(model_name)
            self.model.eval()
            
            # 确定实际使用的设备
            if self.device == "cuda" and torch.cuda.is_available():
                self.model = self.model.cuda()
                self.actual_device = torch.device("cuda")
                actual_device_str = f"CUDA (GPU {torch.cuda.current_device()})"
            else:
                self.actual_device = torch.device("cpu")
                actual_device_str = "CPU"
                if self.device == "cuda":
                    logger.warning("请求使用CUDA但CUDA不可用，将使用CPU")
            
            logger.info(f"SPLADE模型加载完成，使用设备: {actual_device_str}")
            
        except ImportError:
            logger.error("transformers库未安装，无法使用SPLADE编码器")
            raise
        except Exception as e:
            logger.error(f"加载SPLADE模型失败: {e}")
            raise
    
    def encode(self, texts: List[str]) -> List[Any]:
        """
        使用SPLADE编码文本为稀疏向量
        
        Args:
            texts: 文本列表
            
        Returns:
            SPLADE稀疏向量列表（每个向量是一个字典，键为token_id，值为权重）
        """
        if not self.model or not self.tokenizer:
            raise ValueError("SPLADE模型未初始化")
        
        import torch
        
        # 编码文本
        try:
            encoded = self.tokenizer(
                texts,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt"
            )
        except Exception as e:
            logger.error(f"SPLADE tokenization失败: {e}")
            raise
        
        # 将输入移到模型所在的设备
        # 在CPU环境下，tensor默认在CPU上，不需要移动
        # 在GPU环境下，需要移动到GPU
        try:
            if self.device == "cuda" and torch.cuda.is_available():
                encoded = {k: v.cuda() for k, v in encoded.items()}
            # CPU环境下，tensor已经在CPU上，不需要移动
        except Exception as e:
            logger.error(f"SPLADE 移动tensor到设备失败: {e}")
            raise
        
        # 获取SPLADE稀疏向量
        try:
            # logger.debug(f"SPLADE encode: 开始模型推理，输入批次大小: {len(texts)}")
            with torch.no_grad():
                outputs = self.model(**encoded)
                # logger.debug(f"SPLADE encode: 模型推理完成，输出形状: {outputs.logits.shape}")
                # SPLADE使用ReLU激活，只保留正权重
                sparse_vectors = torch.clamp(outputs.logits, min=0)
                # logger.debug(f"SPLADE encode: ReLU激活完成，稀疏向量形状: {sparse_vectors.shape}")
                
                # SPLADE标准做法：对每个文本的所有序列位置取最大值
                # 输出形状: (batch, seq_length, vocab_size) -> (batch, vocab_size)
                if sparse_vectors.ndim == 3:
                    # 在序列维度上取最大值，得到每个词汇的最大权重
                    sparse_vectors = torch.max(sparse_vectors, dim=1)[0]
                    # logger.debug(f"SPLADE encode: 序列维度最大值聚合完成，新形状: {sparse_vectors.shape}")
        except Exception as e:
            logger.error(f"SPLADE 模型推理失败: {e}")
            import traceback
            logger.error(traceback.format_exc())
            raise
        
        # 如果是GPU，先同步确保计算完成
        if self.device == "cuda" and torch.cuda.is_available():
            try:
                torch.cuda.synchronize()
            except Exception as e:
                logger.warning(f"SPLADE GPU同步失败: {e}，继续处理")
        
        # 转换为CPU并转换为字典格式（token_id -> weight）
        # 注意：如果已经在CPU上，.cpu() 是空操作，不会影响性能
        try:
            # logger.debug(f"SPLADE encode: 开始转换为numpy，形状: {sparse_vectors.shape}")
            sparse_vectors = sparse_vectors.cpu().numpy()
            # logger.debug(f"SPLADE encode: numpy转换完成，形状: {sparse_vectors.shape}")
        except Exception as e:
            logger.error(f"SPLADE 转换为numpy失败: {e}")
            raise
        
        # logger.debug(f"SPLADE encode: 开始转换为稀疏字典格式，共 {len(sparse_vectors)} 个向量")
        result = []
        for vec_idx, vec in enumerate(sparse_vectors):
            # 转换为稀疏字典格式
            # 优化：使用numpy向量化操作，只处理非零元素，大幅提升性能
            sparse_dict = {}
            # 确保 vec 是一维数组
            vec_flat = vec.flatten() if vec.ndim > 1 else vec
            
            # 使用numpy的nonzero找到所有非零元素的索引
            # 这比遍历所有元素快得多
            nonzero_indices = np.nonzero(vec_flat)[0]
            nonzero_values = vec_flat[nonzero_indices]
            
            # 批量转换为字典（只处理非零元素）
            for idx, token_id in enumerate(nonzero_indices):
                weight = nonzero_values[idx]
                # 安全地将 numpy 标量转换为 Python float
                try:
                    weight_scalar = float(weight)
                    if weight_scalar > 0:
                        sparse_dict[int(token_id)] = weight_scalar
                except (ValueError, TypeError, AttributeError) as e:
                    # 如果转换失败，跳过这个权重
                    logger.debug(f"跳过无效的权重值: {weight} (类型: {type(weight)}), 错误: {e}")
                    continue
            
            result.append(sparse_dict)
            # if vec_idx == 0:
            #     logger.debug(f"SPLADE encode: 第一个向量转换完成，稀疏字典大小: {len(sparse_dict)}，总元素数: {len(vec_flat)}，非零元素数: {len(nonzero_indices)}")
        
        # logger.debug(f"SPLADE encode: 所有向量转换完成，共 {len(result)} 个结果")
        return result
    
    def calculate_similarity(
        self,
        query_vector: Any,
        doc_vectors: List[Any]
    ) -> List[float]:
        """
        计算SPLADE稀疏向量的相似度（点积）
        
        标准实现：使用点积计算相似度，符合 Milvus 等向量库的规范
        - 点积本身就是一个有效的相似度分数（值越大表示越相似）
        - 不进行归一化，保持分数的原始相对关系
        - 如果需要归一化，应该在混合检索时统一处理
        
        Args:
            query_vector: 查询SPLADE稀疏向量（字典格式）
            doc_vectors: 文档SPLADE稀疏向量列表（字典格式）
            
        Returns:
            相似度分数列表（点积值，未归一化）
        """
        if not doc_vectors:
            return []
        
        scores = []
        for doc_vec in doc_vectors:
            # 计算稀疏向量的点积（标准方法）
            score = self._sparse_dot_product(query_vector, doc_vec)
            scores.append(score)
        
        # 不进行归一化，直接返回点积值
        # 这样符合 Milvus 等向量库的标准做法
        # 如果需要归一化，应该在混合检索时统一处理（例如使用 min-max 归一化或 z-score 归一化）
        return scores
    
    def _sparse_dot_product(self, vec1: Dict[int, float], vec2: Dict[int, float]) -> float:
        """
        计算两个稀疏向量的点积
        
        Args:
            vec1: 第一个稀疏向量（字典格式）
            vec2: 第二个稀疏向量（字典格式）
            
        Returns:
            点积结果
        """
        # 只计算共同token的点积
        common_tokens = set(vec1.keys()) & set(vec2.keys())
        dot_product = sum(vec1[token_id] * vec2[token_id] for token_id in common_tokens)
        return dot_product
    
    def encode_to_metadata(self, texts: List[str], use_msgpack: bool = True) -> List[str]:
        """
        编码文本并将结果转换为可存储到metadata的字符串
        
        优化：统一使用msgpack（更紧凑、更快），如果不可用则回退到JSON
        
        Args:
            texts: 文本列表
            use_msgpack: 是否使用msgpack（默认True，如果msgpack不可用则自动回退到JSON）
            
        Returns:
            字符串列表（每个字符串代表一个SPLADE稀疏向量，msgpack或JSON格式）
            注意：返回的列表会被统一存储为JSON数组字符串到splade_vectors字段
        """
        if not texts:
            return []
        
        # logger.debug(f"SPLADE encode_to_metadata: 开始编码 {len(texts)} 个文本")
        try:
            sparse_vectors = self.encode(texts)
            # logger.debug(f"SPLADE encode_to_metadata: encode完成，得到 {len(sparse_vectors)} 个向量")
        except Exception as e:
            logger.error(f"SPLADE encode_to_metadata: encode失败: {e}")
            import traceback
            logger.error(traceback.format_exc())
            raise
        
        if use_msgpack and MSGPACK_AVAILABLE:
            # 统一使用msgpack：更紧凑（减少约50%存储空间），更快
            # logger.debug(f"SPLADE encode_to_metadata: 开始转换为msgpack格式，共 {len(sparse_vectors)} 个向量")
            result = []
            for idx, vec in enumerate(sparse_vectors):
                try:
                    # msgpack需要将字典转换为bytes，然后编码为base64字符串以便存储到metadata
                    import base64
                    packed = msgpack.packb(vec, use_bin_type=True)
                    encoded = base64.b64encode(packed).decode('utf-8')
                    # 添加前缀标识为msgpack格式
                    result.append(f"msgpack:{encoded}")
                    # if idx == 0:
                    #     logger.debug(f"SPLADE encode_to_metadata: 第一个向量转换成功，向量大小: {len(vec)}")
                except Exception as e:
                    logger.error(f"SPLADE encode_to_metadata: 向量 {idx} 转换失败: {e}")
                    raise
            # logger.debug(f"SPLADE encode_to_metadata: msgpack转换完成，共 {len(result)} 个结果")
            return result
        else:
            # 回退到JSON
            # logger.debug(f"SPLADE encode_to_metadata: 使用JSON格式，共 {len(sparse_vectors)} 个向量")
            return [json.dumps(vec) for vec in sparse_vectors]
    
    def decode_from_metadata(self, metadata_strings: List[str]) -> List[Dict[int, float]]:
        """
        从metadata字符串解码SPLADE稀疏向量
        
        优化：自动检测msgpack或JSON格式
        
        Args:
            metadata_strings: 字符串列表（可能是msgpack或JSON格式）
            
        Returns:
            SPLADE稀疏向量列表
        """
        result = []
        for meta_str in metadata_strings:
            try:
                if meta_str.startswith("msgpack:") and MSGPACK_AVAILABLE:
                    # msgpack格式
                    import base64
                    encoded = meta_str[8:]  # 移除"msgpack:"前缀
                    packed = base64.b64decode(encoded)
                    vec = msgpack.unpackb(packed, raw=False, strict_map_key=False)
                    # 确保键是整数
                    vec = {int(k): float(v) for k, v in vec.items()}
                    result.append(vec)
                else:
                    # JSON格式（向后兼容）
                    vec = json.loads(meta_str)
                    # 确保键是整数
                    vec = {int(k): float(v) for k, v in vec.items()}
                    result.append(vec)
            except (json.JSONDecodeError, ValueError, TypeError, Exception) as e:
                logger.warning(f"解析SPLADE向量失败: {e}，使用空向量")
                result.append({})
        return result


class SparseEncoder:
    """
    稀疏编码器管理器
    
    根据配置选择使用BM25或SPLADE
    """
    
    def __init__(
        self,
        method: str = "bm25",
        splade_model_path: Optional[str] = None,
        device: str = "cpu"
    ):
        """
        初始化稀疏编码器管理器
        
        Args:
            method: 稀疏检索方法（"bm25" 或 "splade"）
            splade_model_path: SPLADE模型路径（仅当method="splade"时使用）
            device: 设备类型（仅当method="splade"时使用）
        """
        self.method = method.lower()
        
        if self.method == "bm25":
            self.encoder = BM25Encoder()
        elif self.method == "splade":
            self.encoder = SPLADEEncoder(model_path=splade_model_path, device=device)
        else:
            raise ValueError(f"不支持的稀疏检索方法: {method}，支持的方法: bm25, splade")
        
        logger.info(f"稀疏编码器初始化完成，方法: {self.method}")
    
    def calculate_similarity_from_text(
        self,
        query_text: str,
        doc_texts: List[str],
        doc_vectors: Optional[List[Any]] = None
    ) -> List[float]:
        """
        从文本计算稀疏相似度
        
        Args:
            query_text: 查询文本
            doc_texts: 文档文本列表
            doc_vectors: 文档的预编码向量（仅当使用SPLADE时，从metadata提取）
            
        Returns:
            相似度分数列表
        """
        if self.method == "bm25":
            return self.encoder.calculate_similarity_from_text(query_text, doc_texts)
        elif self.method == "splade":
            # 如果提供了预编码向量，使用它们；否则重新编码
            if doc_vectors:
                # 对查询文本进行编码
                query_vector = self.encoder.encode([query_text])[0]
                return self.encoder.calculate_similarity(query_vector, doc_vectors)
            else:
                # 重新编码所有文本（效率较低，但兼容）
                query_vector = self.encoder.encode([query_text])[0]
                doc_vectors = self.encoder.encode(doc_texts)
                return self.encoder.calculate_similarity(query_vector, doc_vectors)
        else:
            raise ValueError(f"不支持的稀疏检索方法: {self.method}")

