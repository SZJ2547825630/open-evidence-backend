"""
RAG 相关的 Pydantic Schemas
用于数据验证和 API 响应
"""
from datetime import datetime
from typing import Optional, List, Dict, Any, Union
from pydantic import BaseModel, Field
from enum import Enum

class AnalysisType(str, Enum):
    """分析类型枚举"""
    PICO = "PICO"
    PI_Co = "PI-Co"
    PCC = "PCC"

class SearchType(str, Enum):
    """检索类型枚举"""
    research = "research"
    summary = "summary"
    guideline = "guideline"

class ResultType(str, Enum):
    """结果类型枚举"""
    extraction = "extraction"
    rewrite = "rewrite"

# --- 1. ArticlesMetadata (文献元数据) ---

class ArticlesMetadataBase(BaseModel):
    """文献元数据基础 Schema"""
    paper_index: str = Field(..., description="论文索引号 (PMID)")
    title: str = Field(..., description="论文标题")
    abstract: Optional[str] = Field(None, description="摘要内容")
    doi: str = Field(..., description="数字对象标识符")
    doc_name: Optional[str] = Field(None, description="文档文件路径")
    doc_type: str = Field(..., description="文档类型")
    analysis_type: AnalysisType = Field(..., description="分析类型")
    published: Optional[str] = Field(None, description="发布日期字符串")
    authors: Optional[List[str]] = Field([], description="作者列表")
    publication_types: Optional[List[str]] = Field([], description="发表类型列表")

class ArticlesMetadataCreate(ArticlesMetadataBase):
    """创建文献请求 Schema (继承自 Base)"""
    pass

class ArticlesMetadataUpdate(BaseModel):
    """更新文献请求 Schema (字段均为可选)"""
    title: Optional[str] = None
    abstract: Optional[str] = None
    authors: Optional[List[str]] = None

class ArticlesMetadata(ArticlesMetadataBase):
    """文献元数据响应 Schema (包含数据库ID和时间)"""
    id: int
    created_at: datetime
    updated_at: datetime

    class Config:
        from_attributes = True


# --- 2. QueryExtraction (查询抽取) ---

class QueryExtractionBase(BaseModel):
    """查询抽取基础 Schema"""
    query_hash: str = Field(..., description="查询文本的MD5哈希")
    query_text: str = Field(..., description="原始查询文本")
    analysis_type: AnalysisType
    result_type: ResultType
    extraction_result: Optional[Dict[str, Any]] = Field(None, description="结构化抽取结果JSON")
    rewrite_result: Optional[str] = Field(None, description="重写后的查询文本")

class QueryExtractionCreate(QueryExtractionBase):
    """创建查询抽取记录 Schema"""
    pass

class QueryExtraction(QueryExtractionBase):
    """查询抽取响应 Schema"""
    id: int
    created_at: datetime
    updated_at: datetime

    class Config:
        from_attributes = True


# --- 3. DocExtraction (文档抽取) ---

class DocExtractionBase(BaseModel):
    """文档抽取基础 Schema"""
    abstract_hash: str = Field(..., description="摘要MD5哈希")
    abstract_text: str = Field(..., description="摘要原文")
    doi: Optional[str] = Field(None, description="关联的DOI")
    analysis_type: AnalysisType
    extraction_index: int = Field(0, description="抽取结果序号")
    extraction_result: Dict[str, Any] = Field(..., description="结构化抽取结果JSON")

class DocExtractionCreate(DocExtractionBase):
    """创建文档抽取记录 Schema"""
    pass

class DocExtraction(DocExtractionBase):
    """文档抽取响应 Schema"""
    id: int
    created_at: datetime
    updated_at: datetime

    class Config:
        from_attributes = True


# --- 4. VectorCollection (向量库集合) ---

class VectorCollectionBase(BaseModel):
    """向量集合基础 Schema"""
    collection_name: str = Field(..., description="ChromaDB中的集合名称")
    collection_type: str = Field(..., description="集合用途描述")

class VectorCollectionCreate(VectorCollectionBase):
    """创建集合 Schema"""
    pass

class VectorCollection(VectorCollectionBase):
    """向量集合响应 Schema"""
    collection_id: int
    created_at: datetime
    updated_at: datetime

    class Config:
        from_attributes = True

# --- 5. VectorCollectionChunk (向量区块) ---

class VectorCollectionChunkBase(BaseModel):
    """向量区块基础 Schema"""
    collection_id: int = Field(..., description="所属集合ID")
    vector_chunk_id: str = Field(..., description="ChromaDB中的Chunk ID")
    doi: str = Field(..., description="文献DOI")
    chunk_category: str = Field(..., description="区块类别 (如 paragraph)")

class VectorCollectionChunkCreate(VectorCollectionChunkBase):
    """创建区块 Schema"""
    pass

class VectorCollectionChunk(VectorCollectionChunkBase):
    """向量区块响应 Schema"""
    chunk_id: int
    created_at: datetime
    updated_at: datetime

    class Config:
        from_attributes = True


# --- 组合 Schema (用于复杂查询返回) ---

class CollectionWithChunks(VectorCollection):
    """包含区块详情的集合响应 Schema"""
    chunks: List[VectorCollectionChunk] = []


# --- 6. Evidence Retrieval (证据检索) ---

class IndexLiteratureRequest(BaseModel):
    """索引文献请求 Schema"""
    metadata_json_path: str = Field(..., description="元数据JSON文件路径（必需）")
    doc_base_path: Optional[str] = Field(None, description="文献原文件的基础路径")
    evidence_type: str = Field("doc", description="证据类型（doc ）")
    analysis_types: Optional[List[AnalysisType]] = Field(None, description="分析类型列表（可选，用于过滤）")


class IndexEvidenceChunksRequest(BaseModel):
    """索引证据区块请求 Schema"""
    metadata_json_path: str = Field(..., description="元数据JSON文件路径（必需）")
    doc_base_path: Optional[str] = Field(None, description="文献原文件的基础路径")
    analysis_types: Optional[List[AnalysisType]] = Field(None, description="分析类型列表（可选，用于过滤）")


class IndexResponse(BaseModel):
    """索引响应 Schema（同步模式）"""
    stats: Dict[str, int] = Field(..., description="索引统计信息，键为集合名称，值为索引数量")


class GuidelineQuestionsIndexUpdateResponse(BaseModel):
    """指南问题增量索引响应 Schema"""
    collection_name: str = Field(..., description="目标向量库集合名称")
    total_mysql_records: int = Field(..., description="MySQL 中待比对的问题文本总数")
    already_indexed: int = Field(..., description="已存在于向量库中的数量")
    newly_indexed: int = Field(..., description="本次新写入向量库的数量")
    skipped_empty_text: int = Field(..., description="空文本被跳过的数量")
    sample_new_ids: List[str] = Field([], description="本次新增的示例ID（最多10条）")


class GuidelineQuestionMatchRequest(BaseModel):
    """指南问题匹配请求 Schema"""
    query: str = Field(..., description="待匹配的问题文本")


class GuidelineQuestionMatchSubQuestionsResponse(BaseModel):
    """指南问题匹配后子问题响应 Schema"""
    matched: bool = Field(..., description="是否命中 guideline_querys 的 question")
    source_type: Optional[str] = Field(None, description="命中类型（固定为question）")
    matched_question: Optional[str] = Field(None, description="命中的问题文本")
    score: Optional[float] = Field(None, description="向量相似度分数")
    guideline_question_id: Optional[int] = Field(None, description="命中的原问题ID")
    sub_questions: List[str] = Field([], description="原问题关联的子问题文本列表")


class IndexTaskResponse(BaseModel):
    """索引任务响应 Schema（异步模式）"""
    task_id: str = Field(..., description="任务ID，用于查询任务状态")
    status: str = Field(..., description="任务状态：pending（等待中）、running（运行中）、completed（已完成）、failed（失败）")
    message: str = Field(..., description="响应消息")


class TaskStatusResponse(BaseModel):
    """任务状态响应 Schema"""
    task_id: str = Field(..., description="任务ID")
    task_type: str = Field(..., description="任务类型：literature 或 evidence-chunks")
    status: str = Field(..., description="任务状态")
    created_at: str = Field(..., description="任务创建时间（ISO格式）")
    started_at: Optional[str] = Field(None, description="任务开始时间（ISO格式）")
    completed_at: Optional[str] = Field(None, description="任务完成时间（ISO格式）")
    result: Optional[Dict[str, Any]] = Field(None, description="任务结果（完成后返回）")
    error: Optional[str] = Field(None, description="错误信息（如果任务失败）")
    progress: Optional[str] = Field(None, description="进度信息（可选）")


class RetrieveRequestBase(BaseModel):
    """检索请求基础 Schema（包含所有共同字段）"""
    query: str = Field(..., description="查询问题")
    analysis_types: Optional[List[AnalysisType]] = Field([AnalysisType.PICO, AnalysisType.PI_Co, AnalysisType.PCC], description="要检索的分析类型列表")
    search_types: Optional[List[SearchType]] = Field([SearchType.research, SearchType.summary], description="检索类型列表（research、summary、guideline），用于替代evidence_type，对每个search_type和analysis_type的组合进行检索")
    evidence_type: Optional[str] = Field(None, description="证据类型（已废弃，使用search_types替代）")
    retrieval_strategy: str = Field("direct", description="检索策略名称：'direct'（直接检索）、'multi_path'（多路召回）、'enhanced_strict_multi_path'（增强严格拆解多路召回）")
    pi_similarity_threshold: float = Field(0.4, description="P+I合并匹配的相似度阈值（用于增强严格拆解多路召回）")
    other_similarity_threshold: float = Field(0.4, description="其他字段的相似度阈值（用于增强严格拆解多路召回）")
    sparse_retrieval_method: Optional[str] = Field('splade', description="稀疏检索方法（'bm25' 或 'splade'），如果为 None 则使用配置中的默认值")
    evaluate_guideline: bool = Field(True, description="是否启用指南评估（从问题缓存中补充缺失的DOIs），默认为True")
    disable_rerank: bool = Field(
        False,
        description="是否禁用 rerank 重排序（仅影响文献级检索；不影响 /retrieve/chunks 纯证据区块检索）",
    )
    rerank_parallel: bool = Field(
        True,
        description="多集合并行 direct 检索且启用 rerank 时：True=并行 rerank（每路独立 reranker，墙钟更短、占用更多内存）；False=串行 rerank（共用单实例，默认）",
    )


class RetrieveEvidenceDocsRequest(RetrieveRequestBase):
    """检索证据文献请求 Schema（用于单独文献检索接口）"""
    top_k_sentences: int = Field(100, description="从向量库检索的候选区块数量，用于控制召回数量")
    result_filter_threshold: Optional[float] = Field(0.50, description="混合检索后结果过滤的阈值，如果为None则使用配置中的默认值")


class EvidenceDocBase(BaseModel):
    """证据文献基础 Schema（包含所有共同字段）"""
    doi: str = Field(..., description="DOI")
    analysis_type: str = Field(..., description="分析类型")
    doc_title: str = Field(..., description="文档标题")
    score: float = Field(..., description="相关性分数")
    paragraph_text: str = Field(..., description="段落文本")
    doc_name: Optional[str] = Field(None, description="文档名称")
    doc_type: Optional[str] = Field(None, description="文档类型")
    multi_path_priority: Optional[int] = Field(None, description="多路召回优先级")
    matched_paths: Optional[List[str]] = Field(None, description="匹配的路径")
    extraction_similarity: Optional[float] = Field(None, description="抽取相似度")
    PICO_extraction: Optional[List[Dict[str, str]]] = Field(None, description="文档抽取结果列表（字段名虽为PICO_extraction，但实际包含所有analysis_type的抽取结果，每个元素包含P、I、C、O等字段）")
    publication_types: Optional[List[str]] = Field(None, description="发表类型列表")


class EvidenceDocResult(EvidenceDocBase):
    """证据文献结果 Schema（用于单独文献检索接口）"""
    pass


class RetrieveEvidenceDocsResponse(BaseModel):
    """检索证据文献响应 Schema"""
    results: List[EvidenceDocResult] = Field(..., description="检索结果列表")
    total: int = Field(..., description="结果总数")
    query: Optional[str] = Field(None, description="原始查询问题")
    expanded_queries: Optional[Dict[str, str]] = Field(None, description="扩展后的查询问题（按analysis_type分组）")
    pico_extractions: Optional[Dict[str, List[Dict[str, str]]]] = Field(None, description="查询的PICO抽取结果（按analysis_type分组，每个analysis_type可能有多个抽取结果）")


class RetrieveEvidenceChunksRequest(BaseModel):
    """检索证据区块请求 Schema"""
    doc_results: List[Dict[str, Any]] = Field(..., description="文档召回结果列表")
    query: str = Field(..., description="原始查询问题（必需）")
    top_k_sentences: int = Field(20, description="每个文献从向量库检索的候选区块数量，用于控制召回数量")
    result_filter_threshold: float = Field(0.55, description="混合检索后结果过滤的阈值，用于过滤最终返回的结果")
    sparse_retrieval_method: Optional[str] = Field(None, description="稀疏检索方法（'bm25' 或 'splade'），如果为 None 则使用配置中的默认值")
    chunk_sparse_retrieval_method: Optional[str] = Field(
        None,
        description="证据区块检索的稀疏检索方法（'bm25' 或 'splade'），优先级高于 sparse_retrieval_method"
    )


class EvidenceChunkResult(BaseModel):
    """证据区块结果 Schema"""
    score: float = Field(..., description="相关性分数")
    paragraph_text: str = Field(..., description="段落文本")
    doi: str = Field(..., description="DOI")
    analysis_type: str = Field(..., description="分析类型")
    doc_title: Optional[str] = Field(None, description="文档标题")
    doc_name: Optional[str] = Field(None, description="文档名称")
    chunk_index: Optional[int] = Field(None, description="区块索引")
    paragraph_index: Optional[int] = Field(None, description="段落索引")


class RetrieveEvidenceChunksResponse(BaseModel):
    """检索证据区块响应 Schema"""
    evidence_chunks_by_doi: Dict[str, List[EvidenceChunkResult]] = Field(..., description="按DOI分组的证据区块")
    total_dois: int = Field(..., description="有证据区块的DOI总数")


class DocumentWithEvidence(EvidenceDocBase):
    """文档及其证据区块 Schema（用于完整检索接口）"""
    evidence_chunks: List[EvidenceChunkResult] = Field(..., description="该文档对应的证据区块列表")


# --- 7. Complete Evidence Retrieval (完整检索流程) ---

class CompleteRetrieveRequest(RetrieveRequestBase):
    """完整检索请求 Schema（文档检索 + 证据检索，用于完整检索接口）
    
    注意：sparse_retrieval_method 参数会同时应用于文档检索和证据区块检索
    """
    # 文档检索参数
    doc_top_k_sentences: int = Field(160, description="文档检索时从向量库检索的候选区块数量")#150 Top5有四个 200 Top 10有五个，但是也没有
    doc_result_filter_threshold: Optional[float] = Field(0.55, description="文档检索后结果过滤的阈值，如果为None则使用配置中的默认值")
    # 证据区块检索参数
    chunk_top_k_sentences: int = Field(15, description="每个文献从向量库检索的候选区块数量，用于控制召回数量")
    chunk_result_filter_threshold: float = Field(0.52, description="证据区块检索后结果过滤的阈值")#0.55能够过滤更多，但是现有混合检索得到的分数，导致部分指南中的文献也找不到证据区块
    chunk_sparse_retrieval_method: Optional[str] = Field(
        None,
        description="证据区块检索的稀疏检索方法（'bm25' 或 'splade'），优先级高于 sparse_retrieval_method"
    )


class CompleteRetrieveResponse(BaseModel):
    """完整检索响应 Schema"""
    documents: List[DocumentWithEvidence] = Field(..., description="文档及其证据区块列表")
    total_documents: int = Field(..., description="文档总数")
    total_evidence_chunks: int = Field(..., description="证据区块总数")
    query: Optional[str] = Field(None, description="原始查询问题")
    expanded_queries: Optional[Dict[str, str]] = Field(None, description="扩展后的查询问题（按analysis_type分组）")
    pico_extractions: Optional[Dict[str, List[Dict[str, str]]]] = Field(None, description="查询的PICO抽取结果（按analysis_type分组，每个analysis_type可能有多个抽取结果）")


# --- 9. Evidence Grading (证据分级) ---

class EvidenceGradingDocument(BaseModel):
    """证据分级文档 Schema"""
    doc_name: str = Field(..., description="文档名称（文件路径）")
    doc_title: Optional[str] = Field(None, description="文档标题")
    Digital_Object_Identifier: str = Field(
        ..., 
        alias="Digital Object Identifier",
        serialization_alias="Digital Object Identifier",
        description="数字对象标识符DOI"
    )
    evidence_context: List[str] = Field(..., description="证据上下文列表（证据区块的段落文本）")
    PICO_extraction: Optional[List[Dict[str, str]]] = Field(None, description="文档抽取结果列表（字段名虽为PICO_extraction，但实际包含所有analysis_type的抽取结果，每个元素包含P、I、C、O等字段）")
    publication_types: Optional[List[str]] = Field(None, description="发表类型列表")
    
    class Config:
        populate_by_name = True  # 允许使用别名或原始字段名


class EvidenceGradingResponse(BaseModel):
    """证据分级响应 Schema"""
    documents: List[EvidenceGradingDocument] = Field(..., description="证据分级文档列表")


# --- 10. Query Extraction (查询抽取) ---

class QueryExtractionRequest(BaseModel):
    """查询抽取请求 Schema"""
    query: str = Field(..., description="查询问题")
    analysis_type: AnalysisType = Field(..., description="分析类型（PICO、PI-Co、PCC）")


class QueryExtractionResponse(BaseModel):
    """查询抽取响应 Schema"""
    query: str = Field(..., description="原始查询问题")
    analysis_type: str = Field(..., description="分析类型")
    extraction: Optional[List[Dict[str, str]]] = Field(None, description="抽取结果列表（每个元素包含P、I、C、O等字段）")


# --- 8. Vector Store Management (向量库管理) ---

class VectorCollectionListResponse(BaseModel):
    """向量库集合列表响应 Schema"""
    collections: List[str] = Field(..., description="集合名称列表")
    total: int = Field(..., description="集合总数")


class VectorChunkQueryRequest(BaseModel):
    """查询向量区块请求 Schema"""
    collection_name: str = Field(..., description="集合名称（doc_type）")
    ids: List[str] = Field(..., description="要查询的文档ID列表")
    include_embeddings: bool = Field(False, description="是否包含向量嵌入信息")
    include_metadatas: bool = Field(True, description="是否包含元数据")


class VectorChunkQueryResponse(BaseModel):
    """查询向量区块响应 Schema"""
    collection_name: str = Field(..., description="集合名称")
    found_chunks: Dict[str, Dict[str, Any]] = Field(..., description="找到的区块数据，键为ID，值为包含document、metadata、embedding的字典")
    missing_ids: List[str] = Field(..., description="未找到的ID列表")
    found_count: int = Field(..., description="找到的区块数量")
    missing_count: int = Field(..., description="缺失的ID数量")


class VectorChunkDeleteRequest(BaseModel):
    """删除向量区块请求 Schema"""
    collection_name: str = Field(..., description="集合名称（doc_type）")
    ids: List[str] = Field(..., description="要删除的文档ID列表")


class VectorChunkDeleteResponse(BaseModel):
    """删除向量区块响应 Schema"""
    collection_name: str = Field(..., description="集合名称")
    deleted_ids: List[str] = Field(..., description="成功删除的ID列表")
    missing_ids: List[str] = Field(..., description="未找到的ID列表")
    deleted_count: int = Field(..., description="成功删除的数量")
    missing_count: int = Field(..., description="缺失的ID数量")


class VectorChunkSearchByDOIsRequest(BaseModel):
    """基于固定的DOIs检索证据区块请求 Schema"""
    query: str = Field(..., description="原始查询问题")
    dois: List[str] = Field(..., description="要检索的具体文献DOI列表")
    top_k_sentences: int = Field(20, description="每个文献从向量库检索的候选区块数量")
    result_filter_threshold: float = Field(0.55, description="过滤的阈值")
    sparse_retrieval_method: Optional[str] = Field(None, description="稀疏检索方法（'bm25' 或 'splade'），如果为 None 则使用配置中的默认值")


class EvidenceChunkResultLite(BaseModel):
    """证据区块结果极简 Schema（针对固定 DOI 的区块检索）"""
    score: float = Field(..., description="相关性分数")
    paragraph_text: str = Field(..., description="段落文本")
    doi: str = Field(..., description="DOI")
    analysis_type: str = Field(..., description="分析类型")
    doc_title: Optional[str] = Field(None, description="文档标题")


class VectorChunkSearchByDOIsResponse(BaseModel):
    """基于固定的DOIs检索证据区块响应 Schema"""
    evidence_chunks_by_doi: Dict[str, List[EvidenceChunkResultLite]] = Field(..., description="按DOI分组的证据区块")
    total_dois: int = Field(..., description="有证据区块的DOI总数")
    total_chunks: int = Field(..., description="召回区块总数")


class VectorCollectionDeleteResponse(BaseModel):
    """删除向量库集合响应 Schema"""
    collection_name: str = Field(..., description="集合名称")
    success: bool = Field(..., description="是否成功")
    message: str = Field(..., description="操作结果消息")


class VectorCollectionRenameRequest(BaseModel):
    """重命名向量库集合请求 Schema"""
    old_name: str = Field(..., description="旧的集合名称")
    new_name: str = Field(..., description="新的集合名称")


class VectorCollectionRenameResponse(BaseModel):
    """重命名向量库集合响应 Schema"""
    old_name: str = Field(..., description="旧的集合名称")
    new_name: str = Field(..., description="新的集合名称")
    success: bool = Field(..., description="是否成功")
    message: str = Field(..., description="操作结果消息")


class VectorCollectionStatsResponse(BaseModel):
    """集合统计信息响应 Schema"""
    collection_name: str = Field(..., description="集合名称")
    chunk_count: int = Field(..., description="区块总数")
    sample_chunk: Optional[Dict[str, Any]] = Field(None, description="示例区块信息（包含id、document、metadata）")
    sample_chunk_id: Optional[str] = Field(None, description="示例区块的ID")