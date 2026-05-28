# BaseRAG - 混合检索 RAG 系统

基于 LangChain 和 ChromaDB 实现的混合检索 RAG 系统，支持按文档类型分类存储和检索。

## chormadb的服务器部署
https://docs.trychroma.com/docs/run-chroma/client-server

## 模型下载
modelscope download --model BAAI/bge-m3

## 功能特性

1. **文本索引**
   - 支持按 `doc_type` 分类存储文档
   - 句子级向量化，段落级存储
   - 元数据包含 DOI、doc_name、doc_title 等信息

2. **混合检索**
   - 向量检索（基于嵌入模型）
   - BM25 检索（关键词匹配）
   - 可配置的权重组合

3. **智能召回**
   - 句子级检索，段落级召回
   - 自动过滤低相关性文本
   - 支持指定特定向量库检索

## 安装依赖

```bash
pip install langchain langchain-openai langchain-community chromadb rank-bm25 transformers torch sentencepiece
```

**注意**: 系统默认使用 **BGE-M3** 嵌入模型，首次运行会自动从 HuggingFace 下载模型（约 2.3GB），可能需要一些时间。

## 快速开始

### 1. 基本使用

```python
from data_retrieval.baseRAG import (
    VectorStore,
    TextIndexer,
    HybridRetriever,
    RAGConfig
)

# 创建配置（使用 BGE-M3 模型）
config = RAGConfig(
    chroma_db_path="./chroma_db",
    embedding_model_name="BAAI/bge-m3",  # BGE-M3 嵌入模型
    use_device="cpu"  # 使用 CPU（如果有 GPU 可改为 "cuda"）
)

# 创建向量库管理器
vector_store = VectorStore(
    db_path=config.chroma_db_path,
    embedding_model_name=config.embedding_model_name,
    use_device=config.use_device
)

# 创建索引器
indexer = TextIndexer(vector_store=vector_store, config=config)

# 索引文档
documents = [
    {
        'doi': '10-11.1234/example1',
        'doc_name': 'example1',
        'doc_title': 'Example Document 1',
        'doc_abstract': 'This is the abstract of document 1...',
        'doc_type': 'research_paper'
    }
]

indexer.index_documents(documents)

# 创建检索器
retriever = HybridRetriever(vector_store=vector_store, config=config)

# 检索
results = retriever.retrieve(
    query="What are the main findings?",
    doc_types=['research_paper']  # 可选：指定特定类型
)

for result in results:
    print(f"DOI: {result['doi']}")
    print(f"标题: {result['doc_title']}")
    print(f"分数: {result['score']}")
    print(f"段落: {result['paragraph_text']}")
    print()
```

### 2. 从文本格式索引

文本格式：每行一个文档，字段用制表符或逗号分隔

```
DOI\tdoc_name\tdoc_title\tdoc_abstract\tdoc_type
```

```python
text_lines = [
    "10-11.1234/doc1\tdoc1\tTitle 1\tAbstract text...\tresearch_paper",
    "10-11.1234/doc2\tdoc2\tTitle 2\tAbstract text...\treview"
]

indexer.index_from_text_format(text_lines)
```

## 配置说明

### RAGConfig 参数

- `chroma_db_path`: ChromaDB 存储路径
- `embedding_model_name`: 嵌入模型名称（默认: "BAAI/bge-m3"）
- `embedding_api_key`: API Key（可选，仅在使用 OpenAI 模型时需要）
- `use_device`: 设备类型，`"cpu"` 或 `"cuda"`（默认: "cpu"）
- `top_k_sentences`: 检索的句子数量（默认: 20）
- `top_k_paragraphs`: 最终返回的段落数量（默认: 5）
- `score_threshold`: 相关性分数阈值，低于此值过滤（默认: 0.3）
- `dense_search_weight`: 稠密检索权重（默认: 0.7），稀疏检索权重自动为 1 - dense_search_weight
- `use_hybrid_search`: 是否使用混合检索（默认: True）

## 文档格式

文档必须包含以下字段：

- `doi`: DOI 标识符
- `doc_name`: 文档名称
- `doc_title`: 文档标题
- `doc_abstract`: 文档摘要（段落文本，会被切分为句子）
- `doc_type`: 文档类型（决定存储到哪个向量库）

## 检索结果格式

检索返回段落级结果，每个结果包含：

```python
{
    'doi': '文档 DOI',
    'doc_name': '文档名称',
    'doc_title': '文档标题',
    'doc_type': '文档类型',
    'paragraph_text': '完整段落文本',
    'score': 0.85,  # 相关性分数
    'sentence_count': 3,  # 包含的句子数
    'all_sentences': [  # 所有相关句子
        {
            'text': '句子文本',
            'score': 0.9,
            'index': 0
        },
        ...
    ]
}
```

## 高级用法

### 指定特定向量库检索

```python
# 只搜索特定类型的文档
results = retriever.retrieve(
    query="查询文本",
    doc_types=['research_paper', 'review']  # 指定类型
)

# 搜索所有类型（默认）
results = retriever.retrieve(query="查询文本")
```

### 重建 BM25 索引

如果向量库数据更新，需要重建 BM25 索引：

```python
retriever.rebuild_bm25_indices(doc_types=['research_paper'])
```

### 自定义文本切分

文本切分使用 LangChain 的 `RecursiveCharacterTextSplitter`，可以通过 `RAGConfig` 配置切分参数：

```python
config = RAGConfig(
    sentence_split_chunk_size=512,      # 切分块大小
    sentence_split_overlap=50,          # 重叠大小
    sentence_split_method="sentence_split"  # 或 "no_split"
)

indexer = TextIndexer(
    vector_store=vector_store,
    config=config
)
```

## 运行示例

```bash
# 设置环境变量
export OPENAI_API_KEY="your-api-key"

# 运行示例
python data_retrieval/baseRAG/example_usage.py
```

## 注意事项

1. **BGE-M3 模型**: 系统默认使用 BGE-M3 嵌入模型，首次运行会自动从 HuggingFace 下载（约 2.3GB）
2. **设备选择**: 如果有 GPU，建议设置 `use_device="cuda"` 以加速向量化
3. **内存要求**: BGE-M3 模型需要约 4-6GB 内存，请确保系统资源充足
4. **BM25 索引**: BM25 索引在首次检索时会自动构建
5. **句子级合并**: 句子级结果会自动合并为段落级，低相关性句子会被过滤
6. **模型切换**: 如需使用其他模型（如 OpenAI），可设置 `embedding_model_name` 和 `embedding_api_key`

## 文件结构

```
baseRAG/
├── __init__.py          # 包初始化
├── config.py            # 配置管理
├── vector_store.py      # 向量库管理
├── text_indexer.py      # 文本索引
├── retriever.py         # 混合检索
├── example_usage.py     # 使用示例
└── README.md           # 文档说明
```

