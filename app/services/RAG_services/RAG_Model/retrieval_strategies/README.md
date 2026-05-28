# 检索策略模块

## 概述

本模块使用**策略模式**实现了不同的检索算法，便于后续优化和扩展。

## 架构设计

### 策略基类

- **`RetrievalStrategy`**: 所有检索策略的基类，定义了统一的接口

### 具体策略类

1. **`DirectRetrievalStrategy`** (直接检索策略)
   - 最简单的检索方式：直接使用扩展后的问题进行向量检索
   - 代码量：~50 行

2. **`MultiPathRetrievalStrategy`** (多路召回策略)
   - 使用扩展后问题召回 + 基于抽取结果的多路召回
   - 流程：主召回 → 多路召回 → 过滤排序
   - 代码量：~200 行

3. **`EnhancedStrictMultiPathRetrievalStrategy`** (增强严格拆解多路召回策略)
   - 基于候选区块的本地抽取结果进行匹配
   - P和I合并匹配，带奖励/惩罚机制
   - 使用病症覆盖度进行相似度调整
   - 代码量：~600 行

4. **`StrictMultiPathRetrievalStrategy`** (严格拆解多路召回策略)
   - 基于候选区块的本地抽取结果进行匹配
   - 按字段顺序逐步筛选
   - 代码量：~400 行

## 使用方式

### 基本使用

```python
from app.services.RAG_services.RAG_Model.retrieval_strategies import (
    DirectRetrievalStrategy,
    MultiPathRetrievalStrategy,
    EnhancedStrictMultiPathRetrievalStrategy,
    StrictMultiPathRetrievalStrategy
)

# 创建策略实例
strategy = DirectRetrievalStrategy(
    retriever=hybrid_retriever,
    query_expander=query_expander,
    document_extractor=document_extractor
)

# 执行检索
results = strategy.retrieve(
    query="原始问题",
    expanded_query="扩展后的问题",
    analysis_type="PICO",
    collection_name="doc_PICO",
    where=None,
    db=db_session
)
```

### 动态选择策略

```python
from app.services.RAG_services.RAG_Model.retrieval_strategies import STRATEGY_MAP

# 根据配置选择策略
strategy_name = "enhanced_strict_multi_path"
strategy_class = STRATEGY_MAP[strategy_name]

strategy = strategy_class(
    retriever=hybrid_retriever,
    query_expander=query_expander,
    document_extractor=document_extractor
)
```

## 策略对比

| 策略 | 复杂度 | 性能 | 适用场景 |
|------|--------|------|----------|
| DirectRetrievalStrategy | 低 | 高 | 简单查询，快速检索 |
| MultiPathRetrievalStrategy | 中 | 中 | 需要多维度匹配的查询 |
| EnhancedStrictMultiPathRetrievalStrategy | 高 | 低 | 需要精确匹配，考虑病症覆盖度 |
| StrictMultiPathRetrievalStrategy | 高 | 低 | 需要精确匹配，按字段筛选 |

## 依赖关系

### 工具类依赖

- **`MedicalConditionExtractor`**: 用于病症提取和覆盖度计算
  - 被 `EnhancedStrictMultiPathRetrievalStrategy` 使用

- **`SimilarityCalculator`**: 用于批量相似度计算
  - 被 `EnhancedStrictMultiPathRetrievalStrategy` 和 `StrictMultiPathRetrievalStrategy` 使用

### 组件依赖

- **`HybridRetriever`**: 混合检索器，用于向量检索
- **`QueryExpander`**: 问题扩展器，用于问题扩展和抽取
- **`DocumentExtractor`**: 文档抽取器，用于文档抽取（部分策略需要）

## 扩展指南

### 添加新策略

1. 创建新的策略类，继承自 `RetrievalStrategy`
2. 实现 `retrieve` 方法
3. 在 `__init__.py` 中导入并添加到 `STRATEGY_MAP`

示例：

```python
from .base_strategy import RetrievalStrategy

class MyCustomStrategy(RetrievalStrategy):
    def retrieve(self, query, expanded_query, analysis_type, 
                 collection_name, where=None, db=None, **kwargs):
        # 实现自定义检索逻辑
        pass
```

## 性能优化

### 批量计算

所有策略都支持批量相似度计算，通过 `SimilarityCalculator.batch_calculate` 实现：
- 减少重复的查询文本嵌入计算
- 使用 NumPy 进行向量化操作
- 显著提升性能，特别是处理大量候选区块时

### 缓存机制

- 查询抽取结果缓存：通过 `QueryExpander.extraction_cache`
- 文档抽取结果缓存：通过 `DocumentExtractor.batch_get_extractions_by_abstracts`

## 测试建议

### 单元测试

每个策略类都应该有独立的单元测试：
- Mock `HybridRetriever`、`QueryExpander`、`DocumentExtractor`
- 测试各种边界情况
- 验证返回结果的格式和排序

### 集成测试

- 测试策略之间的切换
- 测试与 `EvidenceRetriever` 的集成
- 性能对比测试

## 注意事项

1. **线程安全**: 所有策略类都是无状态的，可以安全地在多线程环境中使用
2. **数据库会话**: `db` 参数应该是短-lived 的，每个请求创建新的会话
3. **错误处理**: 策略应该优雅地处理错误，必要时回退到直接检索

