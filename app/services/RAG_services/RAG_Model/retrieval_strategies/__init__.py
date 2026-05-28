"""
检索策略模块

使用策略模式实现不同的检索算法，便于后续优化和扩展
"""
from .base_strategy import RetrievalStrategy
from .direct_retrieval import DirectRetrievalStrategy
from .multi_path_retrieval import MultiPathRetrievalStrategy
from .enhanced_strict_multi_path import EnhancedStrictMultiPathRetrievalStrategy

__all__ = [
    'RetrievalStrategy',
    'DirectRetrievalStrategy',
    'MultiPathRetrievalStrategy',
    'EnhancedStrictMultiPathRetrievalStrategy',
]

# 策略名称到策略类的映射（用于动态选择策略）
STRATEGY_MAP = {
    'direct': DirectRetrievalStrategy,
    'multi_path': MultiPathRetrievalStrategy,
    'enhanced_strict_multi_path': EnhancedStrictMultiPathRetrievalStrategy,
}

