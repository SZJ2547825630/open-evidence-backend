"""
编码器模块

提供稠密编码和稀疏编码的统一接口
"""
from .base_encoder import BaseEncoder
from .dense_encoder import DenseEncoder
from .sparse_encoder import SparseEncoder, BM25Encoder, SPLADEEncoder

__all__ = [
    'BaseEncoder',
    'DenseEncoder',
    'SparseEncoder',
    'BM25Encoder',
    'SPLADEEncoder',
]

