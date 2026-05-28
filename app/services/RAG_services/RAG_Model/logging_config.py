#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BaseRAG 日志配置模块
提供统一的日志配置，支持文件和控制台输出
"""

import os
import logging
import logging.handlers
from datetime import datetime
from typing import Optional


def setup_rag_logging(
    log_dir: str = "./logs",
    log_file: Optional[str] = None,
    level: int = logging.INFO,
    format_string: Optional[str] = None
) -> logging.Logger:
    """
    设置 BaseRAG 系统的日志配置
    
    Args:
        log_dir: 日志目录（默认: ./logs）
        log_file: 日志文件名（可选，默认使用时间戳命名）
        level: 日志级别（默认: INFO）
        format_string: 日志格式字符串（可选）
        
    Returns:
        配置好的根日志器
    """
    # 确保日志目录存在
    if not os.path.exists(log_dir):
        os.makedirs(log_dir, exist_ok=True)
    
    # 确定日志文件路径
    if log_file is None:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        log_file = f"rag_{timestamp}.log"
    
    log_path = os.path.join(log_dir, log_file)
    
    # 默认格式字符串
    if format_string is None:
        format_string = (
            '%(asctime)s - %(name)s - %(levelname)s - '
            '[%(filename)s:%(lineno)d] - %(message)s'
        )
    
    # 创建格式器
    formatter = logging.Formatter(format_string)
    
    # 获取根日志器
    root_logger = logging.getLogger()
    root_logger.setLevel(level)
    
    # 清除已有的处理器（避免重复）
    # 注意：只清除我们添加的处理器，保留其他可能已配置的处理器
    for handler in root_logger.handlers[:]:
        if isinstance(handler, (logging.FileHandler, logging.StreamHandler)):
            # 只移除文件和控制台处理器，保留其他类型
            if isinstance(handler, logging.FileHandler) or isinstance(handler, logging.StreamHandler):
                root_logger.removeHandler(handler)
    
    # 控制台处理器
    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)
    
    # 文件处理器（使用轮转文件处理器）
    file_handler = logging.handlers.RotatingFileHandler(
        log_path,
        maxBytes=10 * 1024 * 1024,  # 10MB
        backupCount=5,
        encoding='utf-8'
    )
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)
    root_logger.addHandler(file_handler)
    
    # 为 BaseRAG 相关模块设置日志级别
    logging.getLogger('data_retrieval.baseRAG').setLevel(level)
    logging.getLogger('data_retrieval.evidence_retriever').setLevel(level)
    # 当直接运行脚本时，__name__ 是 __main__，也需要设置日志级别
    logging.getLogger('__main__').setLevel(level)
    
    logging.info(f"日志系统已配置，日志文件: {log_path}")
    
    return root_logger


def setup_simple_logging(
    log_file: Optional[str] = None,
    level: int = logging.INFO
) -> logging.Logger:
    """
    简单的日志配置（仅用于快速测试）
    
    Args:
        log_file: 日志文件路径（可选）
        level: 日志级别
        
    Returns:
        配置好的日志器
    """
    format_string = '%(asctime)s - %(levelname)s - %(message)s'
    
    handlers = [logging.StreamHandler()]
    
    if log_file:
        # 确保目录存在
        log_dir = os.path.dirname(log_file) if os.path.dirname(log_file) else '.'
        if log_dir and not os.path.exists(log_dir):
            os.makedirs(log_dir, exist_ok=True)
        
        handlers.append(logging.FileHandler(log_file, encoding='utf-8'))
    
    logging.basicConfig(
        level=level,
        format=format_string,
        handlers=handlers
    )
    
    return logging.getLogger()

