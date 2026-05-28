#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MD文件解析器
用于解析Markdown文件，提取文档内的区块作为证据
"""

import os
import re
import logging
from typing import List, Dict, Any, Optional

logger = logging.getLogger(__name__)


class MDParser:
    """Markdown文件解析器，用于提取文档内的区块"""
    
    def __init__(self):
        """初始化MD解析器"""
        pass
    
    def parse_md_file(self, md_file_path: str) -> List[Dict[str, Any]]:
        """
        解析MD文件，提取区块
        
        规则：
        1. 依据 # 进行分割，每个标题之间作为解析区块
        2. 如果区块内只有两行内容，则整个作为实际区块
        3. 如果超过两行，则每行作为区块
        4. 每个实际区块文本首位都追加对应标题
        5. 如果标题与标题之间无任何文本内容，则视为更高一级标题，日志中说明但不写入实际区块中
        6. 跳过图片和 # References 之后的内容
        
        Args:
            md_file_path: MD文件路径
            
        Returns:
            区块列表，每个区块包含：
            - text: 区块文本（包含标题）
            - title: 标题
            - chunk_index: 区块在文档中的序号（从0开始）
            - paragraph_index: 段落索引（每个标题下的内容作为一个段落，从0开始）
        """
        if not os.path.exists(md_file_path):
            logger.error(f"MD文件不存在: {md_file_path}")
            return []
        
        try:
            with open(md_file_path, 'r', encoding='utf-8') as f:
                content = f.read()
        except Exception as e:
            logger.error(f"读取MD文件失败 {md_file_path}: {e}")
            return []
        
        # 移除 # References 之后的所有内容
        references_match = re.search(r'#\s*References', content, re.IGNORECASE)
        if references_match:
            content = content[:references_match.start()]
            logger.debug(f"已移除 # References 之后的内容")
        
        # 移除图片链接
        content = re.sub(r'!\[.*?\]\(.*?\)', '', content)
        
        # 按标题分割（使用正则表达式匹配 # 开头的行）
        # 匹配格式：一个或多个 # 开头，后跟空格和标题文本
        title_pattern = r'^(#{1,6})\s+(.+)$'
        
        lines = content.split('\n')
        chunks = []
        current_title = None
        current_section_lines = []
        chunk_index = 0
        paragraph_index = 0  # 段落索引，每个标题下的内容作为一个段落
        
        i = 0
        while i < len(lines):
            line = lines[i].strip()
            
            # 检查是否是标题行
            title_match = re.match(title_pattern, line)
            
            if title_match:
                # 处理之前的区块
                if current_section_lines and current_title:
                    section_chunks = self._process_section(
                        current_title,
                        current_section_lines,
                        chunk_index,
                        paragraph_index
                    )
                    chunks.extend(section_chunks)
                    chunk_index += len(section_chunks)
                    # 每个标题下的内容处理完后，段落索引递增
                    paragraph_index += 1
                
                # 开始新的区块
                current_title = title_match.group(2).strip()
                current_section_lines = []
                
                # 检查标题与标题之间是否有内容（检查下一行）
                if i + 1 < len(lines):
                    next_line = lines[i + 1].strip()
                    # 如果下一行也是标题，说明当前标题和下一个标题之间没有内容
                    if re.match(title_pattern, next_line):
                        logger.debug(f"标题 '{current_title}' 与下一个标题之间无内容，视为更高一级标题，跳过")
                        current_title = None
                        current_section_lines = []
            else:
                # 非标题行，添加到当前区块
                if line:  # 忽略空行
                    if current_title is None:
                        # 如果还没有标题，跳过（文档开头的非标题内容）
                        pass
                    else:
                        current_section_lines.append(line)
            
            i += 1
        
        # 处理最后一个区块
        if current_section_lines and current_title:
            section_chunks = self._process_section(
                current_title,
                current_section_lines,
                chunk_index,
                paragraph_index
            )
            chunks.extend(section_chunks)
        
        logger.info(f"解析MD文件 {md_file_path}，提取到 {len(chunks)} 个区块")
        return chunks
    
    def _process_section(
        self,
        title: str,
        lines: List[str],
        start_index: int,
        paragraph_index: int
    ) -> List[Dict[str, Any]]:
        """
        处理一个标题下的区块
        
        每个标题下的内容作为一个段落（paragraph），段落内的每个区块共享相同的 paragraph_index
        
        Args:
            title: 标题
            lines: 该标题下的所有行
            start_index: 起始区块索引
            paragraph_index: 段落索引（每个标题下的内容作为一个段落）
            
        Returns:
            区块列表，每个区块包含：
            - text: 区块文本（包含标题）
            - title: 标题
            - chunk_index: 区块在文档中的序号（从0开始）
            - paragraph_index: 段落索引（该区块所属的段落）
        """
        chunks = []
        
        # 过滤空行
        non_empty_lines = [line for line in lines if line.strip()]
        
        if not non_empty_lines:
            return chunks
        
        # 如果只有两行或更少，整个作为实际区块
        if len(non_empty_lines) <= 2:
            text = '\n'.join(non_empty_lines)
            # 在文本首位追加标题
            full_text = f"{title}\n{text}"
            chunks.append({
                'text': full_text,
                'title': title,
                'chunk_index': start_index,
                'paragraph_index': paragraph_index,
                "chunk_granularity": "paragraph",
            })
        else:
            # 如果超过两行，每行作为区块
            for idx, line in enumerate(non_empty_lines):
                # 在文本首位追加标题
                full_text = f"{title}\n{line}"
                chunks.append({
                    'text': full_text,
                    'title': title,
                    'chunk_index': start_index + idx,
                    'paragraph_index': paragraph_index,
                    "chunk_granularity": "sentences",
                })
        
        return chunks


def parse_md_file(md_file_path: str) -> List[Dict[str, Any]]:
    """
    便捷函数：解析MD文件
    
    Args:
        md_file_path: MD文件路径
        
    Returns:
        区块列表
    """
    parser = MDParser()
    return parser.parse_md_file(md_file_path)

