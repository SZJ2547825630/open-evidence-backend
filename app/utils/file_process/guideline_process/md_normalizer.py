"""
MD文件标准化处理器

对MinerU输出的MD文件进行"可控清洗/归一"，确保后续抽取稳定。

优化特性：
- 行级碎片化修复：合并被错误拆分的行
- 特殊符号清理：统一列表符号，移除干扰字符
- 表格内容提取：识别并处理MD表格
"""
import re
import hashlib
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
import logging

logger = logging.getLogger(__name__)


@dataclass
class ContentBlock:
    """内容块"""
    block_id: str                           # 块ID
    block_type: str                         # 类型：heading/keypoint/paragraph/table_desc
    heading_path: List[str] = field(default_factory=list)  # 标题路径
    content: str = ""                       # 原始内容
    line_start: int = 0                     # 起始行号
    line_end: int = 0                       # 结束行号
    heading_level: int = 0                  # 标题级别（1-6）


@dataclass
class NormalizedDocument:
    """标准化后的文档"""
    doc_name: str                           # 文档名称
    title: str                              # 文档标题
    blocks: List[ContentBlock] = field(default_factory=list)  # 内容块列表
    metadata: Dict[str, Any] = field(default_factory=dict)    # 元信息


class MDNormalizer:
    """MD文件标准化处理器（优化版）"""
    
    # 无效内容模式
    INVALID_PATTERNS = [
        r'^#+\s*(Abstract|Summary|摘要)\s*$',           # 英文摘要标题
        r'^#+\s*(References?|参考文献)\s*$',            # 参考文献标题
        r'^\[?\d+\]?\s*[A-Z][a-z]+.*\d{4}',             # 参考文献条目
        r'^(版权|Copyright|©).*$',                      # 版权信息
        r'^(出版|Published|发布).*(信息|Info).*$',      # 出版信息
        r'^目\s*录\s*$',                                # 目录
        r'^CONTENTS?\s*$',                              # 英文目录
    ]
    
    # 噪声模式
    NOISE_PATTERNS = [
        r'^第?\s*\d+\s*页\s*$',                        # 页码
        r'^\s*-\s*\d+\s*-\s*$',                        # 页码格式2
        r'^.*指南.*\d{4}.*版?$',                       # 页眉（指南名称）
        r'^\s*\.{3,}\s*\d+\s*$',                       # 目录点线
    ]
    
    # 关键点标记
    KEYPOINT_PATTERNS = [
        r'^#+\s*要点\s*\d*',                           # 要点标题
        r'^#+\s*推荐意见',                             # 推荐意见标题
        r'^#+\s*诊疗建议',                             # 诊疗建议标题
        r'^[·•●○]\s*',                                 # 列表项（增加●○）
        r'^\d+\.\s+',                                  # 数字列表
        r'^[-－]\s+',                                  # 短横线列表
    ]
    
    # 特殊符号（需要统一处理）
    LIST_BULLET_PATTERNS = r'^[●○◆◇▪▫•·－\-]\s*'
    
    def __init__(self):
        self._invalid_re = [re.compile(p, re.IGNORECASE | re.MULTILINE) for p in self.INVALID_PATTERNS]
        self._noise_re = [re.compile(p, re.IGNORECASE | re.MULTILINE) for p in self.NOISE_PATTERNS]
        self._keypoint_re = [re.compile(p, re.IGNORECASE) for p in self.KEYPOINT_PATTERNS]
    
    def normalize(self, md_content: str, doc_name: str) -> NormalizedDocument:
        """
        主处理流程：
        1. 提取文档标题和元信息
        2. 特殊符号清理
        3. 过滤无效内容
        4. 清理噪声
        5. 行级碎片化修复
        6. 切分内容块
        """
        logger.info(f"开始标准化文档: {doc_name}")
        
        # 1. 提取标题和元信息
        title, metadata = self._extract_metadata(md_content, doc_name)
        
        # 2. 特殊符号清理（新增）
        cleaned_content = self._clean_special_symbols(md_content)
        
        # 3. 过滤无效内容
        cleaned_content = self._filter_invalid_content(cleaned_content)
        
        # 4. 清理噪声
        cleaned_content = self._clean_noise(cleaned_content)
        
        # 5. 行级碎片化修复（新增）
        cleaned_content = self._merge_fragmented_lines(cleaned_content)
        
        # 6. 切分内容块
        blocks = self._segment_content_blocks(cleaned_content)
        
        logger.info(f"文档标准化完成: {doc_name}, 共 {len(blocks)} 个内容块")
        
        return NormalizedDocument(
            doc_name=doc_name,
            title=title,
            blocks=blocks,
            metadata=metadata
        )
    
    def _clean_special_symbols(self, content: str) -> str:
        """
        清理特殊符号
        
        功能：
        1. 统一列表符号为 "- "
        2. 移除干扰字符（如★☆等装饰符号）
        3. 规范化空白字符
        """
        # 统一列表符号
        content = re.sub(self.LIST_BULLET_PATTERNS, '- ', content, flags=re.MULTILINE)
        
        # 移除装饰性符号
        content = re.sub(r'[★☆♦♠♣♥▲△▼▽□■◎※]', '', content)
        
        # 规范化空白（多个空格/制表符 -> 单个空格）
        content = re.sub(r'[ \t]+', ' ', content)
        
        # 移除行首行尾空白
        lines = content.split('\n')
        lines = [line.strip() for line in lines]
        content = '\n'.join(lines)
        
        return content
    
    def _merge_fragmented_lines(self, content: str) -> str:
        """
        合并被错误拆分的行
        
        规则：
        1. 以中文标点（。；！？）结尾的行视为完整句子
        2. 其他行与下一行合并（除非下一行是标题/列表项/空行）
        3. 保持段落结构
        """
        lines = content.split('\n')
        merged = []
        buffer = ""
        
        for line in lines:
            line_stripped = line.strip()
            
            # 空行：保存buffer，添加空行
            if not line_stripped:
                if buffer:
                    merged.append(buffer)
                    buffer = ""
                merged.append("")
                continue
            
            # 如果是标题（#开头）
            if line_stripped.startswith('#'):
                if buffer:
                    merged.append(buffer)
                    buffer = ""
                merged.append(line_stripped)
                continue
            
            # 如果是列表项（- 或数字. 开头）
            if re.match(r'^[-－]\s+|^\d+\.\s+', line_stripped):
                if buffer:
                    merged.append(buffer)
                    buffer = ""
                merged.append(line_stripped)
                continue
            
            # 如果buffer为空，开始新行
            if not buffer:
                buffer = line_stripped
            # 如果buffer以完整标点结尾，开始新行
            elif re.search(r'[。；！？：]$', buffer):
                merged.append(buffer)
                buffer = line_stripped
            else:
                # 合并到buffer（不加空格，中文通常不需要）
                buffer += line_stripped
        
        # 保存最后的buffer
        if buffer:
            merged.append(buffer)
        
        return '\n'.join(merged)
    
    def _extract_metadata(self, content: str, doc_name: str) -> tuple:
        """
        提取文档标题和元信息
        
        修复：
        1. title 直接使用文件名（去掉 .md 扩展名），避免被页眉干扰
        2. publish_year 优先从文件名提取，避免被内容中的其他年份干扰
        """
        metadata = {}
        
        # title 直接使用文件名（去掉 .md 扩展名）
        title = doc_name
        if title.endswith('.md'):
            title = title[:-3]
        
        # publish_year 优先从文件名提取
        year_match = re.search(r'(20\d{2})', doc_name)
        if year_match:
            metadata['publish_year'] = int(year_match.group(1))
        
        # 尝试提取发布机构（从内容中）
        org_patterns = [
            r'中华医学会',
            r'中国高血压联盟',
            r'国家心血管病中心',
            r'中国医师协会',
        ]
        for pattern in org_patterns:
            if re.search(pattern, content):
                metadata['publish_org'] = pattern
                break
        
        return title, metadata
    
    def _filter_invalid_content(self, content: str) -> str:
        """过滤无效内容"""
        lines = content.split('\n')
        filtered_lines = []
        skip_section = False
        
        for line in lines:
            # 检查是否进入需要跳过的章节
            for pattern in self._invalid_re:
                if pattern.match(line.strip()):
                    skip_section = True
                    break
            
            # 如果在跳过章节中，检查是否遇到新的一级/二级标题
            if skip_section:
                if re.match(r'^#{1,2}\s+', line) and not any(p.match(line.strip()) for p in self._invalid_re):
                    skip_section = False
                else:
                    continue
            
            filtered_lines.append(line)
        
        return '\n'.join(filtered_lines)
    
    def _clean_noise(self, content: str) -> str:
        """清理噪声"""
        lines = content.split('\n')
        cleaned_lines = []
        
        for line in lines:
            # 检查是否是噪声行
            is_noise = False
            for pattern in self._noise_re:
                if pattern.match(line.strip()):
                    is_noise = True
                    break
            
            if not is_noise:
                cleaned_lines.append(line)
        
        # 合并多个空行为一个
        result = '\n'.join(cleaned_lines)
        result = re.sub(r'\n{3,}', '\n\n', result)
        
        return result
    
    def _segment_content_blocks(self, content: str) -> List[ContentBlock]:
        """切分内容块"""
        blocks = []
        lines = content.split('\n')
        
        current_heading_path = []
        current_block_lines = []
        current_block_start = 0
        current_block_type = "paragraph"
        
        for i, line in enumerate(lines):
            # 检查是否是标题
            heading_match = re.match(r'^(#{1,6})\s+(.+)$', line)
            
            if heading_match:
                # 保存之前的块
                if current_block_lines:
                    block_content = '\n'.join(current_block_lines).strip()
                    if block_content:
                        blocks.append(self._create_block(
                            block_content,
                            current_block_type,
                            current_heading_path.copy(),
                            current_block_start,
                            i - 1
                        ))
                
                # 更新标题路径
                level = len(heading_match.group(1))
                heading_text = heading_match.group(2).strip()
                
                # 根据级别更新路径
                while len(current_heading_path) >= level:
                    current_heading_path.pop()
                current_heading_path.append(heading_text)
                
                # 判断是否是关键点标题
                is_keypoint = any(p.search(line) for p in self._keypoint_re)
                
                # 创建标题块
                blocks.append(ContentBlock(
                    block_id=self._generate_block_id(line, i),
                    block_type="keypoint" if is_keypoint else "heading",
                    heading_path=current_heading_path.copy(),
                    content=heading_text,
                    line_start=i,
                    line_end=i,
                    heading_level=level
                ))
                
                # 重置当前块
                current_block_lines = []
                current_block_start = i + 1
                current_block_type = "keypoint" if is_keypoint else "paragraph"
            
            else:
                # 检查是否是列表项（关键点内容）
                if any(p.match(line.strip()) for p in self._keypoint_re[2:]):  # 跳过标题模式
                    current_block_type = "keypoint"
                
                current_block_lines.append(line)
        
        # 保存最后一个块
        if current_block_lines:
            block_content = '\n'.join(current_block_lines).strip()
            if block_content:
                blocks.append(self._create_block(
                    block_content,
                    current_block_type,
                    current_heading_path.copy(),
                    current_block_start,
                    len(lines) - 1
                ))
        
        return blocks
    
    def _create_block(self, content: str, block_type: str, 
                      heading_path: List[str], line_start: int, line_end: int) -> ContentBlock:
        """创建内容块"""
        return ContentBlock(
            block_id=self._generate_block_id(content, line_start),
            block_type=block_type,
            heading_path=heading_path,
            content=content,
            line_start=line_start,
            line_end=line_end
        )
    
    def _generate_block_id(self, content: str, line_num: int) -> str:
        """生成块ID"""
        hash_input = f"{content[:100]}_{line_num}"
        return hashlib.md5(hash_input.encode()).hexdigest()[:12]
