import json
import logging
import os
import time
from typing import List, Dict, Optional
from pathlib import Path
import requests
import xmltodict
import xml.etree.ElementTree as ET
import re

# --- 基本配置 ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# PubMed API 的基础URL
BASE_URL_ESEARCH: str = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
BASE_URL_EFETCH: str = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"

# API 参数常量
DATABASE = 'pubmed'
RETMODE = "xml"  # 返回数据格式
RETTYPE = "medline"  # 返回的类型


# --- 网络请求与数据获取 ---

def fetch_with_retry(url: str, params: dict, max_retry: int = 5, sleep_time: float = 0.2) -> requests.Response:
    """
    带重试机制的HTTP请求函数，用于处理API请求频率限制 (HTTP 429错误)。
    """
    retry = 0
    while True:
        try:
            response = requests.get(url, params=params)
            if response.status_code == 200:
                return response
            # 增加对400 Bad Request的特定日志记录
            elif response.status_code == 400:
                logging.error(f"HTTP 请求失败 (Bad Request): 可能是查询语句过长或格式错误。URL: {response.url}")
                response.raise_for_status()
            else:
                response.raise_for_status()
        except requests.exceptions.HTTPError as e:
            if e.response.status_code == 429 and retry < max_retry:
                logging.warning(
                    f"收到 API 频率限制 (HTTP 429)，将在 {sleep_time:.2f} 秒后重试..."
                )
                time.sleep(sleep_time)
                sleep_time *= 2  # 指数退避策略
                retry += 1
            else:
                logging.error(f"HTTP 请求失败: {e}")
                raise e


def get_uids_from_query(query: str) -> List[str]:
    """
    根据给定的查询字符串，从PubMed获取所有匹配的论文UIDs (PMIDs)。
    """
    logging.info(f"正在执行搜索查询: {query}")
    params = {
        'db': DATABASE,
        'term': query,
        'retmax': '10000',  # 尽可能多地获取匹配项
        'retmode': RETMODE,
    }

    try:
        response = fetch_with_retry(BASE_URL_ESEARCH, params)
        root = ET.fromstring(response.text)
        id_list = root.find('IdList')
        if id_list is not None:
            uid_elements = id_list.findall("Id")
            uids = [uid.text for uid in uid_elements if uid is not None and uid.text is not None]
            logging.info(f"查询成功，找到 {len(uids)} 个匹配的UIDs。")
            return uids
        else:
            logging.info("查询成功，但未找到匹配的UIDs。")
            return []
    except Exception as e:
        logging.error(f"执行查询时出错: {e}")
        return []


def fetch_records_using_uids(uids: List[str], title: Optional[str] = None) -> tuple[List[Dict], List[str]]:
    """
    使用UIDs列表，从PubMed批量获取论文的详细元数据记录。
    
    Args:
        uids: UIDs 列表
        title: 查询的标题（可选，用于日志记录）
        
    Returns:
        (all_records, skipped_uids): 记录列表和跳过的 UIDs 列表
    """
    if not uids:
        logging.warning("UIDs列表为空，无需获取记录。")
        return [], []

    logging.info(f"正在为 {len(uids)} 个UIDs获取详细记录...")
    
    # 检查是否超过 200 条记录（在开始处理之前检查）
    if len(uids) > 200:
        # 记录跳过的文献信息
        title_info = f"标题: {title[:100]}..." if title else "未知标题"
        logging.warning(
            f"⚠️  查询返回了 {len(uids)} 条记录（超过 200 条），"
            f"可能匹配到过多不相关文献，跳过处理。{title_info}"
        )
        logging.warning(f"   跳过的 UIDs 数量: {len(uids)}")
        logging.warning(f"   前 10 个 UIDs: {', '.join(uids[:10])}...")
        return [], uids  # 返回空记录列表和跳过的 UIDs
    
    # PubMed API 推荐每次 post 的 id 数量不超过 200
    all_records = []
    chunk_size = 200
    for i in range(0, len(uids), chunk_size):
        chunk = uids[i:i + chunk_size]
        ids_str = ",".join(chunk)
        params = {'db': DATABASE, 'id': ids_str, 'retmode': RETMODE, 'rettype': RETTYPE}
        try:
            response = fetch_with_retry(BASE_URL_EFETCH, params)
            logging.info(f"成功获取 {len(chunk)} 条记录的原始数据。")
            records = parse_medline(response.text)
            all_records.extend(records)
            time.sleep(0.1) # 遵守每秒不超过10次的API调用规则
        except Exception as e:
            logging.error(f"获取和解析记录时出错: {e}")
            
    return all_records, []


# --- 数据解析 ---

def parse_medline(medline_data: str) -> List[Dict]:
    """
    解析从 efetch API 获取的 MEDLINE XML 格式数据。
    """
    try:
        record_dicts = xmltodict.parse(medline_data)
        article_list = record_dicts.get('PubmedArticleSet', {}).get('PubmedArticle', [])
        
        if isinstance(article_list, dict):
            article_list = [article_list]
            
        if not article_list:
            logging.info("在返回的XML中未找到 <PubmedArticle> 标签。")
            return []
            
        parsed_records = [parse_single_article(record) for record in article_list if isinstance(record, dict)]
        logging.info(f"成功解析 {len(parsed_records)} 条记录。")
        return parsed_records
    except Exception as e:
        logging.error(f"解析MEDLINE XML数据时失败: {e}")
        return []


def parse_single_article(record: dict) -> dict:
    """
    从单个文章的字典中提取关键元数据。
    """
    try:
        medline_citation = record.get("MedlineCitation", {})
        article_info = medline_citation.get("Article", {})
        
        abstract_parts = article_info.get("Abstract", {}).get("AbstractText", [])
        summary = "" # 初始化为空字符串
        if isinstance(abstract_parts, list):
            summaries = [f"{part.get('@Label', '')}: {part.get('#text', '')}".strip() if isinstance(part, dict) else str(part) for part in abstract_parts]
            summary = "\n".join(filter(None, summaries))
        elif isinstance(abstract_parts, dict):
            summary = abstract_parts.get('#text', '')
        elif isinstance(abstract_parts, str):
            summary = abstract_parts
        
        pub_date_info = article_info.get("Journal", {}).get("JournalIssue", {}).get("PubDate", {})
        pub_date = "-".join(filter(None, [
            pub_date_info.get("Year"),
            pub_date_info.get("Month"),
            pub_date_info.get("Day")
        ]))
        
        doi_list = article_info.get("ELocationID", [])
        if isinstance(doi_list, dict):
            doi_list = [doi_list]
        doi = next((item.get('#text') for item in doi_list if item.get("@EIdType") == 'doi'), None)

        title = article_info.get("ArticleTitle", {})
        if isinstance(title, dict):
            title = title.get('#text')

        pub_type_list = article_info.get("PublicationTypeList", {}).get("PublicationType", [])
        if isinstance(pub_type_list, dict):
            pub_type_list = [pub_type_list]
        publication_types = [pt.get('#text', '') for pt in pub_type_list if pt.get('#text')]

        # --- 提取作者列表 ---
        author_list_data = article_info.get("AuthorList", {}).get("Author", [])
        authors = []  # 这将是一个字符串列表，例如: ["John Doe", "Jane Smith"]
        if author_list_data:
            # 如果只有一个作者，xmltodict 会将其解析为字典，而不是列表
            if isinstance(author_list_data, dict):
                author_list_data = [author_list_data]
            
            for author_data in author_list_data:
                # 确保 author_data 是字典
                if not isinstance(author_data, dict):
                    continue
                
                last_name = author_data.get("LastName")
                fore_name = author_data.get("ForeName")
                
                # 拼接完整的作者名
                full_name = f"{fore_name or ''} {last_name or ''}".strip()
                
                # 只有在成功拼接触姓名时才添加
                if full_name:
                    authors.append(full_name)

        return {
            "Paper_Index": medline_citation.get("PMID", {}).get('#text'),
            "Title": title,
            "Authors": authors,
            "Published": pub_date if pub_date else None,
            "Abstract": summary,  # <--- 已修复：直接使用summary，它若为空则是""
            'Digital Object Identifier': doi,
            "Publication Types": publication_types,
        }
    except Exception as e:
        logging.error(f"解析单条记录时出错: {e}")
        return {}


# --- 辅助与核心逻辑 ---

def save_results_to_json(data: List[Dict], filename: str, allow_empty: bool = False):
    """
    将结果保存到JSON文件中。
    
    Args:
        data: 要保存的数据列表
        filename: 输出文件名
        allow_empty: 是否允许保存空数据（默认False，空数据时不保存）
    """
    if not data and not allow_empty:
        logging.warning(f"没有数据可以保存到 {filename}。")
        return

    os.makedirs(os.path.dirname(filename), exist_ok=True)
    
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=4, ensure_ascii=False)
    
    if data:
        logging.info(f"结果已成功保存到: {filename} (共 {len(data)} 条记录)")
    else:
        logging.info(f"空数据已保存到: {filename} (空数组)")


def _normalize_for_comparison(text: str) -> str:
    """
    归一化标题用于精确比较。增加了对常见OCR/复制错误的修正。
    """
    if not text:
        return ""
    text = text.replace('\u00A0', ' ')
    text_no_brackets = re.sub(r'\(.*?\)', ' ', text)
    normalized = re.sub(r'[^a-z0-9\s]', ' ', text_no_brackets.lower())
    normalized = re.sub(r'\s+', ' ', normalized).strip()
    return normalized

def _calculate_jaccard_similarity(text1: str, text2: str) -> float:
    """
    【新增】计算两个文本字符串之间基于单词的 Jaccard 相似度。
    """
    if not text1 or not text2:
        return 0.0
    
    set1 = set(text1.split())
    set2 = set(text2.split())
    
    intersection = len(set1.intersection(set2))
    union = len(set1.union(set2))
    
    return intersection / union if union != 0 else 0.0

def _select_most_complete_record(records: List[Dict]) -> Optional[Dict]:
    """
    从多个完全匹配的记录中，优先选择摘要最长、其次是包含DOI的记录。
    """
    if not records: return None
    if len(records) == 1: return records[0]

    logging.info(f"发现 {len(records)} 条标题匹配的记录，正在筛选元数据最完整的一条...")
    
    # 此处的lambda现在是安全的，因为 "Abstract" 字段保证是字符串
    best_record = max(records, key=lambda r: (len(r.get("Abstract", "")), r.get("Digital Object Identifier") is not None))
    
    pmid = best_record.get('Paper_Index') if best_record else 'N/A'
    logging.info(f"已选择PMID为 {pmid} 的记录作为最佳匹配。")
    return best_record

def _extract_doi_from_path(path_str: str) -> Optional[str]:
    """
    从文件路径字符串中提取DOI。
    能够处理'/'和'_'作为分隔符，并更精确地界定DOI的结束位置。
    """
    if not path_str:
        return None
    
    # 将下划线和反斜杠替换为正斜杠，以统一格式
    normalized_path = path_str.replace('_', '/').replace('\\', '/')
    
    doi_pattern = r'(10\.\d{4,9}/(?:(?!/markdown/|\.md)[\S])+)'
    
    match = re.search(doi_pattern, normalized_path, re.IGNORECASE)
    
    if match:
        doi = match.group(1).strip()
        # 清理可能尾随的无关字符
        if doi.endswith('/'):
            doi = doi[:-1]
        return doi
    return None


def _is_likely_author_list(line: str) -> bool:
    """
    通过启发式规则判断一行文本是否很可能是作者列表而不是标题。
    """
    # 规则1: 包含过多逗号、星号或数字，这些通常是作者列表分隔符或引用标记
    if line.count(',') > 5 or line.count('*') > 2 or len(re.findall(r'\d', line)) > 8:
        return True
        
    # 规则2: 包含典型的作者列表关键词
    author_keywords = ['on behalf of', 'investigators', 'et al', 'working group', 'task force']
    if any(keyword in line.lower() for keyword in author_keywords):
        return True
        
    # 规则3: 词语数量过多，但句子结构简单（例如，都是名字）
    # 如果超过15个单词，并且大写字母开头的单词比例很高，则可能是作者列表
    words = line.split()
    if len(words) > 15:
        capitalized_words = sum(1 for word in words if word and word[0].isupper())
        if capitalized_words / len(words) > 0.6:
            return True

    return False

def search_and_select_best_record(title: str, author: Optional[str], doc_name: str, skip_large_results: bool = True) -> tuple[Optional[Dict], Optional[str]]:
    """
    根据文件名、论文标题和可选作者搜索元数据，并返回匹配度最高、信息最完整的一条记录。
    将DOI搜索作为最高优先级策略。
    
    Args:
        title: 论文标题 (可能无效)
        author: 第一作者（可选）
        doc_name: 文档的相对路径（用于提取DOI）
        skip_large_results: 是否跳过返回记录过多（>200）的查询（默认: True）
        
    Returns:
        (record, skip_reason): 记录字典和跳过原因
    """
    logging.info(f"\n--- 开始为文档 '{doc_name}' 搜索元数据 ---")
    
    uids = []

    # --- 策略 1: 【新增】DOI优先搜索 ---
    logging.info("阶段1: 尝试DOI优先搜索...")
    doi = _extract_doi_from_path(doc_name)
    if doi:
        logging.info(f"成功从文件名提取到DOI: {doi}")
        query_doi = f'"{doi}"[DOI] OR "{doi}"[AID]'
        uids = get_uids_from_query(query_doi)
        if uids:
            logging.info(f"策略1成功: 使用DOI {doi} 定位到 {len(uids)} 篇文章。跳过标题搜索。")
        else:
            logging.warning(f"策略1警告: 使用DOI {doi} 在PubMed中未找到文章，将回退到标题搜索。")
    else:
        logging.info(f"策略1信息: 未能从文件名中提取DOI，将使用标题搜索。")

    # --- 策略 2: 基于标题的降级搜索 (仅在DOI搜索失败或不可用时执行) ---
    if not uids:
        logging.info("阶段2: 回退到基于标题的搜索策略...")
        logging.info(f"  - 原始标题: {title}")
        if author: logging.info(f"  - 第一作者: {author}")
        
        STOP_WORDS = {
            'a', 'an', 'and', 'the', 'in', 'on', 'of', 'for', 'with', 'is', 'to', 
            'by', 'as', 'at', 'how', 'not', 'or', 'but', 'from', 'was', 'were', 'among'
        }
        normalized_title = _normalize_for_comparison(title)
        keywords = [word for word in normalized_title.split() if word not in STOP_WORDS]
        
        if not keywords:
            logging.error("标题为空或无效，无法进行搜索。")
            return None, "标题为空或无效"

        title_query_part = ' AND '.join(keywords)

        # 策略 2a: 关键词 + 作者
        if author and not uids:
            logging.info(f"  阶段2a: 尝试搜索 (关键词 AND 作者)...")
            query_with_author = f"({title_query_part})[Title] AND ({author})[Author]"
            uids = get_uids_from_query(query_with_author)

        # 策略 2b: 仅关键词
        if not uids:
            logging.info(f"  阶段2b: 尝试搜索 (仅关键词)...")
            query_terms = f"({title_query_part})[Title]"
            uids = get_uids_from_query(query_terms)
    
        # 策略 2c: PubMed自动匹配
        if not uids:
            logging.info(f"  阶段2c: 尝试搜索 (利用PubMed自动匹配)...")
            query_atm = f"{normalized_title}"
            if author: query_atm += f" AND ({author})[Author]"
            uids = get_uids_from_query(query_atm)
        
        if uids:
            logging.info(f"阶段2成功: 基于标题的搜索定位到 {len(uids)} 篇文章。")
        else:
            logging.warning(f"阶段2失败: 所有基于标题的搜索策略均未能找到任何文章。")

    # --- 后续处理 ---
    if not uids:
        logging.warning(f"所有搜索策略（DOI和标题）均未能找到任何匹配的文章。")
        return None, None
    
    # 检查是否返回过多结果
    if skip_large_results and len(uids) > 200:
        skip_reason = f"查询返回了 {len(uids)} 条记录（超过 200 条），可能匹配到过多不相关文献"
        logging.warning(f"⚠️  {skip_reason}，跳过处理。")
        return None, skip_reason

    # 获取记录并进行模糊匹配（这部分逻辑保持不变）
    candidate_records, _ = fetch_records_using_uids(uids, title=title)
    
    # 如果是DOI搜索，结果通常非常精确，可以直接选择第一个
    if doi and candidate_records:
        logging.info("由于使用了DOI搜索，直接选择第一个结果作为最佳匹配。")
        return candidate_records[0], None

    # 如果是标题搜索，则执行原有的模糊匹配和筛选逻辑
    logging.info(f"阶段3: 在 {len(candidate_records)} 个候选结果中进行标题模糊匹配...")
    # ... (此后的模糊匹配、筛选、返回最佳结果的逻辑与你原来的代码完全相同，此处省略)
    fuzzy_matches = []
    FUZZY_MATCH_THRESHOLD = 0.8
    PERFECT_MATCH_THRESHOLD = 0.99

    for record in candidate_records:
        fetched_title = record.get("Title")
        if not fetched_title:
            continue
        
        normalized_fetched_title = _normalize_for_comparison(fetched_title)
        similarity = _calculate_jaccard_similarity(normalized_title, normalized_fetched_title)

        if similarity > PERFECT_MATCH_THRESHOLD:
            if record.get("Abstract", "").strip():
                return record, None
        
        if similarity >= FUZZY_MATCH_THRESHOLD:
            fuzzy_matches.append(record)

    if not fuzzy_matches:
        if candidate_records:
            return candidate_records[0], None
        return None, None
    
    best_match = _select_most_complete_record(fuzzy_matches)
    return best_match, None


# --- 功能函数 ---
def extract_first_author_from_md_file(md_file_path: str) -> Optional[str]:
    """
    使用一套经过优化的启发式规则从 MD 文件中稳定地提取第一作者的全名。
    """
    try:
        with open(md_file_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
    except Exception as e:
        logging.error(f"读取文件 {md_file_path} 时出错: {e}")
        return None

    # 阶段一：定位作者候选区域 (规则优化)
    search_window = lines[1:25]
    author_candidate_block = []
    stop_headings = {'# abstract', '# introduction', '# summary', '# keywords', '# background', '# a b s t r a c t'}
    # 新增：需要过滤掉的元数据行关键词
    meta_keywords = ('citation:', 'doi:', 'https:', 'copyright:', 'published:', 'received:', 'accepted:', 'peer review history:', 'academic editor:', 'data availability statement:')

    for line in search_window:
        stripped_line = line.strip()
        
        # 遇到明确的章节标题时停止
        if stripped_line.lower() in stop_headings:
            break

        # 过滤掉空行、图片链接和特定的元数据行
        if not stripped_line or stripped_line.startswith('![](') or stripped_line.lower().startswith(meta_keywords):
            continue

        # 如果行以'#'开头，先移除'#'及空白
        if stripped_line.startswith('#'):
            stripped_line = stripped_line.lstrip('#').strip()
        
        # 确保处理后的行不为空
        if stripped_line:
            author_candidate_block.append(stripped_line)

    if not author_candidate_block:
        logging.warning(f"在 {md_file_path} 中未能定位到作者候选区域。")
        return None

    # 阶段二：从候选区域提取并清洗第一作者 (规则优化)
    for line in author_candidate_block:
        # 过滤器: 跳过明显的机构/地址行
        if re.match(r'^\d+', line) and any(kw in line.lower() for kw in ['institute', 'university', 'hospital', 'centre', 'department', 'road', 'health']):
            logging.debug(f"跳过可能的机构行: {line}")
            continue

        raw_name = None
        # 规则1: "机构: 作者" 模式 (例如 "EHRA Task Force: Bulent Gorenek...")
        if ':' in line:
            parts = line.split(':', 1)
            # 确保冒号后有内容，并且冒号前不是单个词（避免匹配 "Citation:..." 等）
            if len(parts) > 1 and parts[1].strip() and len(parts[0].split()) > 1:
                raw_name = parts[1].split(',')[0].strip()
        # 规则2: 逗号分隔模式
        elif ',' in line:
            raw_name = line.split(',')[0].strip()
        # 规则3: 单行单作者模式 (作为备用)
        else:
            # 限制长度，避免匹配长段落，且必须包含字母
            if len(line) < 50 and any(char.isalpha() for char in line):
                 raw_name = line.strip()

        if raw_name:
            # 阶段三：清洗与验证 (规则强化)
            
            # 移除括号和其中的内容, 如 (chair)
            cleaned_name = re.sub(r'\s*\([^)]*\)', '', raw_name).strip()
            # 移除 "ID" + 数字的组合
            cleaned_name = re.sub(r'ID\d+', '', cleaned_name, flags=re.IGNORECASE).strip()
            # 移除常见的学位/后缀，注意单词边界\b
            cleaned_name = re.sub(r'\b(MD|PhD|MSc|BSc)\b', '', cleaned_name, flags=re.IGNORECASE).strip()
            # 移除尾随的数字、星号、反斜杠等特殊字符组合
            cleaned_name = re.sub(r'[\d\*\#\†\‡\§\\,;]+$', '', cleaned_name).strip()
            # 移除数字标记, 如 [1] 或 (2)
            cleaned_name = re.sub(r'\s*[\(\[]\d+[\)\]]', '', cleaned_name).strip()
            # 去除可能产生的尾随逗号或分号
            cleaned_name = cleaned_name.rstrip(',;')
            
            # 最终验证：确保名字长度合理，包含空格（姓和名），且不是通用词
            if len(cleaned_name) > 3 and ' ' in cleaned_name and cleaned_name.lower() not in ["authors", "author", "on behalf of the"]:
                logging.info(f"成功从 {md_file_path} 提取到第一作者: {cleaned_name}")
                return cleaned_name

    logging.warning(f"在 {md_file_path} 的候选区域中未能根据规则提取到有效的第一作者。")
    return None

def extract_title_from_md_file(md_file_path: str) -> Optional[str]:
    """
    从单个 MD 文件中提取标题，增加严格的过滤逻辑以避免提取无效内容。
    """
    # 定义无效标题的关键词/片段黑名单
    INVALID_TITLE_FRAGMENTS = {
        # 常见章节名
        "abstract", "introduction", "editorial", "keywords", "key words", "summary",
        "methods", "subjects", "study design", "study population", "materials and methods",
        "scope of the problem", "novelty and significance", "novelty and relevance",
        # 文档状态
        "journal pre-proof", "accepted manuscript", "running title", "original investigation",
        # 作者/机构信息
        "corresponding author:", "address for correspondence:", "publication details:",
        "in response:", "to the editor:", "author:", "authors:",
        # 引用说明
        "see editorial commentary", "opposing viewpoint, see p"
    }

    try:
        with open(md_file_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        
        title_candidates = []
        for line in lines[:15]:  # 扩大搜索范围到前15行
            stripped = line.strip()
            if not stripped.startswith('#'):
                continue

            # 清理行首的'#'和空白
            candidate = stripped.lstrip('#').strip()
            if not candidate:
                continue

            candidate_lower = candidate.lower()

            # 规则1: 检查是否包含黑名单中的任何片段
            if any(frag in candidate_lower for frag in INVALID_TITLE_FRAGMENTS):
                logging.debug(f"已过滤掉包含无效片段的行: '{candidate[:80]}...'")
                continue
            
            # 规则2: 使用正则过滤 "Editorial, see p 123" 或 "see p. 123-456" 等模式
            if re.search(r'\b(see|editorial)\b.*\spp?\.?\s*\d+', candidate_lower):
                logging.debug(f"已过滤掉引用说明模式的行: '{candidate[:80]}...'")
                continue
            
            # 规则3: 过滤掉可能是“人名+头衔”的行
            if len(candidate.split()) < 6 and re.search(r'\b(phd|m\.?d\.?|m\.?b\.?b\.?s\.?|chair)\b', candidate_lower):
                 logging.debug(f"已过滤掉'人名+头衔'模式的行: '{candidate[:80]}...'")
                 continue

            # 规则4: 过滤掉可能是作者列表的行 (沿用之前的逻辑)
            if _is_likely_author_list(candidate):
                logging.debug(f"已过滤掉可能的作者列表行: '{candidate[:80]}...'")
                continue
            
            # 如果通过所有过滤，则视为有效候选
            title_candidates.append(candidate)
        
        if not title_candidates:
            logging.warning(f"在文件 {md_file_path} 中未找到有效的标题候选。")
            return None
        
        # 从所有有效候选中，选择最长的一个作为最终标题
        best_title = max(title_candidates, key=len)
        logging.info(f"已从 {md_file_path} 提取标题: '{best_title[:80]}...'")
        return best_title
            
    except Exception as e:
        logging.error(f"读取文件 {md_file_path} 时出错: {e}")
        return None


def get_titles_and_author_from_md_files(base_path: str = "/Users/pppsy/code/python/NewOpenEvidence/data/output") -> List[Dict[str, Optional[str]]]:
    """
    从指定路径下的所有 MD 文件中提取标题和第一作者。
    
    目录结构示例：
    base_path/
    ├── 1/
    │   └── markdown/
    │       └── 1.md
    ├── 2/
    │   └── markdown/
    │       └── 2.md
    └── ...
    
    Args:
        base_path: MD 文件所在的基础路径
        
    Returns:
        包含 title, author, 和 doc_name 的字典列表（按文件路径排序）
        [{"title": "...", "author": "...", "doc_name": "相对路径"}, ...]
    """
    base_path_obj = Path(base_path)
    if not base_path_obj.exists():
        logging.error(f"路径不存在: {base_path}")
        return []
    
    title_info_list = []
    md_files = []
    
    # 遍历所有子目录，查找 markdown/*.md 文件
    for subdir in sorted(base_path_obj.iterdir()):
        if not subdir.is_dir():
            continue
        
        markdown_dir = subdir / "markdown"
        if not markdown_dir.exists():
            logging.debug(f"跳过目录 {subdir}，未找到 markdown 子目录")
            continue
        
        # 查找该目录下的所有 .md 文件
        for md_file in sorted(markdown_dir.glob("*.md")):
            md_files.append(md_file)
    
    logging.info(f"找到 {len(md_files)} 个 MD 文件，开始提取标题和作者...")
    
    for md_file in md_files:
        title = extract_title_from_md_file(str(md_file))
        author = extract_first_author_from_md_file(str(md_file))

        if title:
            # 计算相对路径（相对于 base_path）
            try:
                relative_path = md_file.relative_to(base_path_obj)
                doc_name = str(relative_path).replace('\\', '/')  # 统一使用 / 作为路径分隔符
            except ValueError:
                # 如果无法计算相对路径，使用文件名
                doc_name = md_file.name
            
            title_info_list.append({
                "title": title,
                "author": author,
                "doc_name": doc_name
            })
            logging.info(f"从 {md_file.name} 提取标题: {title[:80]}...")
            if author:
                logging.info(f"  -> 提取到第一作者: {author}")
            else:
                logging.warning(f"  -> 未能从 {md_file.name} 提取到第一作者")
        else:
            logging.warning(f"未能从 {md_file} 提取标题")
    
    logging.info(f"成功提取 {len(title_info_list)} 个标题/作者信息对")
    return title_info_list


def classify_doc_type(publication_types: List[str]) -> str:
    """
    根据 Publication Types 分类文档类型。
    
    Args:
        publication_types: Publication Types 列表
        
    Returns:
        doc_type: "Unreliable research", "Summary of evidence", "Reliable research", 或 "other"
    """
    if not publication_types:
        return "other"
    
    # 转换为小写以便比较（不区分大小写）
    pub_types_lower = [pt.lower() for pt in publication_types]
    
    # 定义不可靠研究标签（优先级最高）
    unreliable_tags = [
         "comment", "editorial", "letter", "news",
        "preprint",  "video-audio media"
    ]#"research support"不能作为过滤条件
    
    # 定义证据总结标签（只有在不匹配 unreliable_tags 时才检查）

    summary_tags = ["review","practice guideline"]
    
    # 定义可靠研究标签
    reliable_tags = [
        "case reports",
        "clinical trial",
        "clinical trial, phase i",
        "clinical trial, phase ii",
        "clinical trial, phase iii",
        "clinical trial, phase iv",
        "comparative study",
        "equivalence trial",
        "evaluation study",
        "meta-analysis",
        "multicenter study",
        "network meta-analysis",
        "observational study",
        "pragmatic clinical trial",
        "randomized controlled trial",
        "systematic review",
        "validation study",
        "research support"
    ]
    
    # 检查是否包含不可靠研究标签
    for tag in unreliable_tags:
        if any(tag in pt for pt in pub_types_lower):
            return "Unreliable research"
    
    # 检查是否包含证据总结标签
    for tag in summary_tags:
        if any(tag in pt for pt in pub_types_lower):
            return "Summary of evidence"
    
    # 检查是否包含可靠研究标签
    for tag in reliable_tags:
        if any(tag in pt for pt in pub_types_lower):
            return "Reliable research"
    
    # 都不匹配，返回 other
    logging.warning(f"未匹配到已知分类的 Publication Types: {publication_types}")
    return "other"


def determine_analysis_type(doc_type: str, publication_types: List[str]) -> Optional[str]:
    """
    根据 doc_type 和 Publication Types 确定分析类型。
    
    Args:
        doc_type: 文档类型
        publication_types: Publication Types 列表
        
    Returns:
        analysis_type: "PICO", "PI-Co", "PCC", 或 None
    """
    # 只有 Reliable research 才考虑分析类型
    if doc_type != "Reliable research":
        return None
    
    if not publication_types:
        return None
    
    # 转换为小写以便比较
    pub_types_lower = [pt.lower() for pt in publication_types]
    
    # Case Reports -> PCC
    if any("case reports" in pt for pt in pub_types_lower):
        return "PCC"
    
    # Evaluation Study 和 Pragmatic Clinical Trial -> PI-Co
    if any("evaluation study" in pt or "pragmatic clinical trial" in pt for pt in pub_types_lower):
        return "PI-Co"
    
    # 其他可靠研究类型 -> PICO
    return "PICO"


def process_titles_and_get_pub_types(title_info_list: List[Dict[str, str]], json_output_path: str, failed_json_output_path: str = None, base_path: str = None) -> List[str]:
    """
    为给定的标题列表批量获取元数据，保存到单个JSON文件，并返回所有唯一的Publication Types列表。
    
    Args:
        title_info_list: 包含 title, author, 和 doc_name 的字典列表
        json_output_path: 输出 JSON 文件路径（保存找到元数据的文献）
        failed_json_output_path: 失败信息 JSON 文件路径（保存未找到元数据的文献，如果为None则自动生成）
        base_path: 基础路径（用于计算相对路径，已包含在 title_info_list 中，此参数保留用于兼容性）
        
    Returns:
        所有唯一的 Publication Types 列表
    """
    all_metadata = []
    unique_publication_types = set()
    failed_titles = []
    skipped_large_results = []  # 记录因返回记录过多而跳过的文献
    
    # 如果没有指定失败信息JSON路径，自动生成（基于成功JSON路径）
    if failed_json_output_path is None:
        base_dir = os.path.dirname(json_output_path)
        base_name = os.path.basename(json_output_path)
        name_without_ext = os.path.splitext(base_name)[0]
        failed_json_output_path = os.path.join(base_dir, f"{name_without_ext}_failed.json")

    logging.info(f"开始处理 {len(title_info_list)} 个标题...")

    for title_info in title_info_list:
        title = title_info.get("title", "")
        author = title_info.get("author") # 获取作者，可能为None
        doc_name = title_info.get("doc_name", "")
        
        if not title:
            logging.warning(f"标题为空，跳过 doc_name: {doc_name}")
            failed_titles.append({"doc_name": doc_name, "reason": "标题为空"})
            continue
        
        # 使用重构后的函数获取单个标题的最佳匹配记录，传入作者信息
        record, skip_reason = search_and_select_best_record(title ,author, doc_name, skip_large_results=True)
        
        if record:
            # 添加 doc_name 字段
            record["doc_name"] = doc_name
            
            # 分类 doc_type
            pub_types = record.get("Publication Types", [])
            doc_type = classify_doc_type(pub_types)
            record["doc_type"] = doc_type
            
            # 确定 analysis_type
            analysis_type = determine_analysis_type(doc_type, pub_types)
            record["analysis_type"] = analysis_type
            
            all_metadata.append(record)
            
            # 提取 Publication Types 并更新到集合中以保证唯一性
            if pub_types:
                unique_publication_types.update(pub_types)
            
            logging.info(f"成功处理标题并找到PMID: {record.get('Paper_Index')}, doc_type: {doc_type}, analysis_type: {analysis_type}")
        elif skip_reason:
            # 因为返回记录过多而跳过
            skipped_large_results.append({
                "doc_name": doc_name,
                "title": title,
                "reason": skip_reason
            })
            logging.warning(f"⚠️  跳过处理（返回记录过多）")
            logging.warning(f"  - doc_name: {doc_name}")
            logging.warning(f"  - title: {title[:100]}...")
            logging.warning(f"  - 原因: {skip_reason}")
        else:
            # 其他原因导致的失败
            reason = f"PubMed API 未找到匹配的元数据（可能原因：标题不匹配、API 无返回结果、网络问题等）"
            logging.warning(f"未能为标题找到匹配的元数据")
            logging.warning(f"  - doc_name: {doc_name}")
            logging.warning(f"  - title: {title[:100]}...")
            logging.warning(f"  - 原因: {reason}")
            failed_titles.append({
                "doc_name": doc_name,
                "title": title,
                "reason": reason
            })

    # 保存所有收集到的元数据到一个JSON文件
    save_results_to_json(all_metadata, json_output_path)
    
    # 合并所有失败的信息（包括跳过的和未找到的）
    all_failed_titles = failed_titles + skipped_large_results
    
    # 保存未找到元数据的文献信息到单独的JSON文件
    # 即使没有失败项，也创建一个空文件以保持一致性
    save_results_to_json(all_failed_titles, failed_json_output_path, allow_empty=True)
    if all_failed_titles:
        logging.info(f"未找到元数据的文献信息已保存到: {failed_json_output_path}")
    else:
        logging.info(f"所有文献都找到了元数据，创建空的失败信息文件: {failed_json_output_path}")

    # 将集合转换为排序后的列表以便于查看和使用
    possible_pub_types_list = sorted(list(unique_publication_types))

    logging.info("所有标题处理完成。")
    print("\n" + "="*60)
    print("                 功能函数执行总结")
    print("="*60)
    print(f"总共为 {len(all_metadata)} / {len(title_info_list)} 个标题找到了元数据。")
    print(f"所有元数据已统一保存到: {json_output_path}")
    print(f"未找到元数据的文献信息已保存到: {failed_json_output_path}")
    
    # 输出因返回记录过多而跳过的文献
    if skipped_large_results:
        print(f"\n--- ⚠️  因返回记录过多（>200）而跳过的文献 ({len(skipped_large_results)} 个) ---")
        for skipped in skipped_large_results:
            print(f"  - doc_name: {skipped['doc_name']}")
            print(f"    原因: {skipped['reason']}")
            if 'title' in skipped:
                print(f"    标题: {skipped['title'][:80]}...")
        print(f"\n总计跳过 {len(skipped_large_results)} 个文献（返回记录数 > 200）")
    
    if failed_titles:
        print(f"\n--- 未找到元数据的标题 ({len(failed_titles)} 个) ---")
        for failed in failed_titles:
            print(f"  - doc_name: {failed['doc_name']}")
            print(f"    原因: {failed['reason']}")
            if 'title' in failed:
                print(f"    标题: {failed['title'][:80]}...")
    
    print("\n--- 发现的所有可能的 Publication Types 列表 ---")
    # 为了美观，使用json.dumps进行格式化打印
    print(json.dumps(possible_pub_types_list, indent=4))
    print("="*60 + "\n")
    
    return possible_pub_types_list


def retry_failed_titles(failed_json_path: str, success_json_path: str, updated_failed_json_path: str = None) -> Dict[str, int]:
    """
    重新处理之前失败的文献标题，尝试获取元数据。
    
    读取失败信息的JSON文件，重新尝试获取元数据，将新找到的元数据追加到成功JSON文件中，
    并更新失败信息的JSON文件。
    
    Args:
        failed_json_path: 失败信息 JSON 文件路径（包含 title, author, doc_name, reason）
        success_json_path: 成功信息 JSON 文件路径（将追加新找到的元数据）
        updated_failed_json_path: 更新后的失败信息 JSON 文件路径（如果为None则覆盖原文件）
        
    Returns:
        统计信息字典，包含：
        - total_retried: 重新尝试的总数
        - newly_found: 新找到元数据的数量
        - still_failed: 仍然失败的数量
    """
    # 如果没有指定更新后的失败信息路径，则覆盖原文件
    if updated_failed_json_path is None:
        updated_failed_json_path = failed_json_path
    
    # 读取失败信息JSON文件
    try:
        with open(failed_json_path, 'r', encoding='utf-8') as f:
            failed_titles = json.load(f)
    except FileNotFoundError:
        logging.error(f"失败信息文件不存在: {failed_json_path}")
        return {"total_retried": 0, "newly_found": 0, "still_failed": 0}
    except json.JSONDecodeError as e:
        logging.error(f"读取失败信息JSON文件时出错: {e}")
        return {"total_retried": 0, "newly_found": 0, "still_failed": 0}
    
    if not failed_titles:
        logging.info("失败信息文件为空，无需重新处理")
        return {"total_retried": 0, "newly_found": 0, "still_failed": 0}
    
    # 读取已有的成功信息JSON文件（如果存在）
    existing_metadata = []
    if os.path.exists(success_json_path):
        try:
            with open(success_json_path, 'r', encoding='utf-8') as f:
                existing_metadata = json.load(f)
            logging.info(f"读取到 {len(existing_metadata)} 条已有元数据记录")
        except Exception as e:
            logging.warning(f"读取已有成功信息文件时出错: {e}，将创建新文件")
    
    # 获取已有记录的doc_name集合，用于去重
    existing_doc_names = {record.get("doc_name") for record in existing_metadata if record.get("doc_name")}
    
    # 统计信息
    total_retried = len(failed_titles)
    newly_found = 0
    still_failed = []
    new_metadata = []
    unique_publication_types = set()
    
    # 从已有记录中提取Publication Types
    for record in existing_metadata:
        pub_types = record.get("Publication Types", [])
        if pub_types:
            unique_publication_types.update(pub_types)
    
    logging.info(f"开始重新处理 {total_retried} 个失败的标题...")
    
    # 重新处理每个失败的标题
    for failed_info in failed_titles:
        title = failed_info.get("title", "")
        author = failed_info.get("author")  # 可能为None
        doc_name = failed_info.get("doc_name", "")
        
        # 检查是否已经在成功记录中（如果已存在，说明之前已经成功，不需要重新处理，也不应该出现在失败列表中）
        if doc_name in existing_doc_names:
            logging.info(f"跳过已存在的成功记录（不加入失败列表）: {doc_name}")
            continue  # 跳过，不加入 still_failed
        
        if not title:
            logging.warning(f"标题为空，保留在失败列表中: {doc_name}")
            still_failed.append(failed_info)
            continue
        
        # 重新尝试获取元数据（这次不跳过大量结果，因为可能是查询策略的问题）
        logging.info(f"重新尝试获取元数据: {title[:80]}...")
        record, skip_reason = search_and_select_best_record(title, author, skip_large_results=False)
        
        if record:
            # 重新处理成功：添加到成功列表，不加入失败列表
            # 添加 doc_name 字段
            record["doc_name"] = doc_name
            
            # 分类 doc_type
            pub_types = record.get("Publication Types", [])
            doc_type = classify_doc_type(pub_types)
            record["doc_type"] = doc_type
            
            # 确定 analysis_type
            analysis_type = determine_analysis_type(doc_type, pub_types)
            record["analysis_type"] = analysis_type
            
            new_metadata.append(record)
            newly_found += 1
            
            # 提取 Publication Types 并更新到集合中
            if pub_types:
                unique_publication_types.update(pub_types)
            
            logging.info(f"✓ 重新处理成功！找到PMID: {record.get('Paper_Index')}, doc_type: {doc_type}, analysis_type: {analysis_type}")
            # 注意：成功的记录不会加入 still_failed，因此不会出现在更新后的失败JSON中
        elif skip_reason:
            # 重新处理仍然失败：保留在失败列表中
            updated_failed_info = failed_info.copy()
            updated_failed_info["reason"] = f"重新尝试: {skip_reason}"
            still_failed.append(updated_failed_info)
            logging.warning(f"✗ 重新处理仍然失败（返回记录过多）: {doc_name}")
        else:
            # 重新处理仍然失败：保留在失败列表中
            updated_failed_info = failed_info.copy()
            updated_failed_info["reason"] = "重新尝试: PubMed API 未找到匹配的元数据"
            still_failed.append(updated_failed_info)
            logging.warning(f"✗ 重新处理仍然失败（未找到匹配）: {doc_name}")
    
    # 合并新旧元数据
    all_metadata = existing_metadata + new_metadata
    
    # 保存更新后的成功信息JSON文件
    save_results_to_json(all_metadata, success_json_path)
    logging.info(f"更新后的元数据已保存到: {success_json_path} (共 {len(all_metadata)} 条记录)")
    
    # 保存更新后的失败信息JSON文件（覆盖写入，只包含重新处理时仍然失败的记录）
    # 注意：
    # 1. 重新处理成功的记录不会出现在这里，因为它们已经被移除了
    # 2. 如果所有记录都重新处理成功，still_failed 将为空数组 []
    # 3. 这是覆盖写入，不是追加，所以只会包含当前仍然失败的记录
    save_results_to_json(still_failed, updated_failed_json_path, allow_empty=True)
    if still_failed:
        logging.info(f"更新后的失败信息已保存到: {updated_failed_json_path} (共 {len(still_failed)} 条记录，仅包含重新处理时仍然失败的记录)")
    else:
        logging.info(f"所有记录都已重新处理成功！更新后的失败信息文件为空数组: {updated_failed_json_path}")
    
    # 输出统计信息
    print("\n" + "="*60)
    print("                 重新处理失败文献总结")
    print("="*60)
    print(f"重新尝试总数: {total_retried}")
    print(f"新找到元数据: {newly_found}")
    print(f"仍然失败: {len(still_failed)}")
    print(f"更新后的成功记录总数: {len(all_metadata)}")
    print(f"更新后的失败记录总数: {len(still_failed)}")
    print("="*60 + "\n")
    
    return {
        "total_retried": total_retried,
        "newly_found": newly_found,
        "still_failed": len(still_failed)
    }


# --- 主程序入口 ---

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description="从MD文件中提取标题和作者，获取PubMed元数据",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法:
  # 首次处理：从MD文件提取并获取元数据
  python pubmedretriever.py --base-path data/output --output search_results/articles_metadata.json
  
  # 重新处理失败的文献
  python pubmedretriever.py --retry --failed-json search_results/articles_metadata_failed.json --success-json search_results/articles_metadata.json
        """
    )
    
    parser.add_argument(
        "--base-path",
        type=str,
        default="output_test",
        help="MD文件所在的基础路径（默认: /Users/pppsy/code/python/NewOpenEvidence/data/test）"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="search_results/articles_metadata_1111_output.json",
        help="输出JSON文件路径（保存找到元数据的文献，默认: search_results/articles_metadata.json）"
    )
    parser.add_argument(
        "--failed-output",
        type=str,
        default=None,
        help="失败信息JSON文件路径（保存未找到元数据的文献，如果未指定则自动生成）"
    )
    parser.add_argument(
        "--retry",
        action="store_true",
        default=True,
        help="重新处理失败的文献（需要配合--failed-json和--success-json使用）"
    )
    parser.add_argument(
        "--failed-json",
        type=str,
        default="/Users/pppsy/code/python/NewOpenEvidence/data_retrieval/search_results/articles_metadata_1111_output_failed.json",
        help="失败信息JSON文件路径（用于重新处理）"
    )
    parser.add_argument(
        "--success-json",
        type=str,
        default="/Users/pppsy/code/python/NewOpenEvidence/data_retrieval/search_results/articles_metadata_1111_output.json",
        help="成功信息JSON文件路径（用于追加新找到的元数据）"
    )
    parser.add_argument(
        "--updated-failed-json",
        type=str,
        default=None,
        help="更新后的失败信息JSON文件路径（如果未指定则覆盖原文件）"
    )
    
    args = parser.parse_args()
    
    # 如果是重新处理模式
    if args.retry:
        if not args.failed_json or not args.success_json:
            parser.error("重新处理模式需要指定 --failed-json 和 --success-json")
        
        logging.info("=" * 60)
        logging.info("开始重新处理失败的文献...")
        logging.info("=" * 60)
        
        stats = retry_failed_titles(
            failed_json_path=args.failed_json,
            success_json_path=args.success_json,
            updated_failed_json_path=args.updated_failed_json
        )
        
        logging.info("重新处理完成")
        exit(0)
    else:
        # 正常处理模式
        base_path = args.base_path
        output_path = args.output

        title_info_list = get_titles_and_author_from_md_files(base_path)

        if not title_info_list:
            logging.warning("未找到任何标题，程序退出")
            exit(1)

        # 调用功能函数来执行所有操作
        process_titles_and_get_pub_types(
            title_info_list=title_info_list,
            json_output_path=output_path,
            failed_json_output_path=args.failed_output,
            base_path=base_path
        )
