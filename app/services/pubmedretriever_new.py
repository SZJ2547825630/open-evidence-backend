import logging
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import requests
import xmltodict
import xml.etree.ElementTree as ET
from app.utils.llm_config import create_llm_client_from_settings, get_default_llm_model_name
from app.utils.utils.openai_llm import OpenAICompatibleClient


# ----------------------------
# Config
# ----------------------------

BASE_URL_ESEARCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
BASE_URL_EFETCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"

DATABASE = "pubmed"
RETMODE = "xml"
RETTYPE = "medline"

MAX_UIDS_ALLOWED = 200
DEFAULT_MODEL_NAME = get_default_llm_model_name()
ABSTRACT_SUMMARY_MAX_SECTIONS = 3
ABSTRACT_SUMMARY_MAX_LINES = 220
ABSTRACT_SUMMARY_MAX_CHARS = 1200

logger = logging.getLogger(__name__)


# ----------------------------
# Data model
# ----------------------------

@dataclass
class PubmedQueryResult:
    record: Optional[Dict]
    reason: Optional[str] = None   # e.g. "title_empty", "not_found", "too_many_results", "fetch_failed"
    
    # 新增：可观测字段
    extracted_title: Optional[str] = None
    extracted_author: Optional[str] = None
    extracted_doi: Optional[str] = None
    tried_queries: List[str] = field(default_factory=list)
    uid_count: Optional[int] = None
    stage: Optional[str] = None  # e.g. "extract", "esearch", "efetch", "select"
    selected_by: Optional[str] = None  # e.g. "doi", "perfect", "fuzzy", "fallback"


# ----------------------------
# Low-level HTTP
# ----------------------------

def _http_get(url: str, params: dict, timeout: int = 30) -> str:
    """
    极简 HTTP GET：不做复杂 retry/退避（由上层决定是否重试）。
    API 场景下建议你在调用层做整体重试/限流。
    """
    resp = requests.get(url, params=params, timeout=timeout)
    resp.raise_for_status()
    return resp.text


# ----------------------------
# PubMed API
# ----------------------------

def search_uids(query: str) -> List[str]:
    params = {
        "db": DATABASE,
        "term": query,
        "retmax": "10000",
        "retmode": RETMODE,
    }
    try:
        text = _http_get(BASE_URL_ESEARCH, params)
        root = ET.fromstring(text)
        return [e.text for e in root.findall(".//Id") if e.text]
    except Exception as e:
        logger.warning("PubMed esearch failed: %s", e)
        return []


def fetch_records(uids: List[str]) -> List[Dict]:
    if not uids:
        return []
    if len(uids) > MAX_UIDS_ALLOWED:
        # 由上层决定是否跳过/收窄
        return []

    records: List[Dict] = []
    for i in range(0, len(uids), 200):
        chunk = uids[i:i + 200]
        params = {
            "db": DATABASE,
            "id": ",".join(chunk),
            "retmode": RETMODE,
            "rettype": RETTYPE,
        }
        try:
            xml_text = _http_get(BASE_URL_EFETCH, params)
            records.extend(parse_medline(xml_text))
            time.sleep(0.1)  # 避免过快
        except Exception as e:
            logger.warning("PubMed efetch failed: %s", e)
    return records


# ----------------------------
# XML parse
# ----------------------------

def parse_medline(xml_text: str) -> List[Dict]:
    try:
        data = xmltodict.parse(xml_text)
        articles = data.get("PubmedArticleSet", {}).get("PubmedArticle", [])
        if isinstance(articles, dict):
            articles = [articles]

        parsed = []
        for a in articles:
            if isinstance(a, dict):
                rec = parse_single_article(a)
                if rec:
                    parsed.append(rec)
        return parsed
    except Exception as e:
        logger.warning("parse_medline failed: %s", e)
        return []


def parse_single_article(record: dict) -> Dict:
    """
    输出字段保持你原来的结构：
      Paper_Index / Title / Authors / Published / Abstract / Digital Object Identifier / Publication Types
    """
    try:
        med = record.get("MedlineCitation", {})
        art = med.get("Article", {})

        # title
        title = art.get("ArticleTitle")
        if isinstance(title, dict):
            title = title.get("#text")

        # abstract
        abstract_parts = art.get("Abstract", {}).get("AbstractText", "")
        abstract = ""
        if isinstance(abstract_parts, list):
            chunks = []
            for part in abstract_parts:
                if isinstance(part, dict):
                    label = part.get("@Label", "")
                    text = part.get("#text", "")
                    chunks.append(f"{label}: {text}".strip(": ").strip())
                else:
                    chunks.append(str(part))
            abstract = "\n".join([c for c in chunks if c])
        elif isinstance(abstract_parts, dict):
            abstract = abstract_parts.get("#text", "") or ""
        else:
            abstract = str(abstract_parts or "")

        # published
        pub_date_info = (
            art.get("Journal", {})
               .get("JournalIssue", {})
               .get("PubDate", {})
        )
        published = "-".join(filter(None, [
            pub_date_info.get("Year"),
            pub_date_info.get("Month"),
            pub_date_info.get("Day"),
        ])) or None

        # doi: 先从 ELocationID 取
        doi = None
        doi_list = art.get("ELocationID", [])
        if isinstance(doi_list, dict):
            doi_list = [doi_list]
        for item in doi_list:
            if isinstance(item, dict) and item.get("@EIdType") == "doi":
                doi = (item.get("#text") or "").strip() or None
                if doi:
                    break

        # doi: 再从 PubmedData -> ArticleIdList -> ArticleId 取（非常常见）
        if not doi:
            pmdata = record.get("PubmedData", {}) or {}
            aid_list = (pmdata.get("ArticleIdList", {}) or {}).get("ArticleId", [])
            if isinstance(aid_list, dict):
                aid_list = [aid_list]
            for aid in aid_list or []:
                if isinstance(aid, dict) and aid.get("@IdType") == "doi":
                    doi = (aid.get("#text") or "").strip() or None
                    if doi:
                        break

        # pub types
        pub_type_list = art.get("PublicationTypeList", {}).get("PublicationType", [])
        if isinstance(pub_type_list, dict):
            pub_type_list = [pub_type_list]
        publication_types = [pt.get("#text") for pt in pub_type_list if isinstance(pt, dict) and pt.get("#text")]

        # authors
        authors = []
        author_list = art.get("AuthorList", {}).get("Author", [])
        if isinstance(author_list, dict):
            author_list = [author_list]
        for au in author_list or []:
            if not isinstance(au, dict):
                continue
            fn, ln = au.get("ForeName"), au.get("LastName")
            full = f"{fn or ''} {ln or ''}".strip()
            if full:
                authors.append(full)

        pmid = med.get("PMID", {}).get("#text")

        return {
            "Paper_Index": pmid,
            "Title": title,
            "Authors": authors,
            "Published": published,
            "Abstract": abstract,
            "Digital Object Identifier": doi,
            "Publication Types": publication_types,
        }
    except Exception as e:
        logger.warning("parse_single_article failed: %s", e)
        return {}


# ----------------------------
# Heuristics helpers
# ----------------------------

_STOP_WORDS = {
    "a", "an", "and", "the", "in", "on", "of", "for", "with", "is", "to",
    "by", "as", "at", "how", "not", "or", "but", "from", "was", "were", "among"
}

_INVALID_TITLE_FRAGMENTS = {
    "abstract", "introduction", "editorial", "keywords", "key words", "summary",
    "methods", "subjects", "study design", "study population", "materials and methods",
    "scope of the problem", "novelty and significance", "novelty and relevance",
    "journal pre-proof", "accepted manuscript", "running title", "original investigation",
    "corresponding author:", "address for correspondence:", "publication details:",
    "in response:", "to the editor:", "author:", "authors:",
    "see editorial commentary", "opposing viewpoint, see p"
}

_SKIP_SECTION_HEADINGS = {
    "document reviewers",
    "table of contents",
    "abbreviations and acronyms",
    "keywords",
    "references",
    "reference",
    "online publish-ahead-of-print",
}

def normalize_title(text: str) -> str:
    if not text:
        return ""
    text = text.replace("\u00A0", " ")
    text = re.sub(r"\(.*?\)", " ", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    return re.sub(r"\s+", " ", text).strip()


def jaccard_similarity(t1: str, t2: str) -> float:
    if not t1 or not t2:
        return 0.0
    s1, s2 = set(t1.split()), set(t2.split())
    inter = len(s1 & s2)
    uni = len(s1 | s2)
    return inter / uni if uni else 0.0


def extract_doi_from_path(path_str: str) -> Optional[str]:
    if not path_str:
        return None
    normalized_path = path_str.replace("_", "/").replace("\\", "/")
    doi_pattern = r"(10\.\d{4,9}/(?:(?!/markdown/|\.md)[\S])+)"

    m = re.search(doi_pattern, normalized_path, re.IGNORECASE)
    if not m:
        return None
    doi = m.group(1).strip().rstrip("/")
    return doi


def is_likely_author_list(line: str) -> bool:
    if line.count(",") > 5 or line.count("*") > 2 or len(re.findall(r"\d", line)) > 8:
        return True
    author_keywords = ["on behalf of", "investigators", "et al", "working group", "task force"]
    if any(k in line.lower() for k in author_keywords):
        return True
    words = line.split()
    if len(words) > 15:
        caps = sum(1 for w in words if w and w[0].isupper())
        if caps / len(words) > 0.6:
            return True
    return False


# ----------------------------
# MD extraction
# ----------------------------

def extract_title_from_md_file(md_file_path: str) -> Optional[str]:
    try:
        lines = Path(md_file_path).read_text(encoding="utf-8").splitlines()
    except Exception as e:
        logger.warning("read md failed: %s", e)
        return None

    candidates: List[str] = []
    for line in lines[:15]:
        s = line.strip()
        if not s.startswith("#"):
            continue

        cand = s.lstrip("#").strip()
        if not cand:
            continue
        low = cand.lower()

        if any(frag in low for frag in _INVALID_TITLE_FRAGMENTS):
            continue
        if re.search(r"\b(see|editorial)\b.*\spp?\.?\s*\d+", low):
            continue
        if len(cand.split()) < 6 and re.search(r"\b(phd|m\.?d\.?|m\.?b\.?b\.?s\.?|chair)\b", low):
            continue
        if is_likely_author_list(cand):
            continue

        candidates.append(cand)

    if not candidates:
        return None

    # 仍保留你原来的策略：取最长
    return max(candidates, key=len)


def extract_first_author_from_md_file(md_file_path: str) -> Optional[str]:
    try:
        lines = Path(md_file_path).read_text(encoding="utf-8").splitlines()
    except Exception as e:
        logger.warning("read md failed: %s", e)
        return None

    search_window = lines[1:25]
    stop_headings = {"# abstract", "# introduction", "# summary", "# keywords", "# background", "# a b s t r a c t"}
    meta_keywords = (
        "citation:", "doi:", "https:", "copyright:", "published:", "received:",
        "accepted:", "peer review history:", "academic editor:", "data availability statement:"
    )

    block: List[str] = []
    for line in search_window:
        s = line.strip()
        if not s:
            continue
        if s.lower() in stop_headings:
            break
        if s.startswith("![]("):
            continue
        if s.lower().startswith(meta_keywords):
            continue
        if s.startswith("#"):
            s = s.lstrip("#").strip()
        if s:
            block.append(s)

    for line in block:
        if re.match(r"^\d+", line) and any(k in line.lower() for k in ["institute", "university", "hospital", "centre", "department", "road", "health"]):
            continue

        raw = None
        if ":" in line:
            parts = line.split(":", 1)
            if len(parts) > 1 and parts[1].strip() and len(parts[0].split()) > 1:
                raw = parts[1].split(",")[0].strip()
        elif "," in line:
            raw = line.split(",")[0].strip()
        else:
            if len(line) < 50 and any(ch.isalpha() for ch in line):
                raw = line.strip()

        if not raw:
            continue

        cleaned = re.sub(r"\s*\([^)]*\)", "", raw).strip()
        cleaned = re.sub(r"ID\d+", "", cleaned, flags=re.IGNORECASE).strip()
        cleaned = re.sub(r"\b(MD|PhD|MSc|BSc)\b", "", cleaned, flags=re.IGNORECASE).strip()
        cleaned = re.sub(r"[\d\*\#\†\‡\§\\,;]+$", "", cleaned).strip()
        cleaned = re.sub(r"\s*[\(\[]\d+[\)\]]", "", cleaned).strip()
        cleaned = cleaned.rstrip(",;")

        if len(cleaned) > 3 and " " in cleaned and cleaned.lower() not in {"authors", "author", "on behalf of the"}:
            return cleaned

    return None


def iter_mineru_md_files(base_path: str) -> List[Path]:
    """
    更通用的 mineru md 遍历：
    - 会递归搜索 base_path 下所有 markdown/*.md
    """
    root = Path(base_path)
    if not root.exists():
        return []
    return sorted(root.glob("**/markdown/*.md"))


# ----------------------------
# LLM abstract补全
# ----------------------------

def _create_llm_client(model_name: Optional[str] = None) -> Optional[OpenAICompatibleClient]:
    try:
        return create_llm_client_from_settings(model_name=model_name or DEFAULT_MODEL_NAME)
    except ValueError as e:
        logger.warning("%s", e)
        return None


def _extract_md_sections_text(md_file_path: str, max_sections: int, max_lines: int) -> str:
    try:
        lines = Path(md_file_path).read_text(encoding="utf-8").splitlines()
    except Exception as e:
        logger.warning("read md failed: %s", e)
        return ""

    section_blocks: List[str] = []
    current_heading = None
    current_lines: List[str] = []

    def _flush_section() -> None:
        if not current_heading:
            return
        heading_lower = current_heading.lower().strip()
        if heading_lower in _SKIP_SECTION_HEADINGS:
            return
        content = "\n".join(l for l in current_lines if l.strip())
        if not content:
            return
        section_blocks.append(f"## {current_heading}\n{content}")

    for line in lines:
        if re.match(r"^#\s+", line):
            _flush_section()
            current_heading = line.lstrip("#").strip()
            current_lines = []
        else:
            current_lines.append(line)
        if sum(block.count("\n") + 1 for block in section_blocks) >= max_lines:
            break

    _flush_section()

    if not section_blocks:
        fallback = [l for l in lines if l.strip()][:max_lines]
        return "\n".join(fallback)

    selected = section_blocks[:max_sections]
    combined = "\n\n".join(selected)
    combined_lines = combined.splitlines()[:max_lines]
    return "\n".join(combined_lines)


def _build_abstract_summary_prompt(title: str, content: str) -> str:
    title_part = f"Title: {title}\n\n" if title else ""
    return (
        "You are a medical abstract assistant. Based on the content below, generate a concise, "
        "objective summary suitable as a paper abstract. Requirements:\n"
        "1) Output must be in English;\n"
        "2) Do not fabricate information not present in the content;\n"
        "3) Do not output lists or headings; only 1-2 paragraphs of plain text;\n"
        f"4) No more than {ABSTRACT_SUMMARY_MAX_CHARS} characters.\n\n"
        f"{title_part}Content:\n{content}"
    )


def summarize_abstract_from_md(
    md_file_path: str,
    title: str,
    model_name: Optional[str] = None,
    max_sections: int = ABSTRACT_SUMMARY_MAX_SECTIONS,
    max_lines: int = ABSTRACT_SUMMARY_MAX_LINES,
) -> Optional[str]:
    content = _extract_md_sections_text(md_file_path, max_sections=max_sections, max_lines=max_lines)
    if not content:
        return None
    client = _create_llm_client(model_name=model_name)
    if not client:
        return None
    try:
        prompt = _build_abstract_summary_prompt(title=title, content=content)
        summary = client.simple_chat(message=prompt, temperature=0.2, max_tokens=512)
        return summary.strip() if summary else None
    except Exception as e:
        logger.warning("LLM abstract summary failed: %s", e)
        return None


# ----------------------------
# Doc type (新版规则保留)
# ----------------------------

def classify_doc_type(publication_types: List[str]) -> str:
    if not publication_types:
        return "other"

    pub_types_lower = [pt.lower().strip() for pt in publication_types if pt]

    unreliable_tags = [
        "comment", "editorial", "letter", "news", "newspaper article", "preprint",
        "retracted publication", "retraction of publication", "published erratum",
        "expression of concern", "video-audio media", "interview", "biography",
        "portrait", "congresses",
    ]
    if any(any(tag in pt for pt in pub_types_lower) for tag in unreliable_tags):
        return "Unreliable research"

    summary_tags = [
        "review", "systematic review", "meta-analysis", "network meta-analysis",
        "practice guideline", "guideline", "consensus development conference",
        "consensus development conference, nih", "recommendation", "position statement",
    ]
    if any(any(tag in pt for pt in pub_types_lower) for tag in summary_tags):
        return "Summary of evidence"

    reliable_tags = [
        "case reports", "clinical trial", "clinical trial, phase i", "clinical trial, phase ii",
        "clinical trial, phase iii", "clinical trial, phase iv", "randomized controlled trial",
        "controlled clinical trial", "pragmatic clinical trial", "comparative study",
        "equivalence trial", "evaluation study", "multicenter study", "observational study",
        "validation study", "research support", "journal article", "technical report",
    ]
    if any(any(tag in pt for pt in pub_types_lower) for tag in reliable_tags):
        return "Reliable research"

    permissive_attrs = {"english abstract", "comparative study", "journal article"}
    if all(pt in permissive_attrs for pt in pub_types_lower) and "journal article" in pub_types_lower:
        return "Reliable research"

    return "other"


def determine_analysis_type(doc_type: str, publication_types: List[str]) -> Optional[str]:
    if doc_type != "Reliable research":
        return None
    if not publication_types:
        return None

    pub_types_lower = [pt.lower() for pt in publication_types]
    if any("case reports" in pt for pt in pub_types_lower):
        return "PCC"
    if any(("evaluation study" in pt) or ("pragmatic clinical trial" in pt) for pt in pub_types_lower):
        return "PI-Co"
    return "PICO"


# ----------------------------
# Best-match selection (core)
# ----------------------------

def _select_most_complete_record(records: List[Dict]) -> Optional[Dict]:
    if not records:
        return None
    if len(records) == 1:
        return records[0]
    return max(records, key=lambda r: (len((r.get("Abstract") or "")), r.get("Digital Object Identifier") is not None))


def search_and_select_best_record(title: str, author: Optional[str], doc_name: str) -> PubmedQueryResult:
    """
    核心检索逻辑（增强版）：
    1) path 中 DOI 优先（即使 title 为空也会走）
    2) Title 关键词（可带 author）
    3) PubMed ATM（全文 query）
    4) 根据标题相似度筛选最佳 record
    """
    qr = PubmedQueryResult(
        record=None,
        extracted_title=title or None,
        extracted_author=author,
        extracted_doi=None,
        tried_queries=[],
        stage="extract",
    )

    doi = extract_doi_from_path(doc_name)
    qr.extracted_doi = doi

    uids: List[str] = []

    # 1) DOI 优先：不依赖 title
    if doi:
        q1 = f"\"{doi}\"[DOI] OR \"{doi}\"[AID]"
        qr.tried_queries.append(q1)
        qr.stage = "esearch"
        uids = search_uids(q1)

    # 如果 DOI 已命中但数量过大/为0，会继续走 title/ATM（更稳）
    # 但如果 title 为空且 DOI 没命中：才真正 title_empty
    normalized = normalize_title(title) if title else ""
    if (not uids) and normalized:
        keywords = [w for w in normalized.split() if w not in _STOP_WORDS]
        if keywords:
            title_query_part = " AND ".join(keywords)
            if author:
                q2 = f"({title_query_part})[Title] AND ({author})[Author]"
                qr.tried_queries.append(q2)
                qr.stage = "esearch"
                uids = search_uids(q2)
            if not uids:
                q3 = f"({title_query_part})[Title]"
                qr.tried_queries.append(q3)
                qr.stage = "esearch"
                uids = search_uids(q3)

    # 3) ATM 兜底
    if not uids and normalized:
        q4 = normalized
        if author:
            q4 = f"{q4} AND ({author})[Author]"
        qr.tried_queries.append(q4)
        qr.stage = "esearch"
        uids = search_uids(q4)

    # 到这里还没 uid：区分原因
    if not uids:
        if not doi and not normalized:
            qr.reason = "title_empty"
        else:
            qr.reason = "not_found"
        qr.uid_count = 0
        return qr

    qr.uid_count = len(uids)
    if len(uids) > MAX_UIDS_ALLOWED:
        qr.reason = f"too_many_results:{len(uids)}"
        return qr

    qr.stage = "efetch"
    records = fetch_records(uids)
    if not records:
        qr.reason = "fetch_failed"
        return qr

    # DOI 命中：优先找 DOI 完全一致的记录
    if doi:
        for r in records:
            if (r.get("Digital Object Identifier") or "").strip().lower() == doi.strip().lower():
                # 回填兜底：防止解析不到 DOI
                if not (r.get("Digital Object Identifier") or "").strip():
                    r = dict(r)
                    r["Digital Object Identifier"] = doi
                qr.record = r
                qr.selected_by = "doi"
                qr.stage = "select"
                return qr

        # 找不到完全一致也别丢：退回第一条，但仍然回填 extracted doi
        r0 = records[0]
        if not (r0.get("Digital Object Identifier") or "").strip():
            r0 = dict(r0)
            r0["Digital Object Identifier"] = doi
        qr.record = r0
        qr.selected_by = "doi_fallback"
        qr.stage = "select"
        return qr


    # 标题模糊匹配
    qr.stage = "select"
    FUZZY = 0.8
    PERFECT = 0.99

    fuzzy_matches: List[Dict] = []
    for r in records:
        t = r.get("Title")
        if not t:
            continue
        sim = jaccard_similarity(normalized, normalize_title(t))
        if sim >= PERFECT and (r.get("Abstract") or "").strip():
            qr.record = r
            qr.selected_by = "perfect"
            return qr
        if sim >= FUZZY:
            fuzzy_matches.append(r)

    if fuzzy_matches:
        qr.record = _select_most_complete_record(fuzzy_matches)
        qr.selected_by = "fuzzy"
        return qr

    qr.record = records[0]
    qr.selected_by = "fallback"
    return qr



# ----------------------------
# High-level helper: md -> record
# ----------------------------

def enrich_record_with_types(record: Dict, doc_name: str) -> Dict:
    """
    给 record 加上 doc_name / doc_type / analysis_type
    """
    record = dict(record)
    record["doc_name"] = doc_name
    pub_types = record.get("Publication Types", []) or []
    doc_type = classify_doc_type(pub_types)
    record["doc_type"] = doc_type
    record["analysis_type"] = determine_analysis_type(doc_type, pub_types)
    return record


def md_file_to_pubmed_record(md_path: str, base_path: Optional[str] = None) -> PubmedQueryResult:
    md_file = Path(md_path)
    title = extract_title_from_md_file(str(md_file))
    author = extract_first_author_from_md_file(str(md_file))

    doc_name = md_file.name
    if base_path:
        try:
            doc_name = str(md_file.relative_to(Path(base_path))).replace("\\", "/")
        except Exception:
            doc_name = md_file.name

    qr = search_and_select_best_record(title=title or "", author=author, doc_name=doc_name)

    # 保证失败时也能看到抽取结果
    qr.extracted_title = qr.extracted_title or title
    qr.extracted_author = qr.extracted_author or author
    qr.extracted_doi = qr.extracted_doi or extract_doi_from_path(doc_name)

    if qr.record:
        enriched = enrich_record_with_types(qr.record, doc_name)
        abstract = (enriched.get("Abstract") or "").strip()
        if not abstract:
            llm_title = (enriched.get("Title") or title or "").strip()
            llm_summary = summarize_abstract_from_md(md_file_path=str(md_file), title=llm_title)
            if llm_summary:
                enriched["Abstract"] = llm_summary
        return PubmedQueryResult(
            record=enriched,
            extracted_title=qr.extracted_title,
            extracted_author=qr.extracted_author,
            extracted_doi=qr.extracted_doi,
            tried_queries=qr.tried_queries,
            uid_count=qr.uid_count,
            stage=qr.stage,
            selected_by=qr.selected_by,
        )
    return qr
