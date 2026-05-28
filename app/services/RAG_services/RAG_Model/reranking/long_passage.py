from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from typing import Iterable, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class LongPassageConfig:
    """
    Controls long-passage handling for rerankers.

    Algorithm (per spec):
    1) If passage exceeds model token limit, split passage into sentence-level chunks.
    2) Score each (query, chunk) independently.
    3) Passage score = average(scores where score > threshold).
       If no chunk score exceeds threshold, we fall back to max(scores) to avoid collapsing to 0.
    """

    enabled: bool = True
    max_passage_tokens: Optional[int] = None  # if None, inferred from model_name
    pool_score_threshold: float = 0.0


def infer_model_max_tokens(model_name_or_path: str) -> int:
    """
    Infer max tokens for known reranker models.

    Notes from user:
    - BAAI/bge-reranker-v2-m3: tokenizer.model_max_length = 8192
    - BAAI/bge-reranker-v2-minicpm-layerwise: config.max_position_embeddings = 2048
    """
    name = (model_name_or_path or "").lower()
    if "bge-reranker-v2-m3" in name or name.endswith("/bge-reranker-v2-m3"):
        return 8192
    if "bge-reranker-v2-minicpm-layerwise" in name or "minicpm-layerwise" in name:
        return 2048
    # Conservative default for reranker-style encoders
    return 2048


def _is_local_model_path(model_name_or_path: str) -> bool:
    """
    判断是否为本地路径，避免将 HuggingFace 模型 ID（如 bge-reranker-v2-m3-free）
    传给 from_pretrained 从而触发对 huggingface.co 的请求（例如 API 模式下 TPM 估算用的 provider model 名）。
    """
    if not model_name_or_path or not isinstance(model_name_or_path, str):
        return False
    s = model_name_or_path.strip()
    if os.path.isabs(s):
        return True
    if ".cache" in s or s.startswith("./") or s.startswith("../"):
        return True
    expanded = os.path.expanduser(s)
    if os.path.exists(expanded):
        return True
    return False


@lru_cache(maxsize=4)
def _get_tokenizer(model_name_or_path: str):
    """
    Best-effort tokenizer loader for token counting and fallback splitting.

    Only loads from disk when model_name_or_path looks like a local path;
    otherwise returns None so callers use heuristic counts. This avoids
    triggering HuggingFace API when API-mode reranker passes provider model
    names (e.g. "bge-reranker-v2-m3-free") for TPM estimation.
    """
    if not _is_local_model_path(model_name_or_path):
        return None
    try:
        from transformers import AutoTokenizer  # type: ignore
    except Exception:
        return None
    try:
        return AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=True)
    except Exception:
        return None


def count_tokens(text: str, *, model_name_or_path: str) -> int:
    tok = _get_tokenizer(model_name_or_path)
    if tok is not None:
        try:
            return len(tok.encode(text or "", add_special_tokens=False))
        except Exception:
            pass
    # Heuristic fallback: 1 token ~= 4 chars (same idea as TextIndexer)
    return max(0, len(text or "") // 4)


def _split_into_sentences(text: str) -> List[str]:
    """
    Sentence split using the same separators as indexing/retrieval code:
    . ! ? 。 ！ ？ and newline.
    """
    import re

    if not text:
        return []
    sentence_pattern = r"([.!?。！？\n]+)"
    parts = re.split(sentence_pattern, text)

    out: List[str] = []
    for i in range(0, len(parts) - 1, 2):
        if i + 1 < len(parts):
            sent = (parts[i] + parts[i + 1]).strip()
        else:
            sent = parts[i].strip()
        if sent:
            out.append(sent)
    # If regex couldn't split (no separators), keep as one "sentence"
    if not out and text.strip():
        out = [text.strip()]
    return out


def split_long_passage(
    passage: str,
    *,
    model_name_or_path: str,
    max_tokens: int,
) -> List[str]:
    """
    Split a passage into chunks whose token count stays <= max_tokens.

    Primary strategy: sentence-level packing.
    Fallback for a single "sentence" longer than max_tokens: rough char-window split.
    """
    if not passage or not passage.strip():
        return [""]

    sentences = _split_into_sentences(passage)
    chunks: List[str] = []
    cur = ""
    cur_tokens = 0

    for sent in sentences:
        sent_tokens = count_tokens(sent, model_name_or_path=model_name_or_path)

        # Too-long sentence: fallback to char-window split (best-effort)
        if sent_tokens > max_tokens:
            # flush current
            if cur:
                chunks.append(cur)
                cur = ""
                cur_tokens = 0

            # Approximate char window
            approx_chars = max(256, max_tokens * 4)
            start = 0
            while start < len(sent):
                sub = sent[start : start + approx_chars]
                sub = sub.strip()
                if sub:
                    chunks.append(sub)
                start += approx_chars
            continue

        if cur_tokens + sent_tokens > max_tokens and cur:
            chunks.append(cur)
            cur = sent
            cur_tokens = sent_tokens
        else:
            if cur:
                cur = f"{cur} {sent}"
                cur_tokens += sent_tokens
            else:
                cur = sent
                cur_tokens = sent_tokens

    if cur:
        chunks.append(cur)
    return chunks or [passage]


def pool_chunk_scores(scores: Sequence[float], *, threshold: float) -> float:
    """
    Pool chunk scores into a passage score.

    Spec: average(scores where score > threshold). If no scores pass, fallback to max(scores).
    """
    if not scores:
        return 0.0
    kept = [float(s) for s in scores if float(s) > float(threshold)]
    if kept:
        return sum(kept) / len(kept)
    return max(float(s) for s in scores)


def expand_pairs_for_long_passages(
    pairs: Sequence[Tuple[str, str]],
    *,
    model_name_or_path: str,
    cfg: LongPassageConfig,
) -> tuple[List[Tuple[str, str]], List[List[int]]]:
    """
    Expand (query, passage) pairs to (query, chunk) pairs for long passages.

    Returns:
    - expanded_pairs: flat list of (query, chunk)
    - mapping: for each original pair i, list of indices into expanded_pairs
    """
    max_tokens = cfg.max_passage_tokens or infer_model_max_tokens(model_name_or_path)
    expanded: List[Tuple[str, str]] = []
    mapping: List[List[int]] = []

    for q, p in pairs:
        p = p or ""
        if cfg.enabled and count_tokens(p, model_name_or_path=model_name_or_path) > max_tokens:
            chunks = split_long_passage(p, model_name_or_path=model_name_or_path, max_tokens=max_tokens)
        else:
            chunks = [p]

        idxs: List[int] = []
        for ch in chunks:
            idxs.append(len(expanded))
            expanded.append((q or "", ch or ""))
        mapping.append(idxs)

    return expanded, mapping

