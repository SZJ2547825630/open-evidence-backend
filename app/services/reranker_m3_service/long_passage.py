from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class LongPassageConfig:
    """
    Controls long-passage handling for rerankers.
    """

    enabled: bool = True
    max_passage_tokens: Optional[int] = None  # if None, inferred from model_name
    pool_score_threshold: float = 0.0


def infer_model_max_tokens(model_name_or_path: str) -> int:
    """
    Infer max tokens for known reranker models.
    """
    name = (model_name_or_path or "").lower()
    if "bge-reranker-v2-m3" in name or name.endswith("/bge-reranker-v2-m3"):
        return 8192
    if "bge-reranker-v2-minicpm-layerwise" in name or "minicpm-layerwise" in name:
        return 2048
    return 2048


@lru_cache(maxsize=4)
def _get_tokenizer(model_name_or_path: str):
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
    return max(0, len(text or "") // 4)


def _split_into_sentences(text: str) -> List[str]:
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
    if not out and text.strip():
        out = [text.strip()]
    return out


def split_long_passage(
    passage: str,
    *,
    model_name_or_path: str,
    max_tokens: int,
) -> List[str]:
    if not passage or not passage.strip():
        return [""]

    sentences = _split_into_sentences(passage)
    chunks: List[str] = []
    cur = ""
    cur_tokens = 0

    for sent in sentences:
        sent_tokens = count_tokens(sent, model_name_or_path=model_name_or_path)

        if sent_tokens > max_tokens:
            if cur:
                chunks.append(cur)
                cur = ""
                cur_tokens = 0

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

