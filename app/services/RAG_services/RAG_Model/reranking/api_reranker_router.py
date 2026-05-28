"""
API 模式 Reranker：通过配置文件管理多个供应商，顺序调用，失败则尝试下一个。
支持 TPM 限速、429 熔断与重试、长文本拆分与合并。
"""
from __future__ import annotations

import json
import logging
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock, Semaphore
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .base import BaseReranker
from .long_passage import LongPassageConfig, expand_pairs_for_long_passages, pool_chunk_scores, count_tokens

logger = logging.getLogger(__name__)


@dataclass
class _ProviderClient:
    name: str
    base_url: str
    api_key: str
    model: str
    auth_header: str = "Authorization"
    auth_prefix: str = "Bearer "
    timeout_s: float = 30.0
    max_retries: int = 2
    backoff_s: float = 0.5
    max_docs_per_request: int = 100
    max_query_chars: int = 1024
    max_doc_chars: int = 4000
    max_concurrency: int = 1
    retry_after_max_s: float = 30.0
    tpm_limit: int = 20000
    tpm_window_s: float = 60.0
    tpm_max_wait_s: float = 120.0
    max_429_retries: int = 1

    _semaphore: Semaphore = field(default_factory=lambda: Semaphore(1), init=False, repr=False)
    _tpm_lock: Lock = field(default_factory=Lock, init=False, repr=False)
    _tpm_window_start: float = field(default=0.0, init=False, repr=False)
    _tpm_tokens_used: int = field(default=0, init=False, repr=False)

    def __post_init__(self) -> None:
        self._semaphore = Semaphore(max(1, int(self.max_concurrency)))
        self._tpm_window_start = time.monotonic()

    def _estimate_tokens(self, query: str, docs: List[str]) -> int:
        q_tokens = count_tokens(query or "", model_name_or_path=self.model)
        total = 0
        for d in docs:
            d_tokens = count_tokens(d or "", model_name_or_path=self.model)
            total += q_tokens + d_tokens
        return total

    def _acquire_tpm_budget(self, tokens: int) -> None:
        if tokens <= 0:
            return
        limit = max(1, int(self.tpm_limit or 20000))
        window_s = float(self.tpm_window_s or 60.0)
        max_wait = float(self.tpm_max_wait_s or 120.0)
        waited = 0.0
        while True:
            with self._tpm_lock:
                now = time.monotonic()
                elapsed = now - self._tpm_window_start
                if elapsed >= window_s:
                    self._tpm_window_start = now
                    self._tpm_tokens_used = 0
                if self._tpm_tokens_used + tokens <= limit:
                    self._tpm_tokens_used += tokens
                    return
                sleep_s = max(0.0, window_s - elapsed)
            if sleep_s <= 0:
                continue
            if waited + sleep_s > max_wait:
                raise TimeoutError(
                    f"{self.name} TPM 限速等待超时: waited={waited:.1f}s limit={limit} window_s={window_s}"
                )
            logger.info(
                "%s TPM 限速等待: need=%s used=%s limit=%s sleep=%.2fs",
                self.name,
                tokens,
                self._tpm_tokens_used,
                limit,
                sleep_s,
            )
            time.sleep(sleep_s)
            waited += sleep_s

    def _reset_tpm_window(self) -> None:
        """收到 429 后调用，重置 TPM 窗口，避免下一请求立即打满配额再次 429。"""
        with self._tpm_lock:
            self._tpm_window_start = time.monotonic()
            self._tpm_tokens_used = 0

    def _post_json(self, payload: Dict[str, Any], *, est_tokens: int) -> Dict[str, Any]:
        if not self.api_key:
            raise ValueError(f"{self.name} API Key 未配置")
        data = json.dumps(payload).encode("utf-8")
        req = Request(self.base_url, data=data, method="POST")
        req.add_header("Content-Type", "application/json")
        req.add_header(self.auth_header, f"{self.auth_prefix}{self.api_key}")
        attempts = max(0, int(self.max_retries))
        max_429 = max(0, int(self.max_429_retries))
        self._semaphore.acquire()
        try:
            self._acquire_tpm_budget(est_tokens)
            retries_429_done = 0
            for i in range(attempts + 1):
                try:
                    with urlopen(req, timeout=self.timeout_s) as resp:  # nosec - outbound API call
                        raw = resp.read().decode("utf-8")
                    return json.loads(raw)
                except HTTPError as e:
                    body = ""
                    try:
                        body = e.read().decode("utf-8")
                    except Exception:
                        body = ""
                    if body:
                        logger.warning("%s API 错误响应: %s", self.name, body)
                    status = getattr(e, "code", None)
                    if status in {408, 429} or (status is not None and status >= 500):
                        is_429 = status == 429
                        if is_429:
                            retries_429_done += 1
                            if retries_429_done > max_429:
                                logger.warning(
                                    "%s 收到 429，已达 429 重试上限 (max_429_retries=%s)，不再重试，切换下一供应商",
                                    self.name,
                                    max_429,
                                )
                                raise
                        if i < attempts:
                            retry_after = None
                            try:
                                ra = e.headers.get("Retry-After")
                                if ra:
                                    retry_after = float(ra)
                            except Exception:
                                retry_after = None
                            base_sleep = self.backoff_s * (2 ** i)
                            jitter = random.uniform(0, self.backoff_s)
                            sleep_s = base_sleep + jitter
                            if retry_after is not None:
                                sleep_s = max(sleep_s, min(retry_after, self.retry_after_max_s))
                            time.sleep(sleep_s)
                            if is_429:
                                self._reset_tpm_window()
                            continue
                    raise
                except URLError:
                    if i < attempts:
                        time.sleep(self.backoff_s * (2 ** i))
                        continue
                    raise
        finally:
            self._semaphore.release()

    def _extract_scores(self, resp: Dict[str, Any], size: int) -> List[float]:
        candidates: Any = None
        if isinstance(resp, dict):
            for key in ("results", "data", "rerank", "scores"):
                if key in resp:
                    candidates = resp.get(key)
                    break
        if candidates is None:
            raise RuntimeError(f"{self.name} 响应无法解析: {resp}")

        if isinstance(candidates, list):
            if candidates and isinstance(candidates[0], (int, float)):
                scores = [float(s) for s in candidates]
            else:
                scores = [float("-inf")] * size
                for item in candidates:
                    if not isinstance(item, dict):
                        continue
                    idx = item.get("index")
                    score = (
                        item.get("score")
                        or item.get("relevance_score")
                        or item.get("relevance")
                        or item.get("rerank_score")
                    )
                    if idx is None or score is None:
                        continue
                    if 0 <= int(idx) < size:
                        scores[int(idx)] = float(score)
        else:
            raise RuntimeError(f"{self.name} 响应格式不支持: {resp}")

        if len(scores) < size:
            scores.extend([float("-inf")] * (size - len(scores)))
        return scores[:size]

    def compute_scores(
        self,
        pairs: Sequence[Tuple[str, str]],
        *,
        top_k: Optional[int],
        long_passage: Optional[LongPassageConfig],
    ) -> List[float]:
        if not pairs:
            return []

        effective_top_k = top_k
        if effective_top_k is not None and int(effective_top_k) > 0:
            top_k_i = min(int(effective_top_k), len(pairs))
        else:
            top_k_i = len(pairs)

        pairs_to_score = list(pairs[:top_k_i])
        out = [float("-inf")] * len(pairs)

        mapping: Optional[List[List[int]]] = None
        if long_passage is not None:
            expanded_pairs, mapping = expand_pairs_for_long_passages(
                pairs_to_score,
                model_name_or_path=self.model,
                cfg=long_passage,
            )
            pairs_to_score = expanded_pairs

        q_to_docs: Dict[str, List[Tuple[int, str]]] = {}
        for idx, (q, p) in enumerate(pairs_to_score):
            q_to_docs.setdefault(q or "", []).append((idx, p or ""))

        for query, items in q_to_docs.items():
            q = (query or "").strip()
            if not q:
                for idx, _ in items:
                    out[idx] = float("-inf")
                continue
            if self.max_query_chars and len(q) > int(self.max_query_chars):
                q = q[: int(self.max_query_chars)]
            filtered: List[Tuple[int, str]] = []
            for idx, p in items:
                if p and str(p).strip():
                    p_str = str(p)
                    if long_passage is None and self.max_doc_chars and len(p_str) > int(self.max_doc_chars):
                        p_str = p_str[: int(self.max_doc_chars)]
                    filtered.append((idx, p_str))
                else:
                    out[idx] = float("-inf")
            if not filtered:
                continue

            batch_size = max(1, int(self.max_docs_per_request or 100))
            for i in range(0, len(filtered), batch_size):
                part = filtered[i : i + batch_size]
                docs = [p for _, p in part]
                payload = {
                    "model": self.model,
                    "query": q,
                    "documents": docs,
                }
                est_tokens = self._estimate_tokens(q, docs)
                resp = self._post_json(payload, est_tokens=est_tokens)
                scores = self._extract_scores(resp, len(docs))
                for (idx, _), s in zip(part, scores):
                    out[idx] = float(s)

        if mapping is None:
            return out

        pooled: List[float] = []
        for idxs in mapping:
            scores_i = [float(out[j]) for j in idxs if j < len(out)]
            pooled.append(pool_chunk_scores(scores_i, threshold=long_passage.pool_score_threshold))
        if top_k_i < len(pairs):
            pooled.extend([float("-inf")] * (len(pairs) - top_k_i))
        return pooled


@dataclass
class ApiRerankerRouter(BaseReranker):
    config_path: Optional[str] = None
    rerank_top_k: Optional[int] = None

    _providers: List[_ProviderClient] = field(default_factory=list, init=False, repr=False)

    def _load_config(self) -> None:
        if self._providers:
            return
        default_path = Path(__file__).with_name("rerank_api_providers.json")
        cfg_path = Path(self.config_path) if self.config_path else default_path
        if not cfg_path.exists():
            raise FileNotFoundError(f"API providers config not found: {cfg_path}")
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        providers = data.get("providers") or []
        if not providers:
            raise ValueError(f"No providers in config: {cfg_path}")
        out: List[_ProviderClient] = []
        for p in providers:
            if not p or not isinstance(p, dict):
                continue
            if p.get("enabled", True) is False:
                continue
            auth = p.get("auth") or {}
            out.append(
                _ProviderClient(
                    name=str(p.get("name") or "provider"),
                    base_url=str(p.get("base_url") or ""),
                    api_key=str(p.get("api_key") or ""),
                    model=str(p.get("model") or ""),
                    auth_header=str(auth.get("header") or "Authorization"),
                    auth_prefix=str(auth.get("prefix") or ""),
                    timeout_s=float(p.get("timeout_s", 30.0)),
                    max_retries=int(p.get("max_retries", 2)),
                    backoff_s=float(p.get("backoff_s", 0.5)),
                    max_docs_per_request=int(p.get("max_docs_per_request", 100)),
                    max_query_chars=int(p.get("max_query_chars", 1024)),
                    max_doc_chars=int(p.get("max_doc_chars", 4000)),
                    max_concurrency=int(p.get("max_concurrency", 1)),
                    retry_after_max_s=float(p.get("retry_after_max_s", 30.0)),
                    tpm_limit=int(p.get("tpm_limit", 20000)),
                    tpm_window_s=float(p.get("tpm_window_s", 60.0)),
                    tpm_max_wait_s=float(p.get("tpm_max_wait_s", 120.0)),
                    max_429_retries=int(p.get("max_429_retries", 1)),
                )
            )
        if not out:
            raise ValueError(f"No enabled providers in config: {cfg_path}")
        self._providers = out

    def compute_scores(
        self,
        pairs: Sequence[Tuple[str, str]],
        *,
        normalize: bool = True,
        top_k: Optional[int] = None,
        long_passage: Optional[LongPassageConfig] = None,
        **kwargs: Any,
    ) -> List[float]:
        self._load_config()
        last_err: Optional[Exception] = None
        effective_top_k = self.rerank_top_k if top_k is None else top_k
        for provider in self._providers:
            try:
                return provider.compute_scores(
                    pairs,
                    top_k=effective_top_k,
                    long_passage=long_passage,
                )
            except Exception as e:
                logger.warning("API provider %s 失败，尝试下一个: %s", provider.name, e)
                last_err = e
                continue
        raise RuntimeError(f"All API providers failed: {last_err}")
