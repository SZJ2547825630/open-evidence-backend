from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from typing import Any, List, Optional, Sequence, Tuple
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

from .base import BaseReranker
from .long_passage import LongPassageConfig

logger = logging.getLogger(__name__)


@dataclass
class BGERerankerM3Http(BaseReranker):
    """
    Remote HTTP client for BGE reranker M3.
    """

    base_url: Optional[str] = None
    timeout_s: Optional[float] = None
    rerank_top_k: Optional[int] = None
    max_retries: int = 2
    backoff_s: float = 0.5

    def _build_url(self, path: str) -> str:
        base = (self.base_url or "").rstrip("/")
        if not base:
            raise ValueError("Reranker HTTP base_url 不能为空")
        return f"{base}{path}"

    def _post_json(self, url: str, payload: dict) -> dict:
        data = json.dumps(payload).encode("utf-8")
        req = Request(url, data=data, method="POST")
        req.add_header("Content-Type", "application/json")
        timeout = self.timeout_s or 30.0
        attempts = max(0, int(self.max_retries))
        for i in range(attempts + 1):
            try:
                with urlopen(req, timeout=timeout) as resp:  # nosec - internal service call
                    raw = resp.read().decode("utf-8")
                return json.loads(raw)
            except HTTPError as e:
                # Retry on 408/429/5xx
                status = getattr(e, "code", None)
                if status in {408, 429} or (status is not None and status >= 500):
                    if i < attempts:
                        time.sleep(self.backoff_s * (2 ** i))
                        continue
                raise
            except URLError:
                if i < attempts:
                    time.sleep(self.backoff_s * (2 ** i))
                    continue
                raise

    def compute_scores(
        self,
        pairs: Sequence[Tuple[str, str]],
        *,
        normalize: bool = True,
        top_k: Optional[int] = None,
        long_passage: Optional[LongPassageConfig] = None,
        **kwargs: Any,
    ) -> List[float]:
        payload = {
            "pairs": [[q, p] for q, p in pairs],
            "normalize": bool(normalize),
            "top_k": self.rerank_top_k if top_k is None else top_k,
        }
        if long_passage is not None:
            payload["long_passage"] = {
                "enabled": bool(long_passage.enabled),
                "max_passage_tokens": long_passage.max_passage_tokens,
                "pool_score_threshold": float(long_passage.pool_score_threshold),
            }
        url = self._build_url("/v1/rerank/bge-m3/compute_scores")
        resp = self._post_json(url, payload)
        scores = resp.get("scores")
        if not isinstance(scores, list):
            raise RuntimeError(f"Reranker HTTP 响应缺少 scores: {resp}")
        return [float(s) for s in scores]
