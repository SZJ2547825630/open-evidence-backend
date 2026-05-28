from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Callable, Iterable, List, Optional, Sequence, Tuple, TypeVar

T = TypeVar("T")


@dataclass(frozen=True)
class RerankResult:
    """Single reranked item with score."""

    item: Any
    score: float


class BaseReranker(ABC):
    """
    Reranker base interface.

    Implementations should produce a higher score for more relevant (more *direct*) evidence.
    """

    @abstractmethod
    def compute_scores(
        self,
        pairs: Sequence[Tuple[str, str]],
        *,
        normalize: bool = False,
        top_k: Optional[int] = None,
        **kwargs: Any,
    ) -> List[float]:
        """Compute scores for (query, passage) pairs."""

    def warmup(self) -> None:
        """
        预加载模型（可选）。

        目的：参考 embedding 模型的“系统启动即加载”行为，让 rerank 在第一次检索时不再触发昂贵的首次加载。
        默认实现为 no-op；具体实现（如 BGE reranker）可覆盖该方法。
        """
        return None

    def rerank(
        self,
        query: str,
        items: Sequence[T],
        *,
        get_passage: Callable[[T], str],
        top_k: Optional[int] = None,
        normalize: bool = True,
        **kwargs: Any,
    ) -> List[RerankResult]:
        """
        Rerank items by reranker score.

        Args:
            query: query string
            items: candidate items
            get_passage: how to extract passage text from an item (e.g. doc['paragraph_text'])
            top_k: if provided, return only top_k results
            normalize: map raw score to 0-1 (if supported / implemented)
            **kwargs: forwarded to compute_scores
        """
        pairs: List[Tuple[str, str]] = [(query, get_passage(it) or "") for it in items]
        scores = self.compute_scores(pairs, normalize=normalize, **kwargs)
        scored = [RerankResult(item=it, score=float(s)) for it, s in zip(items, scores)]
        scored.sort(key=lambda x: x.score, reverse=True)
        if top_k is not None:
            return scored[:top_k]
        return scored


