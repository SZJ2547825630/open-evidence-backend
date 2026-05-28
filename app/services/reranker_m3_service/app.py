from __future__ import annotations

import asyncio
import logging
import os
import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

from fastapi import FastAPI
from pydantic import BaseModel, Field

from .bge_reranker_m3 import BGERerankerM3
from .long_passage import LongPassageConfig

logger = logging.getLogger(__name__)


class LongPassageConfigPayload(BaseModel):
    enabled: bool = True
    max_passage_tokens: Optional[int] = None
    pool_score_threshold: float = 0.0

    def to_config(self) -> LongPassageConfig:
        return LongPassageConfig(
            enabled=self.enabled,
            max_passage_tokens=self.max_passage_tokens,
            pool_score_threshold=self.pool_score_threshold,
        )


class ComputeScoresRequest(BaseModel):
    pairs: List[Tuple[str, str]] = Field(default_factory=list)
    normalize: bool = True
    top_k: Optional[int] = None
    long_passage: Optional[LongPassageConfigPayload] = None


class ComputeScoresResponse(BaseModel):
    scores: List[float]
    model: str
    device: str
    elapsed_ms: int


def _env_bool(name: str, default: bool) -> bool:
    val = os.getenv(name, str(default))
    return str(val).strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except Exception:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except Exception:
        return default


def _build_reranker() -> BGERerankerM3:
    model_name_or_path = os.getenv("RERANKER_MODEL_NAME_OR_PATH") or "BAAI/bge-reranker-v2-m3"
    use_fp16 = _env_bool("RERANK_USE_FP16", True)
    use_device = os.getenv("USE_DEVICE", "cuda")
    gpu_batch_size = int(os.getenv("RERANK_GPU_BATCH_SIZE", "256") or 256)
    rerank_top_k = os.getenv("RERANK_TOP_K")
    rerank_top_k_i = int(rerank_top_k) if rerank_top_k else None

    rr = BGERerankerM3(
        model_name_or_path=model_name_or_path,
        use_fp16=use_fp16,
        rerank_top_k=rerank_top_k_i,
        use_device=use_device,
    )
    rr.gpu_batch_size = gpu_batch_size
    return rr


_reranker: Optional[BGERerankerM3] = None
_mb_queue: Optional[asyncio.Queue] = None
_mb_task: Optional[asyncio.Task] = None
_mb_semaphore: Optional[asyncio.Semaphore] = None
_mb_enabled: bool = _env_bool("RERANK_MB_ENABLED", True)
_mb_max_batch_pairs: int = _env_int("RERANK_MB_MAX_BATCH_PAIRS", 256)
_mb_max_wait_ms: int = _env_int("RERANK_MB_MAX_WAIT_MS", 25)
_mb_max_concurrency: int = _env_int("RERANK_MB_MAX_CONCURRENCY", 1)


def get_reranker() -> BGERerankerM3:
    global _reranker
    if _reranker is None:
        _reranker = _build_reranker()
    return _reranker


@dataclass
class _MBItem:
    pairs: List[Tuple[str, str]]
    normalize: bool
    top_k: Optional[int]
    long_passage: Optional[LongPassageConfig]
    future: asyncio.Future


def _cfg_key(normalize: bool, long_passage: Optional[LongPassageConfig]) -> tuple:
    if long_passage is None:
        return (normalize, None, None, None)
    return (
        normalize,
        bool(long_passage.enabled),
        long_passage.max_passage_tokens,
        float(long_passage.pool_score_threshold),
    )


async def _process_batch(
    rr: BGERerankerM3,
    batch: List[_MBItem],
    *,
    normalize: bool,
    long_passage: Optional[LongPassageConfig],
) -> None:
    if not batch:
        return
    all_pairs: List[Tuple[str, str]] = []
    lens: List[int] = []
    for it in batch:
        all_pairs.extend(it.pairs)
        lens.append(len(it.pairs))

    async with _mb_semaphore:  # type: ignore[arg-type]
        loop = asyncio.get_running_loop()
        scores = await loop.run_in_executor(
            None,
            lambda: rr.compute_scores(
                all_pairs,
                normalize=normalize,
                top_k=None,
                long_passage=long_passage,
            ),
        )

    offset = 0
    for it, n in zip(batch, lens):
        slice_scores = list(scores[offset : offset + n])
        offset += n
        if it.top_k is not None and int(it.top_k) > 0 and int(it.top_k) < len(slice_scores):
            tk = int(it.top_k)
            slice_scores = slice_scores[:tk] + [float("-inf")] * (len(slice_scores) - tk)
        if not it.future.done():
            it.future.set_result(slice_scores)


async def _mb_worker() -> None:
    rr = get_reranker()
    pending: List[_MBItem] = []
    max_wait_s = max(1, _mb_max_wait_ms) / 1000.0
    while True:
        item = pending.pop(0) if pending else await _mb_queue.get()  # type: ignore[arg-type]
        batch = [item]
        key = _cfg_key(item.normalize, item.long_passage)
        total_pairs = len(item.pairs)
        start = time.perf_counter()
        while total_pairs < _mb_max_batch_pairs:
            remain = max_wait_s - (time.perf_counter() - start)
            if remain <= 0:
                break
            try:
                next_item = await asyncio.wait_for(_mb_queue.get(), timeout=remain)  # type: ignore[arg-type]
            except asyncio.TimeoutError:
                break
            next_key = _cfg_key(next_item.normalize, next_item.long_passage)
            if next_key != key:
                pending.append(next_item)
                continue
            if total_pairs + len(next_item.pairs) > _mb_max_batch_pairs:
                pending.append(next_item)
                break
            batch.append(next_item)
            total_pairs += len(next_item.pairs)

        try:
            await _process_batch(
                rr,
                batch,
                normalize=item.normalize,
                long_passage=item.long_passage,
            )
        except Exception as e:
            for it in batch:
                if not it.future.done():
                    it.future.set_exception(e)


def create_app() -> FastAPI:
    app = FastAPI(title="BGE Reranker M3 Service", version="1.0.0")

    @app.on_event("startup")
    def _startup() -> None:
        rr = get_reranker()
        t0 = time.perf_counter()
        try:
            rr.warmup()
        except Exception as e:
            logger.warning("reranker warmup 失败: %s", e)
        logger.info("reranker 就绪，耗时 %.2fs", time.perf_counter() - t0)
        if _mb_enabled:
            global _mb_queue, _mb_task, _mb_semaphore
            _mb_queue = asyncio.Queue()
            _mb_semaphore = asyncio.Semaphore(max(1, _mb_max_concurrency))
            _mb_task = asyncio.create_task(_mb_worker())
            logger.info(
                "micro-batching 启用: max_batch_pairs=%s max_wait_ms=%s max_concurrency=%s",
                _mb_max_batch_pairs,
                _mb_max_wait_ms,
                _mb_max_concurrency,
            )

    @app.get("/healthz")
    def healthz():
        rr = get_reranker()
        return {"status": "ok", "model": rr.model_name_or_path, "device": rr.use_device}

    @app.post("/v1/rerank/bge-m3/compute_scores", response_model=ComputeScoresResponse)
    async def compute_scores(req: ComputeScoresRequest) -> ComputeScoresResponse:
        rr = get_reranker()
        t0 = time.perf_counter()
        cfg = req.long_passage.to_config() if req.long_passage else None
        if not req.pairs:
            scores = []
        elif _mb_enabled and _mb_queue is not None:
            fut = asyncio.get_running_loop().create_future()
            await _mb_queue.put(
                _MBItem(
                    pairs=req.pairs,
                    normalize=req.normalize,
                    top_k=req.top_k,
                    long_passage=cfg,
                    future=fut,
                )
            )
            scores = await fut
        else:
            scores = rr.compute_scores(
                req.pairs,
                normalize=req.normalize,
                top_k=req.top_k,
                long_passage=cfg,
            )
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        return ComputeScoresResponse(
            scores=[float(s) for s in scores],
            model=rr.model_name_or_path,
            device=rr.use_device,
            elapsed_ms=elapsed_ms,
        )

    return app


app = create_app()
