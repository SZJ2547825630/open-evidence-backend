from __future__ import annotations

from dataclasses import dataclass, field
from threading import Lock
from typing import Any, List, Optional, Sequence, Tuple

import logging
import time
import warnings

from .base import BaseReranker
from .long_passage import LongPassageConfig, expand_pairs_for_long_passages, pool_chunk_scores
from .prompt_config import RerankerPromptProfile

logger = logging.getLogger(__name__)


@dataclass
class BGERerankerM3(BaseReranker):
    """
    Wrapper for `FlagEmbedding.FlagReranker` using `BAAI/bge-reranker-v2-m3`.

    Example (official):
        from FlagEmbedding import FlagReranker
        reranker = FlagReranker('BAAI/bge-reranker-v2-m3', use_fp16=True)
        score = reranker.compute_score(['query', 'passage'], normalize=True)
    """

    model_name_or_path: str = "BAAI/bge-reranker-v2-m3"
    use_fp16: bool = True
    normalize_default: bool = False  # caller can override via compute_scores(normalize=...)
    prompt_profile: Optional[RerankerPromptProfile] = None
    # 只对“候选中的前 N 个”做 rerank（外部应确保 pairs 已按初检分数从高到低排列）
    # - None / <=0：对全部 pairs 做 rerank
    rerank_top_k: Optional[int] = None
    # 设备选择：cpu / cuda（由上层传入，默认 cpu）
    use_device: str = "cpu"
    # 内部分批大小（避免 CPU 下一次性输入过多导致耗时/内存问题）
    batch_size: int = 16
    # GPU 分批大小（显存充足时尽量吃满；如 OOM 会自动回退）
    gpu_batch_size: int = 256

    _reranker: Any = None  # lazy init
    _load_lock: Any = field(default_factory=Lock, init=False, repr=False)
    _infer_lock: Any = field(default_factory=Lock, init=False, repr=False)

    @staticmethod
    def _detect_device_str(obj: Any) -> str:
        try:
            import torch  # type: ignore
        except Exception:
            return "unknown"

        for attr in ("device", "_device"):
            try:
                v = getattr(obj, attr, None)
            except Exception:
                v = None
            if v is None:
                continue
            if isinstance(v, str):
                return v
            try:
                if hasattr(v, "type"):
                    return str(v)
            except Exception:
                pass

        for attr in ("model", "_model", "reranker", "encoder"):
            try:
                m = getattr(obj, attr, None)
            except Exception:
                m = None
            if m is None:
                continue
            try:
                if hasattr(m, "device"):
                    return str(m.device)
            except Exception:
                pass
            try:
                if hasattr(m, "parameters"):
                    for p in m.parameters():
                        return str(p.device)
            except Exception:
                pass

        return "cuda" if bool(getattr(torch, "cuda", None) and torch.cuda.is_available()) else "cpu"

    def _ensure_loaded(self) -> None:
        if self._reranker is not None:
            return
        # 模型/Tokenizer 初始化不是线程安全的：并发检索场景下需要加锁，避免重复加载或半初始化状态
        with self._load_lock:
            if self._reranker is not None:
                return
        t0 = time.perf_counter()
        logger.info(
            "Loading reranker (m3): model=%s fp16=%s",
            self.model_name_or_path,
            self.use_fp16,
        )
        try:
            from FlagEmbedding import FlagReranker  # type: ignore
        except Exception as e:  # pragma: no cover
            raise RuntimeError(
                "FlagEmbedding is required for reranking. "
                "Install with `pip install FlagEmbedding` (or add to poetry)."
            ) from e
        desired_device = "cpu"
        try:
            import torch  # type: ignore

            if str(self.use_device).lower() == "cuda" and torch.cuda.is_available():
                desired_device = "cuda"
        except Exception:
            desired_device = "cpu"
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=r".*`torch_dtype` is deprecated! Use `dtype` instead!.*",
            )
            try:
                try:
                    self._reranker = FlagReranker(
                        self.model_name_or_path,
                        use_fp16=self.use_fp16,
                        device=desired_device,
                    )
                except TypeError:
                    self._reranker = FlagReranker(self.model_name_or_path, use_fp16=self.use_fp16)
            except KeyboardInterrupt:  # pragma: no cover
                logger.warning("Loading reranker cancelled by user (KeyboardInterrupt).")
                raise

        device = self._detect_device_str(self._reranker)
        extra = ""
        try:
            import torch  # type: ignore

            if str(device).startswith("cuda") and torch.cuda.is_available():
                extra = f" ({torch.cuda.get_device_name(torch.cuda.current_device())})"
        except Exception:
            pass

        logger.info(
            "Reranker loaded (m3): model=%s device=%s%s elapsed=%.2fs",
            self.model_name_or_path,
            device,
            extra,
            time.perf_counter() - t0,
        )

    def warmup(self) -> None:
        """
        在系统启动阶段预加载 reranker 与 tokenizer，避免第一次 rerank 时卡顿。
        """
        try:
            # 预热 tokenizer（用于长文本切分的 token 计数）
            from .long_passage import count_tokens

            _ = count_tokens("warmup", model_name_or_path=self.model_name_or_path)
        except Exception:
            pass
        self._ensure_loaded()

    @staticmethod
    def _is_cuda_oom(err: RuntimeError) -> bool:
        msg = str(err).lower()
        return "cuda out of memory" in msg or "cublas" in msg

    def _use_gpu(self) -> bool:
        try:
            import torch  # type: ignore

            return str(self.use_device).lower() == "cuda" and torch.cuda.is_available()
        except Exception:
            return False

    def _prepare_pairs(
        self,
        pairs: Sequence[Tuple[str, str]],
        *,
        top_k: Optional[int],
        long_passage: Optional[LongPassageConfig],
    ) -> tuple[List[List[str]], List[List[int]], int]:
        # 在 reranker 内部截断：只对前 N 个候选计算分数，剩余候选返回 -inf
        effective_top_k = self.rerank_top_k if top_k is None else top_k
        if effective_top_k is not None and int(effective_top_k) > 0:
            top_k_i = min(int(effective_top_k), len(pairs))
        else:
            top_k_i = len(pairs)

        pairs_to_score = list(pairs[:top_k_i])
        cfg = long_passage or LongPassageConfig()
        expanded_pairs, mapping = expand_pairs_for_long_passages(
            pairs_to_score,
            model_name_or_path=self.model_name_or_path,
            cfg=cfg,
        )

        prof = self.prompt_profile
        if prof is not None:
            logger.info(f"BGE-M3 启用prompt_profile :{prof}")
            formatted = [[prof.format_query(q), prof.format_passage(p)] for q, p in expanded_pairs]
        else:
            formatted = [[q, p] for q, p in expanded_pairs]
        return formatted, mapping, top_k_i

    def _compute_scores_cpu(
        self,
        pairs: Sequence[Tuple[str, str]],
        *,
        normalize: bool,
        top_k: Optional[int],
        long_passage: Optional[LongPassageConfig],
    ) -> List[float]:
        formatted, mapping, top_k_i = self._prepare_pairs(
            pairs,
            top_k=top_k,
            long_passage=long_passage,
        )
        batch_size = int(self.batch_size or 16)
        chunk_scores: List[float] = []
        for i in range(0, len(formatted), batch_size):
            part = formatted[i : i + batch_size]
            # transformers fast tokenizer（Rust tokenizers）在多线程下并发调用会报:
            # RuntimeError: Already borrowed
            # 因此推理阶段也需要加锁串行化 tokenizer 的内部状态变更。
            with self._infer_lock:
                part_scores = list(self._reranker.compute_score(part, normalize=normalize))
            chunk_scores.extend([float(s) for s in part_scores])

        # Pool back to passage-level scores
        out: List[float] = []
        for idxs in mapping:
            scores_i = [float(chunk_scores[j]) for j in idxs if j < len(chunk_scores)]
            out.append(pool_chunk_scores(scores_i, threshold=(long_passage or LongPassageConfig()).pool_score_threshold))
        if top_k_i < len(pairs):
            out.extend([float("-inf")] * (len(pairs) - top_k_i))
        return out

    def compute_scores(
        self,
        pairs: Sequence[Tuple[str, str]],
        *,
        normalize: bool = True,
        top_k: Optional[int] = None,
        long_passage: Optional[LongPassageConfig] = None,
        **kwargs: Any,
    ) -> List[float]:
        self._ensure_loaded()
        if self._use_gpu():
            return self.compute_scores_batch(
                pairs,
                normalize=normalize,
                top_k=top_k,
                long_passage=long_passage,
            )
        return self._compute_scores_cpu(
            pairs,
            normalize=normalize,
            top_k=top_k,
            long_passage=long_passage,
        )

    def compute_scores_batch(
        self,
        pairs: Sequence[Tuple[str, str]],
        *,
        normalize: bool = True,
        top_k: Optional[int] = None,
        long_passage: Optional[LongPassageConfig] = None,
        **kwargs: Any,
    ) -> List[float]:
        """
        GPU 版本的 batch 推理：尽量使用更大的 batch size；如遇 OOM 自动回退。
        """
        self._ensure_loaded()
        formatted, mapping, top_k_i = self._prepare_pairs(
            pairs,
            top_k=top_k,
            long_passage=long_passage,
        )
        batch_size = int(self.gpu_batch_size or 256)
        chunk_scores: List[float] = []
        i = 0
        while i < len(formatted):
            part = formatted[i : i + batch_size]
            try:
                with self._infer_lock:
                    part_scores = list(self._reranker.compute_score(part, normalize=normalize))
                chunk_scores.extend([float(s) for s in part_scores])
                i += batch_size
            except RuntimeError as e:
                if self._is_cuda_oom(e) and batch_size > 1:
                    try:
                        import torch  # type: ignore

                        torch.cuda.empty_cache()
                    except Exception:
                        pass
                    batch_size = max(1, batch_size // 2)
                    logger.warning("CUDA OOM，rerank batch_size 降为 %s 继续重试", batch_size)
                    continue
                raise

        # Pool back to passage-level scores
        out: List[float] = []
        pool_threshold = (long_passage or LongPassageConfig()).pool_score_threshold
        for idxs in mapping:
            scores_i = [float(chunk_scores[j]) for j in idxs if j < len(chunk_scores)]
            out.append(pool_chunk_scores(scores_i, threshold=pool_threshold))
        if top_k_i < len(pairs):
            out.extend([float("-inf")] * (len(pairs) - top_k_i))
        return out


