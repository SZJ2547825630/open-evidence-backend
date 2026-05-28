from __future__ import annotations

from dataclasses import dataclass, field
from threading import Lock
from typing import Any, Dict, List, Optional, Sequence, Tuple

import logging
import time
import warnings

from .base import BaseReranker
from .long_passage import LongPassageConfig, expand_pairs_for_long_passages, pool_chunk_scores
from .prompt_config import RerankerPromptProfile

logger = logging.getLogger(__name__)


@dataclass
class BGERerankerLayerWise(BaseReranker):
    """
    Wrapper for `FlagEmbedding.LayerWiseFlagLLMReranker` using
    `BAAI/bge-reranker-v2-minicpm-layerwise`.

    Supports selecting cutoff layers, and prompt templates via `RerankerPromptProfile`.

    Evidence-aware reranking ("directness"):
    - Uses multi-layer signals to *penalize* suspicious indirect/general evidence.
    - For each query group, z-score normalize scores per layer, compute gap=z40-z20,
      penalty=relu(gap-tau), final=z28-alpha*penalty, then rank by final.
    """

    model_name_or_path: str = "BAAI/bge-reranker-v2-minicpm-layerwise"
    use_fp16: bool = True
    use_bf16: bool = False
    cutoff_layers: Optional[List[int]] = None
    prompt_profile: Optional[RerankerPromptProfile] = None
    # 只对“候选中的前 N 个”做 rerank（外部应确保 pairs 已按初检分数从高到低排列）
    # - None / <=0：对全部 pairs 做 rerank
    rerank_top_k: Optional[int] = None
    # 内部分批大小（避免 CPU 下一次性输入过多导致耗时/内存问题）
    batch_size: int = 8

    # scoring controls
    scoring_mode: str = "base"  # "base" or "directness"
    base_layer: int = 28
    directness_layers: List[int] = field(default_factory=lambda: [20, 28, 40])
    directness_alpha: float = 0.4
    directness_tau: float = 0.0
    normalize_per_query: bool = True

    _reranker: Any = None  # lazy init
    _load_lock: Any = field(default_factory=Lock, init=False, repr=False)
    _infer_lock: Any = field(default_factory=Lock, init=False, repr=False)

    @staticmethod
    def _detect_device_str(obj: Any) -> str:
        """
        Best-effort device detection for logging.
        FlagEmbedding versions differ a lot; we try common attributes and model params.
        """
        try:
            import torch  # type: ignore
        except Exception:
            return "unknown"

        # common direct attributes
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

        # try nested model objects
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

        # fallback
        return "cuda" if bool(getattr(torch, "cuda", None) and torch.cuda.is_available()) else "cpu"

    def _ensure_loaded(self) -> None:
        if self._reranker is not None:
            return
        # 模型/Tokenizer 初始化不是线程安全的：并发检索场景下需要加锁
        with self._load_lock:
            if self._reranker is not None:
                return
        t0 = time.perf_counter()
        logger.info(
            "Loading reranker (layerwise): model=%s fp16=%s bf16=%s",
            self.model_name_or_path,
            self.use_fp16,
            self.use_bf16,
        )
        try:
            from FlagEmbedding import LayerWiseFlagLLMReranker  # type: ignore
        except Exception as e:  # pragma: no cover
            raise RuntimeError(
                "FlagEmbedding is required for reranking. "
                "Install with `pip install FlagEmbedding` (or add to poetry)."
            ) from e

        kwargs: dict[str, Any] = {"use_fp16": self.use_fp16}
        if self.use_bf16:
            # Some versions support bf16. If unsupported, constructor may raise; that's fine.
            kwargs["use_bf16"] = True

        # NOTE: The underlying stack (transformers/huggingface_hub/FlagEmbedding) may emit warnings like:
        # "`torch_dtype` is deprecated! Use `dtype` instead!"
        # We cannot control all upstream internals, but we can avoid noisy warnings at startup.
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=r".*`torch_dtype` is deprecated! Use `dtype` instead!.*",
            )
            try:
                self._reranker = LayerWiseFlagLLMReranker(self.model_name_or_path, **kwargs)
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
            "Reranker loaded (layerwise): model=%s device=%s%s elapsed=%.2fs",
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
            from .long_passage import count_tokens

            _ = count_tokens("warmup", model_name_or_path=self.model_name_or_path)
        except Exception:
            pass
        self._ensure_loaded()

    def compute_scores(
        self,
        pairs: Sequence[Tuple[str, str]],
        *,
        normalize: bool = False,
        top_k: Optional[int] = None,
        cutoff_layers: Optional[List[int]] = None,
        scoring_mode: Optional[str] = None,
        directness_alpha: Optional[float] = None,
        directness_tau: Optional[float] = None,
        directness_layers: Optional[List[int]] = None,
        base_layer: Optional[int] = None,
        normalize_per_query: Optional[bool] = None,
        long_passage: Optional[LongPassageConfig] = None,
        **kwargs: Any,
    ) -> List[float]:
        self._ensure_loaded()

        # 在 reranker 内部截断：只对前 N 个候选计算分数，剩余候选返回 -inf
        effective_top_k = self.rerank_top_k if top_k is None else top_k
        if effective_top_k is not None and int(effective_top_k) > 0:
            top_k_i = min(int(effective_top_k), len(pairs))
        else:
            top_k_i = len(pairs)
        pairs_to_score = list(pairs[:top_k_i])

        mode = (scoring_mode or self.scoring_mode or "base").strip().lower()
        if mode not in {"base", "directness"}:
            raise ValueError(f"Unsupported scoring_mode: {mode!r}")

        prof = self.prompt_profile
        cfg = long_passage or LongPassageConfig()
        expanded_pairs, mapping = expand_pairs_for_long_passages(
            pairs_to_score,
            model_name_or_path=self.model_name_or_path,
            cfg=cfg,
        )

        if prof is not None:
            formatted = [[prof.format_query(q), prof.format_passage(p)] for q, p in expanded_pairs]
        else:
            formatted = [[q, p] for q, p in expanded_pairs]

        def compute_score_batched(
            formatted_pairs: List[List[str]],
            *,
            layers_: List[int],
            normalize_: bool,
        ) -> Dict[int, List[float]]:
            """
            Batched wrapper around underlying `compute_score` to avoid OOM / long stalls on CPU.
            Returns chunk-level scores per layer: {layer: [scores...]}.
            """
            batch_size = int(self.batch_size or 8)  # layerwise 模型更重，默认更保守

            out: Dict[int, List[float]] = {ly: [] for ly in layers_}
            for i in range(0, len(formatted_pairs), batch_size):
                part = formatted_pairs[i : i + batch_size]
                # transformers fast tokenizer（Rust tokenizers）在多线程下并发调用会报:
                # RuntimeError: Already borrowed
                # 因此推理阶段也需要加锁串行化 tokenizer 的内部状态变更。
                # 副作用：多集合并行检索时，多路共用本实例，rerank 实际串行执行，墙钟 ≈ 各路径 rerank 时间之和。
                with self._infer_lock:
                    try:
                        raw_part = self._reranker.compute_score(part, cutoff_layers=layers_, normalize=normalize_)
                    except TypeError:
                        raw_part = self._reranker.compute_score(part, cutoff_layers=layers_)
                coerced = self._coerce_layerwise_scores(raw_part, layers=layers_, n_pairs=len(part))
                for ly in layers_:
                    out[ly].extend([float(x) for x in coerced[ly]])
            return out

        if mode == "base":
            layer = base_layer or self.base_layer
            layers = cutoff_layers or (prof.cutoff_layers if prof else None) or self.cutoff_layers or [layer]
            if not layers:
                layers = [layer]

            # LayerWiseFlagLLMReranker exposes `cutoff_layers` argument; normalize may or may not exist
            # across versions. We keep `normalize` for API compatibility but ignore it if unsupported.
            chunk_scores_by_layer = compute_score_batched(formatted, layers_=layers, normalize_=normalize)

            # Pool chunk scores -> passage scores per layer
            pooled_by_layer: Dict[int, List[float]] = {ly: [0.0] * len(pairs_to_score) for ly in layers}
            for i in range(len(pairs_to_score)):
                idxs = mapping[i]
                for ly in layers:
                    scores_i = [float(chunk_scores_by_layer[ly][j]) for j in idxs]
                    pooled_by_layer[ly][i] = pool_chunk_scores(scores_i, threshold=cfg.pool_score_threshold)

            picked_layer = layers[0]
            out = [float(x) for x in pooled_by_layer[picked_layer]]
            if top_k_i < len(pairs):
                out.extend([float("-inf")] * (len(pairs) - top_k_i))
            return out

        # directness mode (reliable implementation per spec)
        layers = directness_layers or (prof.cutoff_layers if prof else None) or self.directness_layers or [20, 28, 40]
        layers = list(layers)
        if len(layers) != 3 or set(layers) != {20, 28, 40}:
            # The algorithm is defined for 20/28/40.
            # Allow custom order but require these three layers.
            if set(layers) != {20, 28, 40}:
                raise ValueError(f"directness_layers must be [20,28,40] (any order). Got: {layers!r}")
            # reorder to stable [20,28,40] for mapping
            layers = [20, 28, 40]

        alpha = float(directness_alpha if directness_alpha is not None else self.directness_alpha)
        tau = float(directness_tau if directness_tau is not None else self.directness_tau)
        per_query = bool(normalize_per_query if normalize_per_query is not None else self.normalize_per_query)

        # Step 1-2) batched call underlying model and parse into Dict[layer]->List[float]
        chunk_scores_by_layer = compute_score_batched(formatted, layers_=layers, normalize_=False)

        # Pool chunk scores -> passage scores per layer
        s20_all: List[float] = [0.0] * len(pairs_to_score)
        s28_all: List[float] = [0.0] * len(pairs_to_score)
        s40_all: List[float] = [0.0] * len(pairs_to_score)
        for i in range(len(pairs_to_score)):
            idxs = mapping[i]
            s20_all[i] = pool_chunk_scores(
                [float(chunk_scores_by_layer[20][j]) for j in idxs],
                threshold=cfg.pool_score_threshold,
            )
            s28_all[i] = pool_chunk_scores(
                [float(chunk_scores_by_layer[28][j]) for j in idxs],
                threshold=cfg.pool_score_threshold,
            )
            s40_all[i] = pool_chunk_scores(
                [float(chunk_scores_by_layer[40][j]) for j in idxs],
                threshold=cfg.pool_score_threshold,
            )

        # Step 3) group by query string for per-query z-score
        query_to_indices: Dict[str, List[int]] = {}
        for i, (q, _p) in enumerate(pairs_to_score):
            query_to_indices.setdefault(q, []).append(i)

        def zscore(vals: List[float]) -> List[float]:
            if not vals:
                return []
            mean = sum(vals) / len(vals)
            var = sum((v - mean) ** 2 for v in vals) / max(len(vals), 1)
            std = var ** 0.5
            denom = std + 1e-6
            return [(v - mean) / denom for v in vals]

        final_scores: List[float] = [0.0] * len(pairs_to_score)

        if per_query:
            for _q, idxs in query_to_indices.items():
                s20 = [s20_all[i] for i in idxs]
                s28 = [s28_all[i] for i in idxs]
                s40 = [s40_all[i] for i in idxs]

                z20 = zscore(s20)
                z28 = zscore(s28)
                z40 = zscore(s40)
                for local_j, global_i in enumerate(idxs):
                    gap = z40[local_j] - z20[local_j]
                    penalty = max(0.0, gap - tau)  # relu
                    final_scores[global_i] = z28[local_j] - alpha * penalty
        else:
            z20_all = zscore(s20_all)
            z28_all = zscore(s28_all)
            z40_all = zscore(s40_all)
            for i in range(len(pairs_to_score)):
                gap = z40_all[i] - z20_all[i]
                penalty = max(0.0, gap - tau)
                final_scores[i] = z28_all[i] - alpha * penalty

        out = [float(x) for x in final_scores]
        if top_k_i < len(pairs):
            out.extend([float("-inf")] * (len(pairs) - top_k_i))
        return out

    @staticmethod
    def _coerce_layerwise_scores(
        raw: Any,
        *,
        layers: List[int],
        n_pairs: int,
    ) -> Dict[int, List[float]]:
        """
        Coerce output of LayerWiseFlagLLMReranker.compute_score into {layer: [scores...]}.

        Supported raw formats (common across FlagEmbedding versions):
        - List[float] / Tuple[float]: single layer scores (len == n_pairs)
        - List[List[float]]: either [layer][pair] (len==len(layers)) or [pair][layer] (len==n_pairs)
        - numpy.ndarray / torch.Tensor: shapes like (n_pairs,), (len(layers), n_pairs), (n_pairs, len(layers))
        """
        # normalize tensor/ndarray -> python lists
        if hasattr(raw, "detach") and callable(getattr(raw, "detach")):
            try:
                raw = raw.detach().cpu().tolist()
            except Exception:
                raw = raw.detach().tolist()
        elif hasattr(raw, "tolist") and callable(getattr(raw, "tolist")):
            try:
                raw = raw.tolist()
            except Exception:
                pass

        # case: single layer list
        if isinstance(raw, (list, tuple)):
            if len(raw) == n_pairs and all(not isinstance(x, (list, tuple)) for x in raw):
                return {layers[0]: [float(x) for x in raw]}

            # case: list-of-lists
            if raw and all(isinstance(x, (list, tuple)) for x in raw):
                # layer-major: [layer][pair]
                if len(raw) == len(layers) and all(len(x) == n_pairs for x in raw):
                    return {layers[i]: [float(v) for v in raw[i]] for i in range(len(layers))}

                # pair-major: [pair][layer]
                if len(raw) == n_pairs and all(len(x) == len(layers) for x in raw):
                    out: Dict[int, List[float]] = {layer: [] for layer in layers}
                    for row in raw:
                        for j, layer in enumerate(layers):
                            out[layer].append(float(row[j]))
                    return out

        raise ValueError(
            f"Unrecognized layerwise score format: type={type(raw)}, "
            f"expected n_pairs={n_pairs}, layers={layers}"
        )


