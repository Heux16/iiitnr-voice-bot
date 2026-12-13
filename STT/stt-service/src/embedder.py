"""
Local GPU/CPU multilingual embedder (BAAI/bge-m3 & E5) for low-latency RAG retrieval.

Serves normalized embeddings via `/embed` on the local STT/GPU service so the
Streamlit UI, voice pipeline, and ingestion scripts avoid cloud embedding calls.
"""
from __future__ import annotations

import logging
import threading
import time

import numpy as np
import torch
import torch.nn.functional as F

from src.config import settings

LOGGER = logging.getLogger("stt-embedder")

_PASSAGE_TASK_TYPES = frozenset({"passage", "document", "retrieval_document"})


def _apply_e5_prefix(text: str, task_type: str = "query") -> str:
    """Apply E5 instruction prefix unless the caller already supplied one."""
    stripped = (text or "").strip()
    lower = stripped.lower()
    if lower.startswith(("query:", "passage:")):
        return stripped
    prefix = "passage: " if (task_type or "query").strip().lower() in _PASSAGE_TASK_TYPES else "query: "
    return f"{prefix}{stripped}"


class LocalE5Embedder:
    """Loads `BAAI/bge-m3` (or E5 model) on CUDA float16 / CPU float32."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-m3",
        device: str | None = None,
        local_files_only: bool = True,
        cpu_int8: bool | None = None,
        cpu_threads: int | None = None,
    ) -> None:
        from transformers import AutoModel, AutoTokenizer

        self.model_name = model_name
        self._is_e5 = "e5" in self.model_name.lower()

        req_device = (device or settings.EMBED_DEVICE or "cpu").strip().lower()
        if req_device == "cuda" and not torch.cuda.is_available():
            req_device = "cpu"
        self.device = req_device
        self._dtype = torch.float16 if self.device == "cuda" else torch.float32
        self._quantized = "none"

        t0 = time.monotonic()
        try:
            self._tokenizer, self._model = self._load_hf_model(
                AutoTokenizer, AutoModel, model_name, local_files_only=local_files_only
            )
        except Exception as exc:
            if local_files_only:
                LOGGER.warning(
                    "LocalMultilingualEmbedder local_files_only=True failed (%s); falling back to online fetch",
                    exc,
                )
                self._tokenizer, self._model = self._load_hf_model(
                    AutoTokenizer, AutoModel, model_name, local_files_only=False
                )
            else:
                raise

        self._model.to(self.device).eval()
        if self.device == "cpu":
            threads = settings.EMBED_CPU_THREADS if cpu_threads is None else int(cpu_threads)
            if threads > 0:
                torch.set_num_threads(threads)
            use_int8 = settings.EMBED_CPU_INT8 if cpu_int8 is None else bool(cpu_int8)
            if use_int8:
                try:
                    try:
                        from torch.ao.quantization import quantize_dynamic
                    except ImportError:
                        from torch.quantization import quantize_dynamic
                    self._model = quantize_dynamic(
                        self._model, {torch.nn.Linear}, dtype=torch.qint8
                    )
                    self._quantized = "qint8"
                except Exception as exc:
                    LOGGER.warning(
                        "CPU INT8 dynamic quantization failed (%s); continuing in FP32",
                        exc,
                    )
        LOGGER.info(
            "LocalMultilingualEmbedder '%s' loaded on %s (%s, quantized=%s, dim=%s) in %.0f ms",
            self.model_name,
            self.device,
            self._dtype,
            self._quantized,
            getattr(self._model.config, "hidden_size", "?"),
            (time.monotonic() - t0) * 1000,
        )

    def _load_hf_model(self, tokenizer_cls, model_cls, model_name: str, *, local_files_only: bool):
        tokenizer = tokenizer_cls.from_pretrained(model_name, local_files_only=local_files_only)
        try:
            model = model_cls.from_pretrained(
                model_name, dtype=self._dtype, local_files_only=local_files_only
            )
        except TypeError:
            model = model_cls.from_pretrained(
                model_name, torch_dtype=self._dtype, local_files_only=local_files_only
            )
        return tokenizer, model

    def embed(
        self,
        texts: list[str],
        *,
        task_type: str = "query",
        batch_size: int = 32,
    ) -> np.ndarray:
        """Encode texts into L2-normalized float32 embeddings."""
        hidden_dim = int(getattr(self._model.config, "hidden_size", 1024))
        if not texts:
            return np.zeros((0, hidden_dim), dtype=np.float32)

        is_passage = (task_type or "query").strip().lower() in _PASSAGE_TASK_TYPES
        max_len = 512 if is_passage else max(32, int(settings.EMBED_QUERY_MAX_LENGTH))
        prepared = (
            [_apply_e5_prefix(t, task_type) for t in texts]
            if self._is_e5
            else [(t or "").strip() for t in texts]
        )
        step = max(1, int(batch_size))
        chunks: list[np.ndarray] = []

        for start in range(0, len(prepared), step):
            batch = prepared[start : start + step]
            encoded = self._tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=max_len,
                return_tensors="pt",
            ).to(self.device)
            with torch.inference_mode():
                hidden = self._model(**encoded).last_hidden_state
                if self._is_e5:
                    mask = encoded["attention_mask"].unsqueeze(-1).float()
                    pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
                else:
                    # BGE-M3 dense representation uses normalized CLS hidden state
                    pooled = hidden[:, 0]
                normalized = F.normalize(pooled.float(), p=2, dim=-1)
            chunks.append(normalized.cpu().numpy().astype(np.float32))

        return chunks[0] if len(chunks) == 1 else np.vstack(chunks)

    def warmup(self) -> None:
        """Run a short warmup forward pass to compile GPU kernels."""
        t0 = time.monotonic()
        try:
            _ = self.embed(["warmup"], task_type="query")
            LOGGER.info("LocalMultilingualEmbedder warmup complete in %.0f ms", (time.monotonic() - t0) * 1000)
        except Exception as exc:
            LOGGER.warning("LocalMultilingualEmbedder warmup skipped: %s", exc)


LocalMultilingualEmbedder = LocalE5Embedder

_EMBEDDER_LOCK = threading.Lock()
_EMBEDDER_SINGLETON: LocalE5Embedder | None = None


def is_embedder_loaded() -> bool:
    """Return True when the local embedder singleton is already initialized."""
    return _EMBEDDER_SINGLETON is not None


def get_embedder() -> LocalE5Embedder:
    """Return or initialize the shared LocalMultilingualEmbedder singleton."""
    global _EMBEDDER_SINGLETON
    with _EMBEDDER_LOCK:
        if _EMBEDDER_SINGLETON is None:
            _EMBEDDER_SINGLETON = LocalE5Embedder(
                model_name=settings.EMBED_MODEL_NAME,
                device=settings.EMBED_DEVICE,
                local_files_only=settings.EMBED_LOCAL_FILES_ONLY,
                cpu_int8=settings.EMBED_CPU_INT8,
                cpu_threads=settings.EMBED_CPU_THREADS,
            )
        return _EMBEDDER_SINGLETON


def preload_embedder(*, warmup: bool = True) -> bool:
    """Preload the local embedder during service startup."""
    embedder = get_embedder()
    if warmup:
        embedder.warmup()
    return True
