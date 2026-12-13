"""
local_embedder.py — Client for local GPU multilingual embeddings (BAAI/bge-m3 & E5).

Calls the local GPU `/embed` endpoint hosted by `STT/stt-service` (:8001/embed)
with a lazy in-process Transformers fallback when torch/transformers are available
in the active Python environment.
"""
from __future__ import annotations

import logging
import threading
from typing import Sequence

import requests

LOGGER = logging.getLogger(__name__)

_HTTP_SESSION = requests.Session()
_INPROCESS_LOCK = threading.Lock()
_INPROCESS_EMBEDDER = None

_PASSAGE_TASKS = frozenset({"passage", "document", "retrieval_document"})
_LOCAL_MODEL_MARKERS = ("bge", "e5", "multilingual-e5", "qwen3-embedding", "embeddinggemma")


def is_local_embedding_model(model_name: str | None) -> bool:
    """Return True when `model_name` identifies a supported local multilingual model."""
    if not model_name:
        return False
    lower = model_name.strip().lower()
    return any(tok in lower for tok in _LOCAL_MODEL_MARKERS)


def is_local_e5_model(model_name: str | None) -> bool:
    """Backwards-compatible alias for checking local multilingual index models."""
    return is_local_embedding_model(model_name)


def _map_task_type(task_type: str | None) -> str:
    if task_type and task_type.strip().lower() in _PASSAGE_TASKS:
        return "passage"
    return "query"


def _embed_inprocess(texts: Sequence[str], task: str, batch_size: int) -> list[list[float]]:
    global _INPROCESS_EMBEDDER
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer

    from app import config as _app_config

    model_name = getattr(_app_config, "LOCAL_EMBEDDING_MODEL", "BAAI/bge-m3")
    is_e5 = "e5" in model_name.lower()

    with _INPROCESS_LOCK:
        if _INPROCESS_EMBEDDER is None or _INPROCESS_EMBEDDER[0] != model_name:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            dtype = torch.float16 if device == "cuda" else torch.float32
            try:
                tok = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
                try:
                    mod = AutoModel.from_pretrained(model_name, dtype=dtype, local_files_only=True)
                except TypeError:
                    mod = AutoModel.from_pretrained(model_name, torch_dtype=dtype, local_files_only=True)
            except Exception:
                tok = AutoTokenizer.from_pretrained(model_name, local_files_only=False)
                try:
                    mod = AutoModel.from_pretrained(model_name, dtype=dtype, local_files_only=False)
                except TypeError:
                    mod = AutoModel.from_pretrained(model_name, torch_dtype=dtype, local_files_only=False)
            mod.to(device).eval()
            _INPROCESS_EMBEDDER = (model_name, tok, mod, device)

        _, tok, mod, device = _INPROCESS_EMBEDDER

    if is_e5:
        prefix = "passage: " if task == "passage" else "query: "
        prepared = [
            t.strip() if t.strip().lower().startswith(("query:", "passage:")) else f"{prefix}{t.strip()}"
            for t in texts
        ]
    else:
        prepared = [(t or "").strip() for t in texts]

    vectors: list[list[float]] = []
    step = max(1, int(batch_size))
    for start in range(0, len(prepared), step):
        batch = prepared[start : start + step]
        enc = tok(batch, padding=True, truncation=True, max_length=512, return_tensors="pt").to(device)
        with torch.inference_mode():
            out = mod(**enc).last_hidden_state
            if is_e5:
                mask = enc["attention_mask"].unsqueeze(-1).float()
                pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            else:
                pooled = out[:, 0]
            normed = F.normalize(pooled.float(), p=2, dim=-1)
        vectors.extend(normed.cpu().tolist())
    return vectors


def embed_texts_local(
    texts: Sequence[str],
    *,
    task_type: str | None = "RETRIEVAL_QUERY",
    batch_size: int = 32,
    endpoint_url: str | None = None,
    timeout_s: float = 30.0,
) -> list[list[float]]:
    """
    Embed texts using the local multilingual endpoint, falling back to in-process Transformers if available.
    """
    if not texts:
        return []

    from app import config as _app_config

    url = (endpoint_url or getattr(_app_config, "LOCAL_EMBEDDING_URL", "http://127.0.0.1:8001/embed")).strip()
    mapped_task = _map_task_type(task_type)
    step = max(1, int(batch_size))

    try:
        all_vectors: list[list[float]] = []
        for start in range(0, len(texts), step):
            batch = list(texts[start : start + step])
            resp = _HTTP_SESSION.post(
                url,
                json={"texts": batch, "task_type": mapped_task, "batch_size": step},
                timeout=timeout_s,
            )
            resp.raise_for_status()
            data = resp.json()
            batch_vecs = data.get("embeddings")
            if not isinstance(batch_vecs, list) or len(batch_vecs) != len(batch):
                raise RuntimeError(f"Invalid response from local embed endpoint {url}")
            all_vectors.extend(batch_vecs)
        return all_vectors
    except requests.RequestException as http_err:
        try:
            return _embed_inprocess(texts, mapped_task, step)
        except Exception as fallback_err:
            raise RuntimeError(
                f"Local embedding service unreachable at {url} ({http_err}) "
                f"and in-process fallback unavailable ({fallback_err}). "
                f"Start STT/stt-service in minor1 env."
            ) from http_err
