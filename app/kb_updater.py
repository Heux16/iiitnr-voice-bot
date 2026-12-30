"""
kb_updater.py — Incremental Knowledge Base & Vector Database updater.

Persists admin-verified Q&A entries into `data/general/admin_verified_qa.md`,
embeds only new/uncached chunks with the configured embedding model, and
atomically updates `index/faiss.index`, `index/metadata.json`,
`index/index_info.json`, and `index/embedding_cache_<model>.pkl`.
"""
from __future__ import annotations

import hashlib
import json
import os
import pickle
import re
import tempfile
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator

import faiss
import numpy as np

from app.config import (
    DATA_DIR,
    EMBEDDING_MODEL,
    INDEX_DIR,
    INGESTION_PIPELINE_VERSION,
)
from app.index_status import file_sha256
from ingestion.build_index import chunks_to_metadata
from ingestion.chunking import Chunk
from ingestion.extract_markdown import extract_markdown_with_report

ADMIN_KB_FILENAME = "admin_verified_qa.md"
ADMIN_KB_REL_PATH = Path("general") / ADMIN_KB_FILENAME
ADMIN_KB_TITLE = "Admin Verified Knowledge Base"

_ENTRY_BLOCK_RE = re.compile(
    r"<!--\s*KB_ENTRY_START:(?P<entry_id>[^\s>]+)\s*-->\s*\n"
    r"(?P<body>.*?)"
    r"\n<!--\s*KB_ENTRY_END:(?P=entry_id)\s*-->",
    re.DOTALL,
)
_META_LINE_RE = re.compile(
    r"^\*\*Category:\*\*\s*(?P<category>[^|]+?)\s*\|\s*"
    r"\*\*Ticket ID:\*\*\s*(?P<ticket_id>[^|]+?)\s*\|\s*"
    r"\*\*Updated:\*\*\s*(?P<updated_at>.+?)\s*$",
    re.MULTILINE,
)
_QA_BODY_RE = re.compile(
    r"\*\*Question:\*\*\s*(?P<question>.*?)\n+\*\*Answer:\*\*\s*(?P<answer>.*)",
    re.DOTALL,
)


@dataclass
class AdminKbEntry:
    """One verified Q&A entry stored in `admin_verified_qa.md`."""

    entry_id: str
    question: str
    answer: str
    category: str = "general"
    ticket_id: int | None = None
    updated_at: str = ""


@dataclass(frozen=True)
class PublishResult:
    """Outcome summary returned after updating the KB and vector index."""

    mode: str  # "incremental_append" | "rebuild" | "remove" | "noop"
    entry_id: str
    chunks_added: int
    total_chunks: int
    kb_file: str


def _default_embed_fn(texts: list[str]) -> list[list[float]]:
    from app.llm_client import TASK_TYPE_DOCUMENT, embed_texts

    return embed_texts(
        texts,
        task_type=TASK_TYPE_DOCUMENT,
        batch_delay=0.0,
    )


def _heading_title_for(question: str) -> str:
    single_line = re.sub(r"\s+", " ", (question or "").strip())
    cleaned = re.sub(r"[#*_`]+", "", single_line).strip()
    return (cleaned[:140] or "Verified Question").strip()


def _format_entry_block(entry: AdminKbEntry) -> str:
    heading = _heading_title_for(entry.question)
    ticket_label = f"#{entry.ticket_id}" if entry.ticket_id is not None else "Manual"
    category = (entry.category or "general").strip() or "general"
    updated = entry.updated_at or datetime.now(timezone.utc).isoformat(timespec="seconds")
    question = (entry.question or "").strip()
    answer = (entry.answer or "").strip()
    return "\n".join([
        f"<!-- KB_ENTRY_START:{entry.entry_id} -->",
        f"## {heading}",
        "",
        f"**Category:** {category} | **Ticket ID:** {ticket_label} | **Updated:** {updated}",
        "",
        f"**Question:** {question}",
        "",
        f"**Answer:** {answer}",
        f"<!-- KB_ENTRY_END:{entry.entry_id} -->",
    ])


def _render_kb_markdown(entries: list[AdminKbEntry]) -> str:
    header = (
        f"# {ADMIN_KB_TITLE}\n\n"
        "<!-- Official answers added by IIIT-NR administrators from resolved helpdesk tickets. -->\n"
    )
    if not entries:
        return header
    blocks = "\n\n".join(_format_entry_block(e) for e in entries)
    return f"{header}\n{blocks}\n"


def _parse_kb_markdown(text: str) -> list[AdminKbEntry]:
    entries: list[AdminKbEntry] = []
    for match in _ENTRY_BLOCK_RE.finditer(text or ""):
        entry_id = match.group("entry_id").strip()
        body = match.group("body").strip()

        category = "general"
        ticket_id: int | None = None
        updated_at = ""

        meta_match = _META_LINE_RE.search(body)
        if meta_match:
            category = meta_match.group("category").strip() or "general"
            raw_tid = meta_match.group("ticket_id").strip()
            if raw_tid.startswith("#") and raw_tid[1:].isdigit():
                ticket_id = int(raw_tid[1:])
            elif raw_tid.isdigit():
                ticket_id = int(raw_tid)
            updated_at = meta_match.group("updated_at").strip()

        qa_match = _QA_BODY_RE.search(body)
        if qa_match:
            question = qa_match.group("question").strip()
            answer = qa_match.group("answer").strip()
        else:
            heading_match = re.search(r"^##\s+(.+)$", body, re.MULTILINE)
            question = heading_match.group(1).strip() if heading_match else entry_id
            answer = body

        entries.append(
            AdminKbEntry(
                entry_id=entry_id,
                question=question,
                answer=answer,
                category=category,
                ticket_id=ticket_id,
                updated_at=updated_at,
            )
        )
    return entries


class KnowledgeBaseUpdater:
    """Manages `admin_verified_qa.md` and keeps FAISS + metadata + index_info synchronized."""

    def __init__(
        self,
        data_dir: Path | str = DATA_DIR,
        index_dir: Path | str = INDEX_DIR,
        embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.index_dir = Path(index_dir)
        self.kb_path = self.data_dir / ADMIN_KB_REL_PATH
        self._embed_fn = embed_fn or _default_embed_fn
        self._thread_lock = threading.Lock()

    @contextmanager
    def _write_lock(self, timeout_s: float = 30.0) -> Iterator[None]:
        lock_path = self.index_dir / ".kb_update.lock"
        self.index_dir.mkdir(parents=True, exist_ok=True)
        with self._thread_lock:
            deadline = time.monotonic() + timeout_s
            fd: int | None = None
            while True:
                try:
                    fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_RDWR)
                    os.write(fd, f"{os.getpid()}".encode("ascii"))
                    break
                except FileExistsError:
                    try:
                        age = time.time() - lock_path.stat().st_mtime
                        if age > 120.0:
                            lock_path.unlink(missing_ok=True)
                            continue
                    except OSError:
                        pass
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"Timed out waiting for KB lock: {lock_path}")
                    time.sleep(0.05)
            try:
                yield
            finally:
                if fd is not None:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
                try:
                    lock_path.unlink(missing_ok=True)
                except OSError:
                    pass

    @staticmethod
    def _tmp_path(path: Path) -> Path:
        return path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")

    def _atomic_write_text(self, path: Path, content: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._tmp_path(path)
        tmp.write_text(content, encoding="utf-8")
        os.replace(tmp, path)

    def _atomic_write_json(self, path: Path, payload: Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._tmp_path(path)
        with tmp.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2)
        os.replace(tmp, path)

    def _atomic_write_faiss(self, index: faiss.Index, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._tmp_path(path)
        faiss.write_index(index, str(tmp))
        os.replace(tmp, path)

    def _atomic_write_pickle(self, path: Path, payload: Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._tmp_path(path)
        with tmp.open("wb") as fh:
            pickle.dump(payload, fh)
        os.replace(tmp, path)

    def _load_index_artifacts(self) -> tuple[faiss.Index, list[dict], dict]:
        index_path = self.index_dir / "faiss.index"
        metadata_path = self.index_dir / "metadata.json"
        info_path = self.index_dir / "index_info.json"

        if not index_path.exists() or not metadata_path.exists():
            raise FileNotFoundError(
                f"FAISS index or metadata not found in {self.index_dir}. "
                "Run `python ingestion/build_index.py --yes` first."
            )

        index = faiss.read_index(str(index_path))
        with metadata_path.open("r", encoding="utf-8") as fh:
            metadata = json.load(fh)
        if index.ntotal != len(metadata):
            raise ValueError(
                f"Index and metadata out of sync ({index.ntotal} vectors vs {len(metadata)} entries)."
            )

        info: dict = {}
        if info_path.exists():
            try:
                with info_path.open("r", encoding="utf-8") as fh:
                    info = json.load(fh)
            except (OSError, json.JSONDecodeError):
                info = {}
        return index, metadata, info

    def _embedding_cache_path(self, info: dict) -> Path:
        embed_meta = info.get("embedding") if isinstance(info, dict) else None
        model_name = (
            embed_meta.get("model")
            if isinstance(embed_meta, dict) and embed_meta.get("model")
            else EMBEDDING_MODEL
        )
        safe_tag = re.sub(r"[^a-zA-Z0-9._-]+", "_", str(model_name))
        return self.index_dir / f"embedding_cache_{safe_tag}.pkl"

    def _load_embedding_cache(self, cache_path: Path) -> dict[str, list[float]]:
        if not cache_path.exists():
            return {}
        try:
            with cache_path.open("rb") as fh:
                loaded = pickle.load(fh)
            return loaded if isinstance(loaded, dict) else {}
        except Exception:
            return {}

    def _embed_chunks_with_cache(
        self,
        chunks: list[Chunk],
        info: dict,
    ) -> tuple[np.ndarray, dict[str, list[float]], Path, bool]:
        cache_path = self._embedding_cache_path(info)
        cache = self._load_embedding_cache(cache_path)
        if not chunks:
            return np.zeros((0, 0), dtype=np.float32), cache, cache_path, False

        hashes = [hashlib.sha256(c.embed_text.encode("utf-8")).hexdigest() for c in chunks]
        missing_idx = [i for i, h in enumerate(hashes) if h not in cache]
        cache_dirty = False
        if missing_idx:
            missing_texts = [chunks[i].embed_text for i in missing_idx]
            new_vecs = self._embed_fn(missing_texts)
            if len(new_vecs) != len(missing_texts):
                raise RuntimeError(
                    f"Embedding count mismatch: expected {len(missing_texts)}, got {len(new_vecs)}."
                )
            for idx, vec in zip(missing_idx, new_vecs):
                cache[hashes[idx]] = [float(x) for x in vec]
            cache_dirty = True

        matrix = np.array([cache[h] for h in hashes], dtype=np.float32)
        faiss.normalize_L2(matrix)
        return matrix, cache, cache_path, cache_dirty

    @staticmethod
    def _chunk_markdown_text(markdown_text: str) -> tuple[list[Chunk], Any]:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_file = Path(tmp_dir) / ADMIN_KB_FILENAME
            tmp_file.write_text(markdown_text, encoding="utf-8")
            chunks, report = extract_markdown_with_report(tmp_file, min_chunk_size=1)
        for chunk in chunks:
            chunk.source_document = ADMIN_KB_FILENAME
        return chunks, report

    @staticmethod
    def _update_index_info(
        info: dict,
        *,
        all_metadata: list[dict],
        kb_path: Path | None,
        admin_chunks_count: int,
        admin_pages_count: int,
        extraction_report: Any | None,
        dimension: int,
    ) -> dict:
        updated = dict(info) if isinstance(info, dict) else {}
        updated["built_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        updated.setdefault("pipeline_version", INGESTION_PIPELINE_VERSION)
        updated.setdefault("embedding_task_type", "RETRIEVAL_DOCUMENT")

        embed_info = dict(updated.get("embedding") or {})
        embed_info.setdefault("model", EMBEDDING_MODEL)
        embed_info["dimension"] = dimension
        embed_info["includes_heading_path"] = True
        updated["embedding"] = embed_info

        docs = [
            dict(doc)
            for doc in (updated.get("source_documents") or [])
            if isinstance(doc, dict) and doc.get("name") != ADMIN_KB_FILENAME
        ]
        if kb_path is not None and kb_path.exists() and admin_chunks_count > 0:
            doc_entry: dict[str, Any] = {
                "name": ADMIN_KB_FILENAME,
                "sha256": file_sha256(kb_path),
                "size_bytes": kb_path.stat().st_size,
                "pages_with_text": admin_pages_count,
                "chunks": admin_chunks_count,
            }
            if extraction_report is not None:
                doc_entry["extraction"] = {
                    "lines_raw": extraction_report.lines_raw,
                    "lines_kept": extraction_report.lines_kept,
                    "dropped": dict(extraction_report.dropped),
                    "pages_empty_after_cleaning": [],
                }
            docs.append(doc_entry)
        updated["source_documents"] = docs

        pages_per_doc: dict[str, set[int]] = {}
        spans: list[int] = []
        char_total = 0
        for item in all_metadata:
            pages = item.get("page_numbers") or []
            spans.append(len(pages))
            char_total += int(item.get("char_count", len(item.get("text", ""))))
            pages_per_doc.setdefault(item.get("source_document", ""), set()).update(pages)

        updated["stats"] = {
            "total_documents": len(docs),
            "total_chunks": len(all_metadata),
            "total_pages": sum(len(p) for p in pages_per_doc.values()),
            "max_pages_per_chunk": max(spans) if spans else 0,
            "avg_pages_per_chunk": round(sum(spans) / len(spans), 2) if spans else 0,
            "single_page_chunks": sum(1 for s in spans if s == 1),
            "avg_chars_per_chunk": round(char_total / len(all_metadata)) if all_metadata else 0,
        }
        return updated

    def list_entries(self) -> list[AdminKbEntry]:
        """Read all structured Q&A entries currently stored in `admin_verified_qa.md`."""
        if not self.kb_path.exists():
            return []
        return _parse_kb_markdown(self.kb_path.read_text(encoding="utf-8", errors="replace"))

    def _rebuild_admin_portion(
        self,
        entries: list[AdminKbEntry],
        *,
        mode: str,
        target_entry_id: str,
    ) -> PublishResult:
        index, metadata, info = self._load_index_artifacts()
        dim = int(index.d)

        new_kb_text = _render_kb_markdown(entries)
        admin_chunks: list[Chunk] = []
        report = None
        if entries:
            admin_chunks, report = self._chunk_markdown_text(new_kb_text)

        admin_vecs, cache, cache_path, cache_dirty = self._embed_chunks_with_cache(admin_chunks, info)
        if len(admin_chunks) > 0 and admin_vecs.shape[1] != dim:
            raise ValueError(
                f"Embedding dimension {admin_vecs.shape[1]} does not match FAISS index dimension {dim}."
            )

        kept_indices: list[int] = []
        kept_metadata: list[dict] = []
        for idx, meta in enumerate(metadata):
            if meta.get("source_document") != ADMIN_KB_FILENAME:
                kept_indices.append(idx)
                kept_metadata.append(dict(meta))

        kept_vecs = (
            np.vstack([index.reconstruct(int(i)) for i in kept_indices]).astype(np.float32)
            if kept_indices
            else np.zeros((0, dim), dtype=np.float32)
        )

        if len(kept_vecs) and len(admin_vecs):
            combined_vecs = np.vstack([kept_vecs, admin_vecs]).astype(np.float32)
        elif len(kept_vecs):
            combined_vecs = kept_vecs
        elif len(admin_vecs):
            combined_vecs = admin_vecs.astype(np.float32)
        else:
            combined_vecs = np.zeros((0, dim), dtype=np.float32)

        new_index = faiss.IndexFlatIP(dim)
        if len(combined_vecs):
            new_index.add(combined_vecs)

        admin_metadata = chunks_to_metadata(admin_chunks)
        combined_metadata = kept_metadata + admin_metadata
        for new_idx, item in enumerate(combined_metadata):
            item["chunk_index"] = new_idx

        if entries:
            self._atomic_write_text(self.kb_path, new_kb_text)
            kb_for_info: Path | None = self.kb_path
        else:
            if self.kb_path.exists():
                self.kb_path.unlink()
            kb_for_info = None

        updated_info = self._update_index_info(
            info,
            all_metadata=combined_metadata,
            kb_path=kb_for_info,
            admin_chunks_count=len(admin_metadata),
            admin_pages_count=len(admin_metadata),
            extraction_report=report,
            dimension=dim,
        )

        if cache_dirty:
            self._atomic_write_pickle(cache_path, cache)
        self._atomic_write_faiss(new_index, self.index_dir / "faiss.index")
        self._atomic_write_json(self.index_dir / "metadata.json", combined_metadata)
        self._atomic_write_json(self.index_dir / "index_info.json", updated_info)

        return PublishResult(
            mode=mode,
            entry_id=target_entry_id,
            chunks_added=len(admin_metadata),
            total_chunks=len(combined_metadata),
            kb_file=str(self.kb_path),
        )

    def publish_entry(
        self,
        entry_id: str,
        question: str,
        answer: str,
        *,
        category: str = "general",
        ticket_id: int | None = None,
    ) -> PublishResult:
        """
        Add or update a verified Q&A entry in `admin_verified_qa.md` and the FAISS index.

        New entries append incrementally to `faiss.index` and `metadata.json` without
        touching existing vectors. Edits to existing entries rebuild the admin portion
        while reconstructing base document vectors directly from `faiss.index`.
        """
        clean_id = re.sub(r"[^a-zA-Z0-9._-]+", "_", (entry_id or "").strip())
        clean_q = (question or "").strip()
        clean_a = (answer or "").strip()
        if not clean_id:
            raise ValueError("entry_id must not be empty.")
        if not clean_q:
            raise ValueError("Question must not be empty.")
        if not clean_a:
            raise ValueError("Answer must not be empty.")

        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        new_entry = AdminKbEntry(
            entry_id=clean_id,
            question=clean_q,
            answer=clean_a,
            category=(category or "general").strip() or "general",
            ticket_id=ticket_id,
            updated_at=now,
        )

        with self._write_lock():
            existing_entries = self.list_entries()
            existing_idx = next(
                (i for i, e in enumerate(existing_entries) if e.entry_id == clean_id),
                None,
            )
            if existing_idx is not None:
                updated_entries = list(existing_entries)
                updated_entries[existing_idx] = new_entry
                return self._rebuild_admin_portion(
                    updated_entries,
                    mode="rebuild",
                    target_entry_id=clean_id,
                )

            # Fast incremental append path for brand-new entries.
            index, metadata, info = self._load_index_artifacts()
            dim = int(index.d)

            max_admin_page = 0
            existing_admin_chunks = 0
            for item in metadata:
                if item.get("source_document") == ADMIN_KB_FILENAME:
                    existing_admin_chunks += 1
                    for p in item.get("page_numbers") or []:
                        if int(p) > max_admin_page:
                            max_admin_page = int(p)

            single_entry_md = f"# {ADMIN_KB_TITLE}\n\n{_format_entry_block(new_entry)}\n"
            new_chunks, _ = self._chunk_markdown_text(single_entry_md)
            if not new_chunks:
                raise RuntimeError("No chunks generated from the verified Q&A entry.")

            for chunk in new_chunks:
                chunk.page_numbers = [max_admin_page + p for p in chunk.page_numbers]

            new_vecs, cache, cache_path, cache_dirty = self._embed_chunks_with_cache(new_chunks, info)
            if new_vecs.shape[1] != dim:
                raise ValueError(
                    f"Embedding dimension {new_vecs.shape[1]} does not match FAISS index dimension {dim}."
                )

            old_ntotal = int(index.ntotal)
            for offset, chunk in enumerate(new_chunks):
                chunk.chunk_index = old_ntotal + offset

            index.add(new_vecs)
            new_meta_entries = chunks_to_metadata(new_chunks)
            updated_metadata = list(metadata) + new_meta_entries

            updated_entries = existing_entries + [new_entry]
            full_kb_text = _render_kb_markdown(updated_entries)
            self._atomic_write_text(self.kb_path, full_kb_text)

            total_admin_chunks = existing_admin_chunks + len(new_meta_entries)
            updated_info = self._update_index_info(
                info,
                all_metadata=updated_metadata,
                kb_path=self.kb_path,
                admin_chunks_count=total_admin_chunks,
                admin_pages_count=total_admin_chunks,
                extraction_report=None,
                dimension=dim,
            )

            if cache_dirty:
                self._atomic_write_pickle(cache_path, cache)
            self._atomic_write_faiss(index, self.index_dir / "faiss.index")
            self._atomic_write_json(self.index_dir / "metadata.json", updated_metadata)
            self._atomic_write_json(self.index_dir / "index_info.json", updated_info)

            return PublishResult(
                mode="incremental_append",
                entry_id=clean_id,
                chunks_added=len(new_meta_entries),
                total_chunks=len(updated_metadata),
                kb_file=str(self.kb_path),
            )

    def remove_entry(self, entry_id: str) -> PublishResult:
        """Remove an admin KB entry from `admin_verified_qa.md` and the FAISS index."""
        clean_id = (entry_id or "").strip()
        with self._write_lock():
            existing = self.list_entries()
            filtered = [e for e in existing if e.entry_id != clean_id]
            if len(filtered) == len(existing):
                _, metadata, _ = self._load_index_artifacts()
                return PublishResult(
                    mode="noop",
                    entry_id=clean_id,
                    chunks_added=0,
                    total_chunks=len(metadata),
                    kb_file=str(self.kb_path),
                )
            return self._rebuild_admin_portion(
                filtered,
                mode="remove",
                target_entry_id=clean_id,
            )
