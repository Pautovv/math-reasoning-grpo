"""LaTeX-aware chunker for mathematical theorem corpora (ProofWiki / LaTeX handbooks)."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from src.utils.config import ChunkingConfig

# Atomic LaTeX environments & display math blocks that must NEVER be split across chunks.
_PROTECTED_BLOCK_RE = re.compile(
    r"(?P<env>\\begin\{(?P<env_name>theorem|lemma|proof|proposition|corollary|definition)\*?\}.*?\\end\{(?P=env_name)\*?\})"
    r"|(?P<dollar_math>\$\$.*?\$\$)"
    r"|(?P<bracket_math>\\\[.*?\\\])",
    re.DOTALL,
)

_PARAGRAPH_SPLIT_RE = re.compile(r"\n\s*\n+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class TheoremChunk:
    """Single chunk of a mathematical document with preserved LaTeX blocks and metadata."""

    chunk_id: str
    text: str
    title: str
    section: str
    source: str
    chunk_index: int
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "text": self.text,
            "title": self.title,
            "section": self.section,
            "source": self.source,
            "chunk_index": self.chunk_index,
            "metadata": self.metadata,
        }


def split_into_atomic_segments(text: str, *, max_plain_chars: int = 900) -> list[tuple[str, bool]]:
    """Split text into `(segment_text, is_protected)` preserving LaTeX environments & display math."""
    segments: list[tuple[str, bool]] = []
    cursor = 0

    for match in _PROTECTED_BLOCK_RE.finditer(text):
        start, end = match.span()
        if start > cursor:
            plain = text[cursor:start]
            _append_plain_segments(segments, plain, max_plain_chars=max_plain_chars)
        protected_block = match.group(0).strip()
        if protected_block:
            segments.append((protected_block, True))
        cursor = end

    if cursor < len(text):
        _append_plain_segments(segments, text[cursor:], max_plain_chars=max_plain_chars)

    return segments


def _append_plain_segments(
    out: list[tuple[str, bool]],
    plain: str,
    *,
    max_plain_chars: int,
) -> None:
    """Split unprotected prose on paragraph or sentence boundaries without touching math blocks."""
    for para in _PARAGRAPH_SPLIT_RE.split(plain):
        cleaned = para.strip()
        if not cleaned:
            continue
        if len(cleaned) <= max_plain_chars:
            out.append((cleaned, False))
            continue

        sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(cleaned) if s.strip()]
        buf: list[str] = []
        buf_len = 0
        for sent in sentences:
            add_len = len(sent) + (1 if buf else 0)
            if buf and buf_len + add_len > max_plain_chars:
                out.append((" ".join(buf), False))
                buf = [sent]
                buf_len = len(sent)
            else:
                buf.append(sent)
                buf_len += add_len
        if buf:
            out.append((" ".join(buf), False))


def chunk_latex_document(
    text: str,
    *,
    title: str = "",
    section: str = "",
    source: str = "",
    doc_id: str = "doc",
    chunk_size_chars: int = 900,
    chunk_overlap_chars: int = 150,
    extra_metadata: Mapping[str, Any] | None = None,
) -> list[TheoremChunk]:
    """Chunk a LaTeX math document without ever splitting theorem/lemma/proof or display math blocks."""
    cleaned = text.strip()
    if not cleaned:
        return []

    segments = split_into_atomic_segments(cleaned, max_plain_chars=chunk_size_chars)
    if not segments:
        return []

    raw_chunks: list[list[tuple[str, bool]]] = []
    current: list[tuple[str, bool]] = []
    current_len = 0

    for seg_text, is_protected in segments:
        sep_len = 2 if current else 0
        if current and current_len + sep_len + len(seg_text) > chunk_size_chars:
            raw_chunks.append(current)

            # Build overlap from trailing unprotected segments (never slicing inside protected blocks)
            overlap: list[tuple[str, bool]] = []
            overlap_len = 0
            if chunk_overlap_chars > 0:
                for prev_text, prev_prot in reversed(current):
                    if prev_prot:
                        break
                    if overlap_len + len(prev_text) > chunk_overlap_chars:
                        break
                    overlap.insert(0, (prev_text, prev_prot))
                    overlap_len += len(prev_text) + 2

            current = [*overlap, (seg_text, is_protected)]
            current_len = sum(len(t) for t, _ in current) + max(0, len(current) - 1) * 2
        else:
            current.append((seg_text, is_protected))
            current_len += sep_len + len(seg_text)

    if current:
        raw_chunks.append(current)

    base_meta = dict(extra_metadata) if extra_metadata else {}
    chunks: list[TheoremChunk] = []
    for idx, seg_list in enumerate(raw_chunks):
        chunk_text = "\n\n".join(t for t, _ in seg_list).strip()
        chunks.append(
            TheoremChunk(
                chunk_id=f"{doc_id}_c{idx:04d}",
                text=chunk_text,
                title=title.strip(),
                section=section.strip(),
                source=source.strip(),
                chunk_index=idx,
                metadata={
                    **base_meta,
                    "title": title.strip(),
                    "section": section.strip(),
                    "source": source.strip(),
                },
            )
        )
    return chunks


def chunk_corpus(
    documents: Sequence[Mapping[str, Any]],
    cfg: ChunkingConfig | None = None,
) -> list[TheoremChunk]:
    """Chunk a collection of theorem/reference documents using `ChunkingConfig`."""
    chunk_size = cfg.chunk_size_chars if cfg else 900
    chunk_overlap = cfg.chunk_overlap_chars if cfg else 150

    all_chunks: list[TheoremChunk] = []
    for idx, doc in enumerate(documents):
        text = str(doc.get("text") or doc.get("content") or "").strip()
        if not text:
            continue
        doc_id = str(doc.get("id") or doc.get("doc_id") or f"doc_{idx:05d}")
        title = str(doc.get("title") or doc.get("theorem") or "")
        section = str(doc.get("section") or doc.get("topic") or "")
        source = str(doc.get("source") or "")
        extra = {
            k: v
            for k, v in doc.items()
            if k not in ("text", "content", "id", "doc_id", "title", "theorem", "section", "topic", "source")
        }
        all_chunks.extend(
            chunk_latex_document(
                text,
                title=title,
                section=section,
                source=source,
                doc_id=doc_id,
                chunk_size_chars=chunk_size,
                chunk_overlap_chars=chunk_overlap,
                extra_metadata=extra,
            )
        )
    return all_chunks
