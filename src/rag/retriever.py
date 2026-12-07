"""Hybrid RAG retriever: FAISS top-30 + BM25 top-30 -> RRF (k=60) top-15 -> Cross-Encoder top-3."""

from __future__ import annotations

import json
import pickle
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi

from src.rag.build_index import l2_normalize, latex_tokenize
from src.rag.chunker import TheoremChunk
from src.utils.config import RAGConfig
from src.utils.prompts import CONTEXT_CLOSE, CONTEXT_OPEN, format_context_block

DenseSearchFn = Callable[[str, int], list[tuple[int, float]]]
RerankFn = Callable[[str, Sequence[str]], Sequence[float]]


@dataclass(frozen=True)
class RetrievedChunk:
    """Retrieved theorem chunk with final relevance score."""

    chunk_id: str
    text: str
    title: str
    section: str
    source: str
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)


def reciprocal_rank_fusion(
    dense_ranked: Sequence[tuple[int, float]],
    sparse_ranked: Sequence[tuple[int, float]],
    *,
    rrf_k: int = 60,
    dense_weight: float = 1.0,
    sparse_weight: float = 1.0,
    top_k: int = 15,
) -> list[tuple[int, float]]:
    """Fuse dense and sparse ranked `(doc_idx, score)` lists via Reciprocal Rank Fusion."""
    scores: dict[int, float] = {}

    for rank, (doc_idx, _score) in enumerate(dense_ranked, start=1):
        scores[doc_idx] = scores.get(doc_idx, 0.0) + (dense_weight / (rrf_k + rank))

    for rank, (doc_idx, _score) in enumerate(sparse_ranked, start=1):
        scores[doc_idx] = scores.get(doc_idx, 0.0) + (sparse_weight / (rrf_k + rank))

    fused = sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))
    return fused[:top_k]


class HybridRetriever:
    """Two-stage Hybrid Retriever (FAISS + LaTeX BM25 -> RRF -> BAAI/bge-reranker-v2-m3)."""

    def __init__(
        self,
        *,
        chunks: Sequence[TheoremChunk],
        bm25: BM25Okapi,
        cfg: RAGConfig | None = None,
        faiss_index: Any | None = None,
        dense_encoder: Any | None = None,
        cross_encoder: Any | None = None,
        dense_search_fn: DenseSearchFn | None = None,
        rerank_fn: RerankFn | None = None,
    ) -> None:
        self.chunks = list(chunks)
        self.bm25 = bm25
        self.cfg = cfg
        self._faiss_index = faiss_index
        self._dense_encoder = dense_encoder
        self._cross_encoder = cross_encoder
        self._dense_search_fn = dense_search_fn
        self._rerank_fn = rerank_fn

        self.dense_top_k = cfg.dense.top_k if cfg else 30
        self.sparse_top_k = cfg.sparse.top_k if cfg else 30
        self.rrf_k = cfg.fusion.rrf_k if cfg else 60
        self.candidate_k = cfg.fusion.candidate_k if cfg else 15
        self.rerank_enabled = cfg.reranker.enabled if cfg else True
        self.final_top_k = cfg.reranker.top_k if cfg else 3
        self.max_context_chars = cfg.max_context_chars if cfg else 4000

    @classmethod
    def from_index_dir(
        cls,
        index_dir: str | Path,
        cfg: RAGConfig,
        *,
        load_dense: bool = True,
        load_reranker: bool = True,
    ) -> HybridRetriever:
        """Load persisted chunks, BM25, FAISS index, and optionally GPU encoders from `index_dir`."""
        base = Path(index_dir)
        chunks_path = base / "chunks.jsonl"
        bm25_path = base / "bm25.pkl"
        faiss_path = base / "faiss.index"

        chunks: list[TheoremChunk] = []
        with chunks_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if not stripped:
                    continue
                row = json.loads(stripped)
                chunks.append(
                    TheoremChunk(
                        chunk_id=row["chunk_id"],
                        text=row["text"],
                        title=row.get("title", ""),
                        section=row.get("section", ""),
                        source=row.get("source", ""),
                        chunk_index=int(row.get("chunk_index", 0)),
                        metadata=row.get("metadata", {}),
                    )
                )

        with bm25_path.open("rb") as fh:
            bm25_payload = pickle.load(fh)
        bm25 = bm25_payload["bm25"]

        faiss_index = None
        dense_encoder = None
        if load_dense and faiss_path.exists():
            import faiss
            from sentence_transformers import SentenceTransformer

            faiss_index = faiss.read_index(str(faiss_path))
            dense_encoder = SentenceTransformer(cfg.dense.model_name, device=cfg.dense.device)

        cross_encoder = None
        if load_reranker and cfg.reranker.enabled:
            from sentence_transformers import CrossEncoder

            cross_encoder = CrossEncoder(cfg.reranker.model_name, device=cfg.reranker.device)

        return cls(
            chunks=chunks,
            bm25=bm25,
            cfg=cfg,
            faiss_index=faiss_index,
            dense_encoder=dense_encoder,
            cross_encoder=cross_encoder,
        )

    def _search_sparse(self, query: str, top_k: int) -> list[tuple[int, float]]:
        q_tokens = latex_tokenize(query)
        if not q_tokens or not self.chunks:
            return []
        scores = np.asarray(self.bm25.get_scores(q_tokens), dtype=np.float32)
        k = min(top_k, len(self.chunks))
        top_indices = np.argsort(-scores, kind="mergesort")[:k]
        return [(int(idx), float(scores[idx])) for idx in top_indices]

    def _search_dense(self, query: str, top_k: int) -> list[tuple[int, float]]:
        if self._dense_search_fn is not None:
            return self._dense_search_fn(query, top_k)
        if self._faiss_index is None or self._dense_encoder is None or not self.chunks:
            return []
        q_vec = self._dense_encoder.encode([query], normalize_embeddings=True)
        q_norm = l2_normalize(np.asarray(q_vec, dtype=np.float32))
        k = min(top_k, len(self.chunks))
        dists, indices = self._faiss_index.search(q_norm, k)
        results: list[tuple[int, float]] = []
        for idx, score in zip(indices[0], dists[0], strict=True):
            if int(idx) >= 0:
                results.append((int(idx), float(score)))
        return results

    def _rerank(self, query: str, candidate_indices: Sequence[int]) -> list[tuple[int, float]]:
        if not candidate_indices:
            return []
        candidate_texts = [
            f"{self.chunks[idx].title}\n{self.chunks[idx].text}".strip() for idx in candidate_indices
        ]
        if self._rerank_fn is not None:
            scores = [float(s) for s in self._rerank_fn(query, candidate_texts)]
        elif self._cross_encoder is not None:
            pairs = [(query, txt) for txt in candidate_texts]
            raw_scores = self._cross_encoder.predict(pairs)
            scores = [float(s) for s in raw_scores]
        else:
            return [(idx, float(len(candidate_indices) - i)) for i, idx in enumerate(candidate_indices)]

        scored = list(zip(candidate_indices, scores, strict=True))
        scored.sort(key=lambda pair: (-pair[1], pair[0]))
        return scored

    def retrieve(self, query: str, *, top_k: int | None = None) -> list[RetrievedChunk]:
        """Run FAISS top-30 + BM25 top-30 -> RRF (k=60) top-15 -> Cross-Encoder top-3."""
        if not self.chunks:
            return []

        dense_hits = self._search_dense(query, self.dense_top_k)
        sparse_hits = self._search_sparse(query, self.sparse_top_k)

        fused = reciprocal_rank_fusion(
            dense_hits,
            sparse_hits,
            rrf_k=self.rrf_k,
            top_k=min(self.candidate_k, len(self.chunks)),
        )
        candidate_indices = [doc_idx for doc_idx, _ in fused]

        final_k = top_k if top_k is not None else self.final_top_k
        if self.rerank_enabled and (self._rerank_fn is not None or self._cross_encoder is not None):
            ranked = self._rerank(query, candidate_indices)[:final_k]
        else:
            ranked = fused[:final_k]

        results: list[RetrievedChunk] = []
        for doc_idx, score in ranked:
            chunk = self.chunks[doc_idx]
            results.append(
                RetrievedChunk(
                    chunk_id=chunk.chunk_id,
                    text=chunk.text,
                    title=chunk.title,
                    section=chunk.section,
                    source=chunk.source,
                    score=round(float(score), 6),
                    metadata=dict(chunk.metadata),
                )
            )
        return results

    def format_context(
        self,
        chunks: Sequence[RetrievedChunk | Mapping[str, Any]],
        *,
        max_context_chars: int | None = None,
    ) -> str:
        """Wrap top retrieved chunks in `<context>...</context>` while respecting `max_context_chars`."""
        limit = max_context_chars if max_context_chars is not None else self.max_context_chars
        docs: list[dict[str, str]] = []
        used_chars = len(CONTEXT_OPEN) + len(CONTEXT_CLOSE) + 4

        for item in chunks:
            if isinstance(item, RetrievedChunk):
                doc = {"title": item.title, "text": item.text, "source": item.source}
            else:
                doc = {
                    "title": str(item.get("title") or ""),
                    "text": str(item.get("text") or item.get("content") or ""),
                    "source": str(item.get("source") or ""),
                }
            est_len = len(doc["title"]) + len(doc["text"]) + len(doc["source"]) + 16
            if docs and used_chars + est_len > limit:
                break
            docs.append(doc)
            used_chars += est_len

        return format_context_block(docs)
