"""Build and persist Hybrid RAG indices (FAISS `IndexFlatIP` with BAAI/bge-m3 + LaTeX BM25Okapi)."""

from __future__ import annotations

import argparse
import json
import logging
import pickle
import re
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi

from src.rag.chunker import TheoremChunk, chunk_corpus
from src.utils.config import RAGConfig, load_env, load_rag_config

logger = logging.getLogger(__name__)

EmbedFn = Callable[[Sequence[str]], np.ndarray]

_LATEX_TOKEN_RE = re.compile(
    r"(?P<cmd_pow_call>\\[A-Za-z]+(?:\^(?:\{[^}]+\}|[A-Za-z0-9]+)|_(?:\{[^}]+\}|[A-Za-z0-9]+))+(?:\([^()]+\))?)"
    r"|(?P<cmd_call>\\[A-Za-z]+\([^()]+\))"
    r"|(?P<cmd>\\[A-Za-z]+)"
    r"|(?P<sym_pow>[A-Za-z0-9]+(?:\^(?:\{[^}]+\}|[A-Za-z0-9]+)|_(?:\{[^}]+\}|[A-Za-z0-9]+))+)"
    r"|(?P<coeff_var>[0-9]+[A-Za-z]+)"
    r"|(?P<word>[A-Za-zА-Яа-яЁё0-9]+)"
)
_POWER_SUB_RE = re.compile(r"[\^_](?:\{[^}]+\}|[A-Za-z0-9]+)")
_PAREN_ARG_RE = re.compile(r"\(([^()]+)\)")


def latex_tokenize(text: str) -> list[str]:
    """LaTeX-aware tokenizer distinguishing structural math forms like `\\sin(2x)` vs `\\sin^2(x)`."""
    tokens: list[str] = []
    for match in _LATEX_TOKEN_RE.finditer(text):
        kind = match.lastgroup
        raw = match.group(0)
        norm = raw.replace(" ", "").lower()

        if kind == "cmd_pow_call":
            tokens.append(norm)
            base_cmd = re.match(r"\\[a-z]+", norm)
            pow_parts = _POWER_SUB_RE.findall(norm)
            if base_cmd:
                if pow_parts:
                    tokens.append(base_cmd.group(0) + "".join(pow_parts))
                tokens.append(base_cmd.group(0))
            tokens.extend(pow_parts)
            arg_match = _PAREN_ARG_RE.search(norm)
            if arg_match:
                tokens.extend(latex_tokenize(arg_match.group(1)))
        elif kind == "cmd_call":
            tokens.append(norm)
            base_cmd = re.match(r"\\[a-z]+", norm)
            if base_cmd:
                tokens.append(base_cmd.group(0))
            arg_match = _PAREN_ARG_RE.search(norm)
            if arg_match:
                tokens.extend(latex_tokenize(arg_match.group(1)))
        elif kind == "sym_pow":
            tokens.append(norm)
            pow_parts = _POWER_SUB_RE.findall(norm)
            tokens.extend(pow_parts)
        else:
            tokens.append(norm)

    return tokens


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize float32 embedding matrix row-wise for inner-product cosine search."""
    mat = np.asarray(vectors, dtype=np.float32)
    if mat.ndim == 1:
        mat = mat.reshape(1, -1)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return mat / norms


def build_bm25_index(
    chunks: Sequence[TheoremChunk],
    *,
    k1: float = 1.5,
    b: float = 0.75,
) -> tuple[BM25Okapi, list[list[str]]]:
    """Build `BM25Okapi` sparse index using the LaTeX-aware tokenizer."""
    tokenized_corpus: list[list[str]] = []
    for chunk in chunks:
        full_text = f"{chunk.title}\n{chunk.section}\n{chunk.text}".strip()
        toks = latex_tokenize(full_text)
        tokenized_corpus.append(toks if toks else ["_empty_"])
    bm25 = BM25Okapi(tokenized_corpus, k1=k1, b=b)
    return bm25, tokenized_corpus


def build_dense_faiss_index(
    chunks: Sequence[TheoremChunk],
    *,
    model_name: str = "BAAI/bge-m3",
    device: str = "cuda",
    batch_size: int = 64,
    normalize_embeddings: bool = True,
    embed_fn: EmbedFn | None = None,
) -> tuple[Any, np.ndarray]:
    """Encode chunks with `BAAI/bge-m3` (or custom `embed_fn`) and build FAISS `IndexFlatIP`."""
    texts = [f"{c.title}\n{c.text}".strip() for c in chunks]
    if embed_fn is not None:
        raw_vecs = embed_fn(texts)
    else:
        from sentence_transformers import SentenceTransformer

        encoder = SentenceTransformer(model_name, device=device)
        raw_vecs = encoder.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=normalize_embeddings,
            show_progress_bar=True,
        )

    vecs = l2_normalize(np.asarray(raw_vecs, dtype=np.float32)) if normalize_embeddings else np.asarray(raw_vecs, dtype=np.float32)

    import faiss

    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(vecs)
    return index, vecs


def save_hybrid_index(
    index_dir: str | Path,
    *,
    chunks: Sequence[TheoremChunk],
    bm25: BM25Okapi,
    tokenized_corpus: Sequence[Sequence[str]],
    faiss_index: Any | None = None,
    dense_model_name: str = "BAAI/bge-m3",
) -> dict[str, str]:
    """Persist chunks JSONL, BM25 pickle, FAISS index, and metadata JSON to `index_dir`."""
    out_dir = Path(index_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    artifacts: dict[str, str] = {}

    chunks_path = out_dir / "chunks.jsonl"
    with chunks_path.open("w", encoding="utf-8") as fh:
        for chunk in chunks:
            fh.write(json.dumps(chunk.to_dict(), ensure_ascii=False) + "\n")
    artifacts["chunks"] = str(chunks_path)

    bm25_path = out_dir / "bm25.pkl"
    with bm25_path.open("wb") as fh:
        pickle.dump(
            {"bm25": bm25, "tokenized_corpus": list(tokenized_corpus)},
            fh,
            protocol=pickle.HIGHEST_PROTOCOL,
        )
    artifacts["bm25"] = str(bm25_path)

    if faiss_index is not None:
        import faiss

        faiss_path = out_dir / "faiss.index"
        faiss.write_index(faiss_index, str(faiss_path))
        artifacts["faiss"] = str(faiss_path)

    meta_path = out_dir / "index_meta.json"
    meta = {
        "num_chunks": len(chunks),
        "dense_model_name": dense_model_name,
        "faiss_index_type": "IndexFlatIP",
        "tokenizer": "latex_tokenize",
        "artifacts": artifacts,
    }
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    artifacts["meta"] = str(meta_path)
    return artifacts


def _load_corpus_jsonl(path: str | Path) -> list[dict[str, Any]]:
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"RAG theorem corpus not found: {file_path}")
    docs: list[dict[str, Any]] = []
    with file_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                docs.append(json.loads(stripped))
    return docs


def build_and_save_index(
    cfg: RAGConfig,
    *,
    corpus_path: str | Path | None = None,
    index_dir: str | Path | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Load corpus, chunk with LaTeX-aware chunker, build FAISS + BM25, and save to Drive."""
    target_corpus = Path(corpus_path or cfg.corpus_path)
    target_dir = Path(index_dir or cfg.index_dir)

    if dry_run and not target_corpus.exists():
        docs = [
            {
                "id": "demo_trig_1",
                "title": "Double Angle Identity",
                "section": "Trigonometry",
                "source": "ProofWiki",
                "text": "\\begin{theorem}\n$$\\sin(2x) = 2\\sin(x)\\cos(x)$$\n\\end{theorem}",
            },
            {
                "id": "demo_trig_2",
                "title": "Power Reduction Identity",
                "section": "Trigonometry",
                "source": "ProofWiki",
                "text": "\\begin{theorem}\n$$\\sin^2(x) = \\frac{1 - \\cos(2x)}{2}$$\n\\end{theorem}",
            },
        ]
    else:
        docs = _load_corpus_jsonl(target_corpus)

    chunks = chunk_corpus(docs, cfg.chunking)
    bm25, tokenized = build_bm25_index(chunks, k1=cfg.sparse.k1, b=cfg.sparse.b)

    if dry_run:
        return {
            "mode": "dry_run",
            "num_docs": len(docs),
            "num_chunks": len(chunks),
            "sample_tokens": tokenized[:2],
            "target_index_dir": str(target_dir),
        }

    faiss_index, _ = build_dense_faiss_index(
        chunks,
        model_name=cfg.dense.model_name,
        device=cfg.dense.device,
        batch_size=cfg.dense.batch_size,
        normalize_embeddings=cfg.dense.normalize_embeddings,
    )
    artifacts = save_hybrid_index(
        target_dir,
        chunks=chunks,
        bm25=bm25,
        tokenized_corpus=tokenized,
        faiss_index=faiss_index,
        dense_model_name=cfg.dense.model_name,
    )
    return {
        "mode": "build",
        "num_docs": len(docs),
        "num_chunks": len(chunks),
        "artifacts": artifacts,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.rag.build_index",
        description="Build FAISS (BAAI/bge-m3) + LaTeX BM25 indices for math theorem RAG.",
    )
    parser.add_argument("--config", default="configs/rag.yaml")
    parser.add_argument("--corpus_path", default=None)
    parser.add_argument("--index_dir", default=None)
    parser.add_argument("--dry_run", action="store_true", help="CPU-only chunking + BM25 check.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args = _build_parser().parse_args(list(argv) if argv is not None else None)
    env = load_env()
    cfg = load_rag_config(args.config, env=env)
    result = build_and_save_index(
        cfg,
        corpus_path=args.corpus_path,
        index_dir=args.index_dir,
        dry_run=args.dry_run,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
