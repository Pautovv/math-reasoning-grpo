"""CPU-only unit tests for Stage 4 Hybrid RAG (`chunker`, `build_index`, `retriever`, `eval_ragas`)."""

from __future__ import annotations

from typing import Any

import pytest

from src.rag.build_index import build_bm25_index, latex_tokenize
from src.rag.chunker import TheoremChunk, chunk_latex_document
from src.rag.eval_ragas import (
    build_local_embeddings_kwargs,
    build_ragas_llm_kwargs,
    build_ragas_run_config_kwargs,
    evaluate_with_fallback,
)
from src.rag.retriever import HybridRetriever, reciprocal_rank_fusion
from src.utils.config import EnvSettings, load_rag_config


def test_latex_chunker_preserves_theorem_lemma_proof_and_math_blocks() -> None:
    doc = (
        "Introductory paragraph explaining trigonometric identities and standard notation.\n\n"
        "\\begin{theorem}\n"
        "For all real numbers $x$, the double-angle sine formula holds:\n"
        "$$\\sin(2x) = 2\\sin(x)\\cos(x)$$\n"
        "\\end{theorem}\n\n"
        "\\begin{lemma}\n"
        "Using angle addition:\n"
        "\\[\\sin(a + b) = \\sin(a)\\cos(b) + \\cos(a)\\sin(b)\\]\n"
        "\\end{lemma}\n\n"
        "\\begin{proof}\n"
        "Set $a = x$ and $b = x$ in the lemma above. Then $\\sin(x+x) = 2\\sin(x)\\cos(x)$. QED.\n"
        "\\end{proof}\n\n"
        "Concluding remarks about applications in integration and Fourier analysis."
    )

    # Tight chunk_size_chars forces multiple chunks, yet every protected block must remain intact.
    chunks = chunk_latex_document(
        doc,
        title="Double-Angle Formula",
        section="Trigonometry",
        source="ProofWiki",
        doc_id="pw_001",
        chunk_size_chars=140,
        chunk_overlap_chars=30,
    )
    assert len(chunks) >= 4
    joined = "\n".join(c.text for c in chunks)
    assert "\\begin{theorem}" in joined and "\\end{theorem}" in joined

    for chunk in chunks:
        assert chunk.title == "Double-Angle Formula"
        assert chunk.section == "Trigonometry"
        assert chunk.source == "ProofWiki"
        assert chunk.metadata["section"] == "Trigonometry"
        # No protected environment or display formula may be split across chunk boundaries
        assert chunk.text.count("\\begin{theorem}") == chunk.text.count("\\end{theorem}")
        assert chunk.text.count("\\begin{lemma}") == chunk.text.count("\\end{lemma}")
        assert chunk.text.count("\\begin{proof}") == chunk.text.count("\\end{proof}")
        assert chunk.text.count("$$") % 2 == 0
        assert chunk.text.count("\\[") == chunk.text.count("\\]")


def test_latex_tokenizer_distinguishes_sin_2x_and_sin_squared_x() -> None:
    toks_double = set(latex_tokenize(r"\sin(2x)"))
    toks_squared = set(latex_tokenize(r"\sin^2(x)"))

    assert toks_double != toks_squared
    assert r"\sin(2x)" in toks_double and r"\sin(2x)" not in toks_squared
    assert "2x" in toks_double and "2x" not in toks_squared
    assert r"\sin^2(x)" in toks_squared and r"\sin^2(x)" not in toks_double
    assert "^2" in toks_squared and "^2" not in toks_double

    # Verify BM25Okapi ranks the exact matching formula first
    chunks = [
        TheoremChunk("c0", r"\sin(2x) = 2\sin(x)\cos(x)", "Double angle", "Trig", "ProofWiki", 0),
        TheoremChunk("c1", r"\sin^2(x) = \frac{1 - \cos(2x)}{2}", "Power reduction", "Trig", "ProofWiki", 1),
        TheoremChunk("c2", r"a^2 + b^2 = c^2", "Pythagoras", "Geom", "ProofWiki", 2),
    ]
    bm25, _ = build_bm25_index(chunks)
    scores_2x = bm25.get_scores(latex_tokenize(r"\sin(2x)"))
    scores_sq = bm25.get_scores(latex_tokenize(r"\sin^2(x)"))
    assert scores_2x[0] > scores_2x[1]
    assert scores_sq[1] > scores_sq[0]


def test_reciprocal_rank_fusion_scores_and_top_k() -> None:
    dense = [(10, 0.95), (2, 0.90), (5, 0.85)]
    sparse = [(2, 12.0), (10, 10.0), (7, 8.0)]

    fused = reciprocal_rank_fusion(dense, sparse, rrf_k=60, top_k=15)
    # Doc 2: rank 2 in dense (1/62) + rank 1 in sparse (1/61)
    # Doc 10: rank 1 in dense (1/61) + rank 2 in sparse (1/62)
    # Both tie at 1/61 + 1/62; tie-break by smaller doc_idx -> doc 2 before doc 10
    expected_top = (1.0 / 61.0) + (1.0 / 62.0)
    assert fused[0][0] == 2
    assert fused[1][0] == 10
    assert fused[0][1] == pytest.approx(expected_top)
    assert fused[1][1] == pytest.approx(expected_top)
    assert {idx for idx, _ in fused} == {2, 5, 7, 10}

    # Respects top_k cap
    capped = reciprocal_rank_fusion(
        [(i, 1.0 / (i + 1)) for i in range(30)],
        [(i, 1.0 / (i + 1)) for i in range(30)],
        rrf_k=60,
        top_k=15,
    )
    assert len(capped) == 15


def test_hybrid_retriever_pipeline_and_format_context() -> None:
    env = EnvSettings(gemini_api_key="dummy")
    cfg = load_rag_config("configs/rag.yaml", env=env)
    assert cfg.dense.top_k == 30
    assert cfg.sparse.top_k == 30
    assert cfg.fusion.rrf_k == 60
    assert cfg.fusion.candidate_k == 15
    assert cfg.reranker.top_k == 3

    chunks = [
        TheoremChunk(
            chunk_id=f"c_{i}",
            text=f"Theorem statement {i}: \\sin(2x) = 2\\sin(x)\\cos(x)" if i == 4 else f"Irrelevant lemma {i}.",
            title=f"Theorem {i}",
            section="Math",
            source="ProofWiki",
            chunk_index=i,
        )
        for i in range(20)
    ]
    bm25, _ = build_bm25_index(chunks)

    retriever = HybridRetriever(
        chunks=chunks,
        bm25=bm25,
        cfg=cfg,
        dense_search_fn=lambda _q, k: [(4, 0.99), *[(i, 0.5 - i * 0.01) for i in range(20) if i != 4]][:k],
        rerank_fn=lambda _q, texts: [10.0 if "\\sin(2x)" in t else 1.0 for t in texts],
    )

    top3 = retriever.retrieve(r"Find \sin(2x)")
    assert len(top3) == 3
    assert top3[0].chunk_id == "c_4"

    ctx = retriever.format_context(top3)
    assert ctx.startswith("<context>\n")
    assert ctx.endswith("\n</context>")
    assert "Theorem 4" in ctx
    assert r"\sin(2x)" in ctx


def test_eval_ragas_config_and_429_fallback() -> None:
    env = EnvSettings(
        gemini_api_key="test-key",
        gemini_base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        gemini_model="gemini-3.5-flash-lite",
        gemini_fallback_model="gemini-3.1-flash-lite",
    )
    llm_kwargs = build_ragas_llm_kwargs(env)
    assert llm_kwargs["base_url"] == env.gemini_base_url
    assert llm_kwargs["api_key"] == "test-key"
    assert llm_kwargs["model"] == "gemini-3.5-flash-lite"

    run_cfg = build_ragas_run_config_kwargs(max_workers=2, max_retries=5)
    assert run_cfg["max_workers"] == 2
    assert run_cfg["max_retries"] == 5

    emb_cfg = build_local_embeddings_kwargs(model_name="BAAI/bge-m3", device="cuda")
    assert emb_cfg["model_name"] == "BAAI/bge-m3"
    assert emb_cfg["encode_kwargs"]["normalize_embeddings"] is True

    called_models: list[str] = []

    def _fake_eval(model_name: str) -> dict[str, Any]:
        called_models.append(model_name)
        if model_name == "gemini-3.5-flash-lite":
            err = RuntimeError("HTTP 429 rate limit exceeded")
            raise err
        return {"metrics": {"context_recall": 0.85, "faithfulness": 0.92}}

    report = evaluate_with_fallback(
        _fake_eval,
        primary_model=env.gemini_model,
        fallback_model=env.gemini_fallback_model,
    )
    assert called_models == ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite"]
    assert report["used_fallback"] is True
    assert report["judge_model"] == "gemini-3.1-flash-lite"
    assert report["metrics"]["context_recall"] == 0.85
