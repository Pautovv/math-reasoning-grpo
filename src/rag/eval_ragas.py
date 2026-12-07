"""RAGAS evaluation (`Context Recall` & `Faithfulness`) via Google AI Studio + local BAAI/bge-m3."""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from src.utils.config import EnvSettings, load_env

logger = logging.getLogger(__name__)


def build_ragas_llm_kwargs(env: EnvSettings, *, model_name: str | None = None) -> dict[str, Any]:
    """Build `langchain_openai.ChatOpenAI` kwargs targeting Google AI Studio OpenAI-compat endpoint."""
    return {
        "model": model_name or env.gemini_model,
        "api_key": env.gemini_api_key,
        "base_url": env.gemini_base_url,
        "temperature": 0.0,
        "max_retries": 0,
    }


def build_ragas_run_config_kwargs(
    *,
    max_workers: int = 2,
    max_retries: int = 5,
    timeout: int = 120,
) -> dict[str, Any]:
    """Build `ragas.RunConfig` kwargs tuned for free-tier Google AI Studio RPM."""
    return {
        "max_workers": max_workers,
        "max_retries": max_retries,
        "timeout": timeout,
    }


def build_local_embeddings_kwargs(
    *,
    model_name: str = "BAAI/bge-m3",
    device: str = "cuda",
) -> dict[str, Any]:
    """Build local HuggingFace embeddings kwargs so no external embeddings API quota is used."""
    return {
        "model_name": model_name,
        "model_kwargs": {"device": device},
        "encode_kwargs": {"normalize_embeddings": True},
    }


def _is_rate_limit_exception(exc: BaseException) -> bool:
    status_code = getattr(exc, "status_code", None)
    if status_code == 429:
        return True
    msg = str(exc).lower()
    return "429" in msg or "rate limit" in msg or "resource_exhausted" in msg


def evaluate_with_fallback(
    eval_fn: Callable[[str], dict[str, Any]],
    *,
    primary_model: str,
    fallback_model: str,
) -> dict[str, Any]:
    """Run RAGAS evaluation on `primary_model` and automatically fall back to `fallback_model` on 429."""
    try:
        res = eval_fn(primary_model)
        return {**res, "judge_model": primary_model, "used_fallback": False}
    except Exception as exc:
        if not fallback_model or fallback_model == primary_model or not _is_rate_limit_exception(exc):
            raise
        logger.warning(
            "RAGAS judge hit rate limit on %s (%s); switching to fallback %s",
            primary_model,
            exc,
            fallback_model,
        )
        res = eval_fn(fallback_model)
        return {**res, "judge_model": fallback_model, "used_fallback": True}


def run_ragas_evaluation(
    samples: Sequence[dict[str, Any]],
    *,
    env: EnvSettings,
    embedding_model: str = "BAAI/bge-m3",
    device: str = "cuda",
    max_workers: int = 2,
    max_retries: int = 5,
) -> dict[str, Any]:
    """Evaluate `Context Recall` and `Faithfulness` using `ragas`, Gemini judge, and local BGE-M3."""
    # Lazy Colab imports so local macOS CPU tests never require ragas/langchain-openai/torch
    from datasets import Dataset
    from langchain_community.embeddings import HuggingFaceEmbeddings
    from langchain_openai import ChatOpenAI
    from ragas import RunConfig, evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import context_recall, faithfulness

    ragas_dataset = Dataset.from_list(
        [
            {
                "question": str(s["question"]),
                "answer": str(s["answer"]),
                "contexts": list(s["contexts"]),
                "ground_truth": str(s["ground_truth"]),
            }
            for s in samples
        ]
    )

    emb_kwargs = build_local_embeddings_kwargs(model_name=embedding_model, device=device)
    local_embeddings = LangchainEmbeddingsWrapper(HuggingFaceEmbeddings(**emb_kwargs))
    run_cfg = RunConfig(**build_ragas_run_config_kwargs(max_workers=max_workers, max_retries=max_retries))

    def _run_for_model(model_name: str) -> dict[str, Any]:
        llm = LangchainLLMWrapper(ChatOpenAI(**build_ragas_llm_kwargs(env, model_name=model_name)))
        result = evaluate(
            dataset=ragas_dataset,
            metrics=[context_recall, faithfulness],
            llm=llm,
            embeddings=local_embeddings,
            run_config=run_cfg,
        )
        scores = dict(result) if isinstance(result, dict) else result.to_pandas().mean(numeric_only=True).to_dict()
        return {
            "num_samples": len(samples),
            "metrics": {k: round(float(v), 4) for k, v in scores.items()},
        }

    return evaluate_with_fallback(
        _run_for_model,
        primary_model=env.gemini_model,
        fallback_model=env.gemini_fallback_model,
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.rag.eval_ragas",
        description="Evaluate Hybrid RAG Context Recall & Faithfulness with RAGAS + Gemini + BAAI/bge-m3.",
    )
    parser.add_argument("--input_path", default=None, help="JSONL with question, answer, contexts, ground_truth.")
    parser.add_argument("--output_path", default=None, help="Output JSON report path.")
    parser.add_argument("--embedding_model", default="BAAI/bge-m3")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max_workers", type=int, default=2)
    parser.add_argument("--max_retries", type=int, default=5)
    parser.add_argument("--dry_run", action="store_true", help="Print resolved RAGAS config without running.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args = _build_parser().parse_args(list(argv) if argv is not None else None)
    env = load_env()

    if args.dry_run:
        llm_cfg = build_ragas_llm_kwargs(env)
        llm_cfg["api_key"] = "***REDACTED***"
        print(
            json.dumps(
                {
                    "mode": "dry_run",
                    "llm": llm_cfg,
                    "fallback_model": env.gemini_fallback_model,
                    "embeddings": build_local_embeddings_kwargs(
                        model_name=args.embedding_model, device=args.device
                    ),
                    "run_config": build_ragas_run_config_kwargs(
                        max_workers=args.max_workers, max_retries=args.max_retries
                    ),
                    "metrics": ["context_recall", "faithfulness"],
                },
                indent=2,
            )
        )
        return 0

    if not args.input_path:
        raise ValueError("--input_path is required when not using --dry_run")

    samples = [
        json.loads(line)
        for line in Path(args.input_path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    report = run_ragas_evaluation(
        samples,
        env=env,
        embedding_model=args.embedding_model,
        device=args.device,
        max_workers=args.max_workers,
        max_retries=args.max_retries,
    )
    if args.output_path:
        out = Path(args.output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
