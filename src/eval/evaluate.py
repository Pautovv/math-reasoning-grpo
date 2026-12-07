"""Unified vLLM evaluation runner for MATH-500, GSM8K, and IFEval across all model stages."""

from __future__ import annotations

import argparse
import gc
import json
import logging
import re
import shutil
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from src.data.verifier import extract_last_boxed, verify_math_equivalence
from src.utils.config import EvalConfig, load_env, load_eval_config, load_rag_config
from src.utils.prompts import (
    THINK_CLOSE,
    build_rag_messages,
    build_reasoning_messages,
)

logger = logging.getLogger(__name__)

EvalMode = Literal["base_4shot", "reasoning", "reasoning_rag"]
GenerateFn = Callable[[Sequence[str], int], list[str]]

BASE_4SHOT_PREFIX = (
    "Solve each math problem step by step and put the final answer inside \\boxed{}.\n\n"
    "Problem: What is 12 + 15?\n"
    "Solution: Adding 12 and 15 gives 27. Final answer: \\boxed{27}\n\n"
    "Problem: Solve 3x - 6 = 9 for x.\n"
    "Solution: 3x = 15, so x = 5. Final answer: \\boxed{5}\n\n"
    "Problem: Simplify 2/4 + 1/4.\n"
    "Solution: 2/4 + 1/4 = 3/4. Final answer: \\boxed{\\frac{3}{4}}\n\n"
    "Problem: A rectangle has width 4 and length 7. What is its area?\n"
    "Solution: Area = 4 * 7 = 28. Final answer: \\boxed{28}\n\n"
)

_NUMBER_FALLBACK_RE = re.compile(r"####\s*([^\n]+)")
_SENTENCE_RE = re.compile(r"[.!?]+(?:\s+|$)")
_BULLET_LINE_RE = re.compile(r"^\s*(?:[-*]|\d+[.)])\s+\S+", re.MULTILINE)
_HIGHLIGHT_RE = re.compile(r"\*[^*\n]+\*")
_TITLE_RE = re.compile(r"<<[^<>\n]+>>")


def strip_think_block(text: str) -> str:
    """Return the visible post-reasoning text after `</think>` for IFEval constraint checks."""
    if THINK_CLOSE in text:
        return text.split(THINK_CLOSE, 1)[1].strip()
    return text.strip()


def extract_math_prediction(text: str, *, allow_hash_fallback: bool = False) -> str | None:
    """Extract final math prediction from `\\boxed{...}` (or GSM8K `####` fallback)."""
    boxed = extract_last_boxed(text)
    if boxed is not None:
        return boxed
    if allow_hash_fallback:
        match = _NUMBER_FALLBACK_RE.search(text)
        if match:
            return match.group(1).strip()
    return None


def score_math_benchmark(
    items: Sequence[dict[str, Any]],
    predictions: Sequence[str],
    *,
    allow_hash_fallback: bool = False,
) -> tuple[float, list[dict[str, Any]]]:
    """Compute Pass@1 accuracy on MATH-500 / GSM8K via `src/data/verifier.py`."""
    if len(items) != len(predictions):
        raise ValueError("`items` and `predictions` lengths must match")
    if not items:
        return 0.0, []

    correct = 0
    details: list[dict[str, Any]] = []
    for item, raw_pred in zip(items, predictions, strict=True):
        gold = str(item["ground_truth"]).strip()
        extracted = extract_math_prediction(raw_pred, allow_hash_fallback=allow_hash_fallback)
        is_ok = False
        method = "missing_boxed"
        if extracted is not None:
            outcome = verify_math_equivalence(extracted, gold)
            is_ok = outcome.is_equivalent
            method = outcome.method
        if is_ok:
            correct += 1
        details.append(
            {
                "id": item.get("id"),
                "problem": item["problem"],
                "ground_truth": gold,
                "extracted": extracted,
                "correct": is_ok,
                "method": method,
                "prediction": raw_pred,
            }
        )
    return correct / len(items), details


def _check_relation(actual: int, target: int, relation: str | None) -> bool:
    rel = (relation or "at least").lower().strip()
    if rel in ("less than", "lt"):
        return actual < target
    if rel in ("at most", "le"):
        return actual <= target
    if rel in ("equal", "eq", "exactly"):
        return actual == target
    return actual >= target


def check_ifeval_instruction(response: str, instruction_id: str, kwargs: dict[str, Any] | None) -> bool:
    """Evaluate a single IFEval verifiable constraint against the visible assistant response."""
    visible = strip_think_block(response)
    params = kwargs or {}

    if instruction_id == "length_constraints:number_words":
        words = re.findall(r"\S+", visible)
        return _check_relation(len(words), int(params.get("num_words", 0)), params.get("relation"))

    if instruction_id == "length_constraints:number_sentences":
        sents = [s for s in _SENTENCE_RE.split(visible) if s.strip()]
        return _check_relation(len(sents), int(params.get("num_sentences", 0)), params.get("relation"))

    if instruction_id == "length_constraints:number_paragraphs":
        paras = [p for p in re.split(r"\n\s*\n+", visible) if p.strip()]
        return len(paras) == int(params.get("num_paragraphs", 1))

    if instruction_id == "keywords:existence":
        keywords = params.get("keywords") or []
        lowered = visible.lower()
        return all(str(kw).lower() in lowered for kw in keywords)

    if instruction_id == "keywords:forbidden_words":
        forbidden = params.get("forbidden_words") or []
        lowered = visible.lower()
        return all(str(w).lower() not in lowered for w in forbidden)

    if instruction_id == "keywords:frequency":
        kw = str(params.get("keyword", "")).lower()
        count = visible.lower().count(kw) if kw else 0
        return _check_relation(count, int(params.get("frequency", 1)), params.get("relation"))

    if instruction_id == "punctuation:no_comma":
        return "," not in visible

    if instruction_id == "detectable_format:json_format":
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", visible.strip(), flags=re.IGNORECASE)
        try:
            json.loads(cleaned)
            return True
        except json.JSONDecodeError:
            return False

    if instruction_id == "detectable_format:number_bullet_lists":
        bullets = _BULLET_LINE_RE.findall(visible)
        return len(bullets) == int(params.get("num_bullets", 1))

    if instruction_id == "detectable_format:title":
        return bool(_TITLE_RE.search(visible))

    if instruction_id == "detectable_format:number_highlighted_sections":
        highlights = _HIGHLIGHT_RE.findall(visible)
        return len(highlights) >= int(params.get("num_highlights", 1))

    if instruction_id == "change_case:english_uppercase":
        letters = [ch for ch in visible if ch.isalpha()]
        return bool(letters) and all(ch.isupper() for ch in letters)

    if instruction_id == "change_case:english_lowercase":
        letters = [ch for ch in visible if ch.isalpha()]
        return bool(letters) and all(ch.islower() for ch in letters)

    if instruction_id == "startend:end_checker":
        end_phrase = str(params.get("end_phrase", "")).strip()
        return visible.rstrip().endswith(end_phrase) if end_phrase else True

    if instruction_id == "startend:quotation":
        s = visible.strip()
        return len(s) >= 2 and s.startswith('"') and s.endswith('"')

    if instruction_id == "detectable_content:postscript":
        marker = str(params.get("postscript_marker", "P.S.")).strip()
        return marker.lower() in visible.lower()

    # Unknown/unimplemented IFEval constraint ID: treat conservatively as False in strict mode
    return False


def score_ifeval_benchmark(
    items: Sequence[dict[str, Any]],
    predictions: Sequence[str],
) -> tuple[float, list[dict[str, Any]]]:
    """Compute IFEval strict prompt-level accuracy (all constraints in a prompt must pass)."""
    if len(items) != len(predictions):
        raise ValueError("`items` and `predictions` lengths must match")
    if not items:
        return 0.0, []

    strict_passed = 0
    details: list[dict[str, Any]] = []
    for item, raw_pred in zip(items, predictions, strict=True):
        inst_ids = item.get("instruction_id_list") or []
        inst_kwargs = item.get("kwargs") or [{} for _ in inst_ids]
        checks = [
            check_ifeval_instruction(raw_pred, inst_id, kw)
            for inst_id, kw in zip(inst_ids, inst_kwargs, strict=True)
        ]
        all_ok = all(checks) if checks else True
        if all_ok:
            strict_passed += 1
        details.append(
            {
                "id": item.get("key") or item.get("id"),
                "prompt": item["prompt"],
                "instruction_id_list": inst_ids,
                "checks": checks,
                "strict_pass": all_ok,
                "prediction": raw_pred,
            }
        )
    return strict_passed / len(items), details


def format_eval_prompts(
    items: Sequence[dict[str, Any]],
    *,
    benchmark: str,
    mode: EvalMode,
    retriever: Any | None = None,
) -> list[str]:
    """Build prompts for `base_4shot`, `reasoning`, or `reasoning_rag` modes."""
    prompts: list[str] = []
    is_ifeval = benchmark.lower() == "ifeval"

    for item in items:
        if is_ifeval:
            text = str(item["prompt"])
            if mode == "base_4shot":
                prompts.append(text)
            else:
                prompts.append(
                    f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n"
                )
            continue

        problem = str(item["problem"])
        if mode == "base_4shot":
            prompts.append(f"{BASE_4SHOT_PREFIX}Problem: {problem}\nSolution:")
        elif mode == "reasoning_rag" and retriever is not None:
            chunks = retriever.retrieve(problem)
            ctx = retriever.format_context(chunks)
            msgs = build_rag_messages(problem, ctx)
            prompts.append(
                f"<|im_start|>system\n{msgs[0]['content']}<|im_end|>\n"
                f"<|im_start|>user\n{msgs[1]['content']}<|im_end|>\n"
                "<|im_start|>assistant\n"
            )
        else:
            msgs = build_reasoning_messages(problem)
            prompts.append(
                f"<|im_start|>system\n{msgs[0]['content']}<|im_end|>\n"
                f"<|im_start|>user\n{msgs[1]['content']}<|im_end|>\n"
                "<|im_start|>assistant\n"
            )
    return prompts


def load_hf_benchmark(benchmark: str, *, max_samples: int | None = None) -> list[dict[str, Any]]:
    """Lazy-load MATH-500, GSM8K, or IFEval from HuggingFace."""
    from datasets import load_dataset

    key = benchmark.lower()
    if key == "math500":
        ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
        rows = [
            {"id": str(r.get("unique_id") or i), "problem": str(r["problem"]), "ground_truth": str(r["answer"])}
            for i, r in enumerate(ds)
        ]
    elif key == "gsm8k":
        ds = load_dataset("openai/gsm8k", "main", split="test")
        rows = []
        for i, r in enumerate(ds):
            ans = str(r["answer"])
            gt = ans.rsplit("####", 1)[-1].strip() if "####" in ans else ans.strip()
            rows.append({"id": f"gsm8k_{i}", "problem": str(r["question"]), "ground_truth": gt})
    elif key == "ifeval":
        ds = load_dataset("google/IFEval", split="train")
        rows = [
            {
                "id": str(r.get("key") or i),
                "prompt": str(r["prompt"]),
                "instruction_id_list": list(r.get("instruction_id_list") or []),
                "kwargs": list(r.get("kwargs") or []),
            }
            for i, r in enumerate(ds)
        ]
    else:
        raise ValueError(f"Unsupported benchmark: {benchmark}")

    return rows[:max_samples] if max_samples is not None else rows


def _make_vllm_generator(cfg: EvalConfig, *, adapter_path: str | None) -> GenerateFn:
    """Lazily initialize vLLM engine (with optional LoRA adapter) for GPU inference."""
    import os

    if cfg.vllm.attention_backend:
        os.environ.setdefault("VLLM_ATTENTION_BACKEND", cfg.vllm.attention_backend)
    if not cfg.vllm.use_v1:
        os.environ.setdefault("VLLM_USE_V1", "0")

    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    llm = LLM(
        model=cfg.model_name,
        dtype="bfloat16" if cfg.bf16 else cfg.vllm.dtype,
        gpu_memory_utilization=cfg.vllm.gpu_memory_utilization,
        max_model_len=cfg.vllm.max_model_len,
        tensor_parallel_size=cfg.vllm.tensor_parallel_size,
        enable_lora=bool(adapter_path),
        max_lora_rank=cfg.vllm.max_lora_rank,
    )
    lora_req = LoRARequest("eval_adapter", 1, str(adapter_path)) if adapter_path else None

    def _generate(prompts: Sequence[str], max_tokens: int) -> list[str]:
        params = SamplingParams(
            temperature=cfg.generation.temperature,
            top_p=cfg.generation.top_p,
            max_tokens=max_tokens,
            n=1,
        )
        outputs = llm.generate(list(prompts), params, lora_request=lora_req)
        return [out.outputs[0].text for out in outputs]

    return _generate


def run_evaluation(
    *,
    run_name: str,
    mode: EvalMode,
    cfg: EvalConfig,
    benchmarks: Sequence[str] = ("math500", "gsm8k", "ifeval"),
    adapter_path: str | None = None,
    results_dir: str | Path = "results",
    drive_dir: str | Path | None = None,
    max_samples: int | None = None,
    retriever: Any | None = None,
    benchmark_data: dict[str, list[dict[str, Any]]] | None = None,
    generate_fn: GenerateFn | None = None,
) -> dict[str, Any]:
    """Run evaluation across MATH-500, GSM8K, and IFEval, saving JSON locally and on Google Drive."""
    eff_adapter = adapter_path if adapter_path is not None else (None if mode == "base_4shot" else cfg.adapter_path)

    items_by_bench: dict[str, list[dict[str, Any]]] = {}
    prompts_by_bench: dict[str, list[str]] = {}
    for bench in benchmarks:
        b_key = bench.lower()
        items = (
            benchmark_data[b_key]
            if benchmark_data is not None and b_key in benchmark_data
            else load_hf_benchmark(b_key, max_samples=max_samples)
        )
        items_by_bench[b_key] = items
        prompts_by_bench[b_key] = format_eval_prompts(items, benchmark=b_key, mode=mode, retriever=retriever)

    # Free GPU RAG encoder/reranker VRAM before initializing vLLM (essential on 24GB L4)
    if generate_fn is None and retriever is not None:
        if hasattr(retriever, "_dense_encoder"):
            retriever._dense_encoder = None
        if hasattr(retriever, "_cross_encoder"):
            retriever._cross_encoder = None
        retriever = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    generator = generate_fn or _make_vllm_generator(cfg, adapter_path=eff_adapter)

    metrics: dict[str, float] = {}
    predictions_by_bench: dict[str, list[dict[str, Any]]] = {}

    for bench in benchmarks:
        b_key = bench.lower()
        items = items_by_bench[b_key]
        prompts = prompts_by_bench[b_key]
        preds = generator(prompts, cfg.generation.max_tokens)

        if b_key == "ifeval":
            score, details = score_ifeval_benchmark(items, preds)
            metrics["ifeval_strict"] = round(score, 4)
        else:
            score, details = score_math_benchmark(
                items,
                preds,
                allow_hash_fallback=(b_key == "gsm8k" or mode == "base_4shot"),
            )
            metrics[f"{b_key}_pass1"] = round(score, 4)
        predictions_by_bench[b_key] = details

    payload: dict[str, Any] = {
        "run_name": run_name,
        "mode": mode,
        "model_name": cfg.model_name,
        "adapter_path": eff_adapter,
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "metrics": metrics,
        "counts": {k: len(v) for k, v in predictions_by_bench.items()},
        "predictions": predictions_by_bench,
    }

    local_dir = Path(results_dir)
    local_dir.mkdir(parents=True, exist_ok=True)
    local_file = local_dir / f"{run_name}.json"
    local_file.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    payload["local_result_path"] = str(local_file)

    target_drive = Path(drive_dir) if drive_dir is not None else Path(cfg.output_dir)
    if target_drive.parent.exists() or str(target_drive).startswith("/tmp"):
        target_drive.mkdir(parents=True, exist_ok=True)
        drive_file = target_drive / f"{run_name}.json"
        if drive_file.resolve() != local_file.resolve():
            shutil.copy2(local_file, drive_file)
        payload["drive_result_path"] = str(drive_file)

    return payload


def _synthetic_dry_run_data() -> dict[str, list[dict[str, Any]]]:
    return {
        "math500": [
            {"id": "m1", "problem": "Compute 1/4 + 1/4.", "ground_truth": r"\frac{1}{2}"},
            {"id": "m2", "problem": "Solve x^2 = 9 for x > 0.", "ground_truth": "3"},
        ],
        "gsm8k": [
            {"id": "g1", "problem": "Tom has 5 apples and buys 7 more. How many?", "ground_truth": "12"},
        ],
        "ifeval": [
            {
                "id": "i1",
                "prompt": "Reply with valid JSON and no commas.",
                "instruction_id_list": ["detectable_format:json_format", "punctuation:no_comma"],
                "kwargs": [{}, {}],
            }
        ],
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.eval.evaluate",
        description="Unified vLLM evaluation runner for MATH-500, GSM8K, and IFEval.",
    )
    parser.add_argument("--config", default="configs/eval.yaml")
    parser.add_argument("--rag_config", default="configs/rag.yaml")
    parser.add_argument("--run_name", required=True, help="Run name (saved to results/<run_name>.json).")
    parser.add_argument(
        "--mode",
        choices=["base_4shot", "reasoning", "reasoning_rag"],
        default="reasoning",
    )
    parser.add_argument("--adapter_path", default=None, help="Override LoRA adapter path.")
    parser.add_argument("--benchmarks", nargs="+", default=["math500", "gsm8k", "ifeval"])
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--results_dir", default="results")
    parser.add_argument("--drive_dir", default=None)
    parser.add_argument("--dry_run", action="store_true", help="CPU-only synthetic evaluation without vLLM.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args = _build_parser().parse_args(list(argv) if argv is not None else None)
    env = load_env()
    cfg = load_eval_config(args.config, env=env)

    retriever = None
    if args.mode == "reasoning_rag" and not args.dry_run:
        from src.rag.retriever import HybridRetriever

        rag_cfg = load_rag_config(args.rag_config, env=env)
        retriever = HybridRetriever.from_index_dir(rag_cfg.index_dir, rag_cfg)

    if args.dry_run:
        data = _synthetic_dry_run_data()

        def _fake_gen(prompts: Sequence[str], _max_tokens: int) -> list[str]:
            outs: list[str] = []
            for p in prompts:
                if "1/4 + 1/4" in p:
                    outs.append("<think>\n1/4 + 1/4 = 1/2.\n</think>\nОтвет: \\boxed{0.5}")
                elif "x^2 = 9" in p:
                    outs.append("<think>\nx = 3.\n</think>\nОтвет: \\boxed{3}")
                elif "apples" in p:
                    outs.append("<think>\n5 + 7 = 12.\n</think>\nОтвет: \\boxed{12}")
                else:
                    outs.append('<think>\nFormat as JSON.\n</think>\n{"ok": true}')
            return outs

        payload = run_evaluation(
            run_name=args.run_name,
            mode=args.mode,
            cfg=cfg,
            benchmarks=args.benchmarks,
            adapter_path=args.adapter_path,
            results_dir=args.results_dir,
            drive_dir=args.drive_dir,
            benchmark_data=data,
            generate_fn=_fake_gen,
        )
    else:
        payload = run_evaluation(
            run_name=args.run_name,
            mode=args.mode,
            cfg=cfg,
            benchmarks=args.benchmarks,
            adapter_path=args.adapter_path,
            results_dir=args.results_dir,
            drive_dir=args.drive_dir,
            max_samples=args.max_samples,
            retriever=retriever,
        )

    print(
        json.dumps(
            {
                "run_name": payload["run_name"],
                "mode": payload["mode"],
                "metrics": payload["metrics"],
                "local_result_path": payload.get("local_result_path"),
                "drive_result_path": payload.get("drive_result_path"),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
