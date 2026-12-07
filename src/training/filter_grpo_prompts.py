"""Filter GRPO prompts by SFT Stage 2 pass-rate `[0.2, 0.8]` via vLLM rollouts (`k=8`)."""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from src.data.verifier import detect_repetition_loop, extract_last_boxed, verify_math_equivalence
from src.utils.config import GRPOConfig, load_env, load_grpo_config
from src.utils.prompts import build_reasoning_messages

logger = logging.getLogger(__name__)


def score_prompt_completions(ground_truth: str, completions: Sequence[str]) -> tuple[int, float]:
    """Count passing completions (correct `\\boxed{...}` without repetition loops) and return `(count, rate)`."""
    if not completions:
        return 0, 0.0
    passed = 0
    for text in completions:
        pred = extract_last_boxed(text)
        if pred is None:
            continue
        if detect_repetition_loop(text).has_loop:
            continue
        if verify_math_equivalence(pred, ground_truth).is_equivalent:
            passed += 1
    return passed, passed / len(completions)


def filter_prompts_by_pass_rate(
    items: Sequence[dict[str, Any]],
    completions_per_item: Sequence[Sequence[str]],
    *,
    min_pass_rate: float = 0.2,
    max_pass_rate: float = 0.8,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Keep only prompts whose pass-rate falls inside `[min_pass_rate, max_pass_rate]`."""
    if len(items) != len(completions_per_item):
        raise ValueError("`items` and `completions_per_item` must have the same length")

    kept: list[dict[str, Any]] = []
    dropped_too_hard = 0
    dropped_too_easy = 0

    for item, completions in zip(items, completions_per_item, strict=True):
        gt = str(item.get("ground_truth") or item.get("answer") or "").strip()
        pass_count, pass_rate = score_prompt_completions(gt, completions)

        if pass_rate < min_pass_rate:
            dropped_too_hard += 1
            continue
        if pass_rate > max_pass_rate:
            dropped_too_easy += 1
            continue

        annotated = dict(item)
        annotated["pass_count"] = pass_count
        annotated["num_samples"] = len(completions)
        annotated["pass_rate"] = round(pass_rate, 4)
        kept.append(annotated)

    stats = {
        "total": len(items),
        "kept": len(kept),
        "dropped_too_hard": dropped_too_hard,
        "dropped_too_easy": dropped_too_easy,
        "min_pass_rate": min_pass_rate,
        "max_pass_rate": max_pass_rate,
    }
    return kept, stats


def _load_prompt_items(path: str | Path) -> list[dict[str, Any]]:
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"GRPO input prompt file not found: {file_path}")
    items: list[dict[str, Any]] = []
    with file_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                items.append(json.loads(stripped))
    return items


def _save_prompt_items(items: Sequence[dict[str, Any]], path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for row in items:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return out


def generate_completions_vllm(
    items: Sequence[dict[str, Any]],
    cfg: GRPOConfig,
    *,
    adapter_path: str | None = None,
    k: int = 8,
) -> list[list[str]]:
    """Run batched vLLM sampling (`k=8` completions per prompt) on GPU."""
    # Lazy GPU import so CPU tests/dry_run never require vllm
    import os

    if cfg.vllm.attention_backend:
        os.environ.setdefault("VLLM_ATTENTION_BACKEND", cfg.vllm.attention_backend)
    if not cfg.vllm.use_v1:
        os.environ.setdefault("VLLM_USE_V1", "0")

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    resolved_adapter = adapter_path or cfg.init_adapter_path
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)

    formatted_prompts: list[str] = []
    for item in items:
        if isinstance(item.get("prompt"), list):
            msgs = item["prompt"]
        else:
            problem = str(item.get("problem") or item.get("question") or item.get("prompt") or "")
            msgs = build_reasoning_messages(problem)
        formatted_prompts.append(
            tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        )

    llm = LLM(
        model=cfg.model_name,
        dtype="bfloat16" if cfg.bf16 else cfg.vllm.dtype,
        enable_lora=bool(resolved_adapter),
        max_lora_rank=cfg.vllm.max_lora_rank,
        gpu_memory_utilization=0.85,
        max_model_len=cfg.training.max_prompt_length + cfg.prompt_filter.max_tokens,
    )
    sampling_params = SamplingParams(
        n=k,
        temperature=cfg.prompt_filter.temperature,
        top_p=cfg.prompt_filter.top_p,
        max_tokens=cfg.prompt_filter.max_tokens,
    )
    lora_req = (
        LoRARequest("sft_stage2", 1, str(resolved_adapter)) if resolved_adapter else None
    )
    outputs = llm.generate(formatted_prompts, sampling_params, lora_request=lora_req)
    return [[cand.text for cand in req_out.outputs] for req_out in outputs]


def run_prompt_filtering(
    cfg: GRPOConfig,
    *,
    input_path: str | Path,
    output_path: str | Path | None = None,
    adapter_path: str | None = None,
    k: int | None = None,
    min_pass_rate: float | None = None,
    max_pass_rate: float | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Filter prompts using vLLM (`k=8`) or synthetic dry-run rollouts."""
    eff_k = k or cfg.prompt_filter.num_samples
    eff_min = min_pass_rate if min_pass_rate is not None else cfg.prompt_filter.min_pass_rate
    eff_max = max_pass_rate if max_pass_rate is not None else cfg.prompt_filter.max_pass_rate
    target_out = output_path or cfg.prompt_filter.output_path

    if dry_run:
        items = [
            {"id": "p_easy", "problem": "1+1=?", "ground_truth": "2"},
            {"id": "p_mid", "problem": "x^2-5x+6=0?", "ground_truth": "5"},
            {"id": "p_hard", "problem": "Hard IMO problem", "ground_truth": "99"},
        ]
        good = "<think>\nStep by step.\n</think>\nОтвет: \\boxed{5}"
        bad = "<think>\nStep by step.\n</think>\nОтвет: \\boxed{0}"
        completions = [
            ["<think>\n1+1=2\n</think>\nОтвет: \\boxed{2}"] * eff_k,  # 1.0 -> drop
            [good] * (eff_k // 2) + [bad] * (eff_k - eff_k // 2),  # 0.5 -> keep
            [bad] * eff_k,  # 0.0 -> drop
        ]
        kept, stats = filter_prompts_by_pass_rate(
            items, completions, min_pass_rate=eff_min, max_pass_rate=eff_max
        )
        return {"mode": "dry_run", "stats": stats, "kept_ids": [x["id"] for x in kept]}

    items = _load_prompt_items(input_path)
    completions = generate_completions_vllm(items, cfg, adapter_path=adapter_path, k=eff_k)
    kept, stats = filter_prompts_by_pass_rate(
        items, completions, min_pass_rate=eff_min, max_pass_rate=eff_max
    )
    saved_path = _save_prompt_items(kept, target_out)
    stats["output_path"] = str(saved_path)
    return {"mode": "vllm", "stats": stats}


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.training.filter_grpo_prompts",
        description="Filter GRPO prompts by pass-rate [0.2, 0.8] using vLLM k=8 rollouts.",
    )
    parser.add_argument("--config", default="configs/grpo.yaml")
    parser.add_argument("--input_path", default=None, help="Raw GRPO prompts JSONL path.")
    parser.add_argument("--output_path", default=None, help="Filtered prompts JSONL output path.")
    parser.add_argument("--adapter_path", default=None, help="Override SFT Stage 2 LoRA adapter path.")
    parser.add_argument("--k", type=int, default=None, help="Rollouts per prompt (default: 8).")
    parser.add_argument("--min_pass_rate", type=float, default=None)
    parser.add_argument("--max_pass_rate", type=float, default=None)
    parser.add_argument("--dry_run", action="store_true", help="CPU-only synthetic check without vLLM.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args = _build_parser().parse_args(list(argv) if argv is not None else None)
    env = load_env()
    cfg = load_grpo_config(args.config, env=env)
    in_path = args.input_path or f"{env.gdrive_root}/data/processed/grpo_raw_prompts.jsonl"

    result = run_prompt_filtering(
        cfg,
        input_path=in_path,
        output_path=args.output_path,
        adapter_path=args.adapter_path,
        k=args.k,
        min_pass_rate=args.min_pass_rate,
        max_pass_rate=args.max_pass_rate,
        dry_run=args.dry_run,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
