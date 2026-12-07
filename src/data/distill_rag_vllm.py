"""Batched local-GPU vLLM RAG distillation with automatic resume from existing JSONL."""

from __future__ import annotations

import argparse
import json
import logging
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from src.data.distill_rag import (
    DistillationStats,
    DistillationTask,
    _check_theorem_citation,
    _load_jsonl_records,
    build_distillation_tasks,
    load_completed_ids,
)
from src.data.verifier import verify_trace
from src.utils.config import DataConfig, load_data_config, load_env
from src.utils.prompts import (
    THINK_CLOSE,
    THINK_OPEN,
    format_assistant_response,
    format_context_block,
    format_sft_example,
)

logger = logging.getLogger(__name__)

MODEL_LARGE_40GB = "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B"
MODEL_SMALL_24GB = "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"

GenerateBatchFn = Callable[[Sequence[list[dict[str, str]]]], list[str]]


def select_teacher_model(vram_gb: float, explicit_model: str | None = None) -> str:
    """Select teacher distillation model by available GPU VRAM (14B for A100/G4, 7B for L4 24GB)."""
    if explicit_model and explicit_model.strip():
        return explicit_model.strip()
    return MODEL_LARGE_40GB if vram_gb >= 36.0 else MODEL_SMALL_24GB


def detect_gpu_vram_gb() -> float:
    """Return total VRAM (GB) of CUDA device 0, or 0.0 if no CUDA device is available."""
    try:
        import torch

        if torch.cuda.is_available():
            return torch.cuda.get_device_properties(0).total_memory / (1024**3)
    except Exception:
        pass
    return 0.0


def build_vllm_distill_messages(task: DistillationTask) -> list[dict[str, str]]:
    """Build single-user DeepSeek-R1 prompt to cite or ignore `<context>` concisely."""
    context_block = format_context_block(task.context_docs)
    if task.mode == "relevant":
        mode_note = (
            f'The <context> contains a relevant theorem titled "{task.relevant_theorem_title}". '
            f'Inside your thinking, quote the exact theorem title "{task.relevant_theorem_title}" verbatim '
            "and apply it to solve the problem. Ignore any unrelated snippets."
        )
    else:
        mode_note = (
            "The snippets inside <context> are irrelevant noise. "
            "Inside your thinking, briefly state that the <context> snippets are irrelevant noise, "
            "ignore them completely, and solve the problem from first principles."
        )

    user_content = (
        f"{context_block}\n\n"
        f"Problem:\n{task.problem}\n\n"
        f"Reference answer (for self-check): {task.ground_truth}\n"
        f"Instructions: {mode_note} Write a concise numbered step-by-step derivation (under 500 words), "
        "close </think>, and end strictly with:\nAnswer: \\boxed{...}"
    )
    return [{"role": "user", "content": user_content}]


def build_vllm_think_prefill(task: DistillationTask) -> str:
    """Build `<think>` opening prefix so R1 immediately cites or rejects `<context>` concisely."""
    if task.mode == "relevant":
        title = task.relevant_theorem_title or "the relevant theorem"
        return f'The relevant theorem in <context> is "{title}". Let us apply it step by step:\n1. '
    return "The snippets in <context> are irrelevant noise, so I will ignore them and solve the problem step by step:\n1. "


def _normalize_r1_output(raw_text: str) -> str:
    """Normalize DeepSeek-R1 output when chat template pre-fills `<think>`."""
    text = raw_text.strip()
    if THINK_CLOSE in text and THINK_OPEN not in text:
        text = f"{THINK_OPEN}\n{text}"
    return text


def parse_and_verify_vllm_output_with_reason(
    raw_text: str,
    task: DistillationTask,
    data_cfg: DataConfig,
) -> tuple[dict[str, Any] | None, str | None]:
    """Verify vLLM-generated reasoning trace and return `(record, rejection_reason)`."""
    normalized = _normalize_r1_output(raw_text)
    report = verify_trace(
        normalized,
        task.ground_truth,
        require_answer_prefix=False,
        filtering_cfg=data_cfg.filtering,
    )
    if not report.passed:
        reason = report.rejection_reason or "verify_failed"
        logger.debug("Rejected vLLM %s: %s", task.example_id, reason)
        return None, reason.split(":", 1)[0]

    think_text = report.structure.think_content or ""
    if task.mode == "relevant" and not _check_theorem_citation(think_text, task.relevant_theorem_title):
        logger.debug("Rejected vLLM %s: missing theorem citation", task.example_id)
        return None, "missing_theorem_citation"

    final_ans = report.extracted_answer or task.ground_truth
    sft_messages = format_sft_example(
        problem=task.problem,
        thinking=think_text,
        final_answer=final_ans,
        context=task.context_docs,
    )
    # Keep assistant message canonical even if raw lacked Ответ: prefix
    sft_messages[-1]["content"] = format_assistant_response(think_text, final_ans)

    return {
        "example_id": task.example_id,
        "mode": task.mode,
        "problem": task.problem,
        "ground_truth": task.ground_truth,
        "predicted_answer": final_ans,
        "relevant_theorem_title": task.relevant_theorem_title,
        "cited_theorem_title": task.relevant_theorem_title if task.mode == "relevant" else None,
        "used_context": task.mode == "relevant",
        "context_docs": task.context_docs,
        "messages": sft_messages,
        "verification_method": report.math_outcome.method if report.math_outcome else None,
        "teacher_backend": "vllm",
    }, None


def parse_and_verify_vllm_output(
    raw_text: str,
    task: DistillationTask,
    data_cfg: DataConfig,
) -> dict[str, Any] | None:
    """Verify vLLM-generated reasoning trace and convert into canonical RAG SFT JSONL record."""
    record, _ = parse_and_verify_vllm_output_with_reason(raw_text, task, data_cfg)
    return record


def _make_vllm_batch_generator(
    model_name: str,
    *,
    dtype: str = "bfloat16",
    tensor_parallel_size: int = 1,
    attention_backend: str = "",
    use_v1: bool = False,
    gpu_memory_utilization: float = 0.90,
    max_model_len: int = 6144,
    max_tokens: int = 2560,
    temperature: float = 0.4,
    top_p: float = 0.95,
    hf_token: str | None = None,
) -> Callable[..., list[str]]:
    """Lazily initialize vLLM engine for batched teacher generation on GPU."""
    import os

    if attention_backend:
        os.environ.setdefault("VLLM_ATTENTION_BACKEND", attention_backend)
    if not use_v1:
        os.environ.setdefault("VLLM_USE_V1", "0")
    if hf_token:
        os.environ.setdefault("HF_TOKEN", hf_token)

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    llm = LLM(
        model=model_name,
        dtype=dtype,
        tensor_parallel_size=tensor_parallel_size,
        gpu_memory_utilization=gpu_memory_utilization,
        max_model_len=max_model_len,
    )
    sampling_params = SamplingParams(
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        n=1,
    )

    def _generate(
        batch_messages: Sequence[list[dict[str, str]]],
        prefills: Sequence[str] | None = None,
    ) -> list[str]:
        rendered = [
            tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            for msgs in batch_messages
        ]
        if prefills is not None:
            prompts = [f"{p}{pf}" for p, pf in zip(rendered, prefills, strict=True)]
            outputs = llm.generate(prompts, sampling_params)
            return [f"{pf}{out.outputs[0].text}" for pf, out in zip(prefills, outputs, strict=True)]
        outputs = llm.generate(rendered, sampling_params)
        return [out.outputs[0].text for out in outputs]

    return _generate


def run_vllm_distillation(
    tasks: Sequence[DistillationTask],
    output_path: str | Path,
    *,
    data_cfg: DataConfig,
    model_name: str | None = None,
    target_count: int = 2500,
    batch_size: int = 128,
    max_model_len: int = 6144,
    max_tokens: int = 2560,
    temperature: float = 0.4,
    dtype: str = "bfloat16",
    tensor_parallel_size: int = 1,
    attention_backend: str = "",
    use_v1: bool = False,
    gpu_memory_utilization: float = 0.90,
    resume: bool = True,
    hf_token: str | None = None,
    generate_batch_fn: GenerateBatchFn | None = None,
) -> DistillationStats:
    """Run batched vLLM RAG distillation resuming from `output_path` until `target_count` is met."""
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    completed_ids = load_completed_ids(out_file) if resume else set()
    pending = [t for t in tasks if t.example_id not in completed_ids]

    stats = DistillationStats(
        requested=len(tasks),
        resumed_skipped=len(tasks) - len(pending),
        output_path=str(out_file),
    )
    if not pending or len(completed_ids) >= target_count:
        return stats

    use_prefills = False
    if generate_batch_fn is None:
        vram = detect_gpu_vram_gb()
        chosen_model = select_teacher_model(vram, explicit_model=model_name)
        logger.info("Using vLLM teacher %s (detected VRAM=%.1f GB)", chosen_model, vram)
        gen_fn = _make_vllm_batch_generator(
            chosen_model,
            dtype=dtype,
            tensor_parallel_size=tensor_parallel_size,
            attention_backend=attention_backend,
            use_v1=use_v1,
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_model_len,
            max_tokens=max_tokens,
            temperature=temperature,
            hf_token=hf_token,
        )
        use_prefills = True
    else:
        gen_fn = generate_batch_fn

    file_mode = "a" if resume and out_file.exists() else "w"
    with out_file.open(file_mode, encoding="utf-8") as fh:
        for batch_idx, start in enumerate(range(0, len(pending), batch_size), start=1):
            if len(completed_ids) + stats.succeeded >= target_count:
                break
            batch_tasks = pending[start : start + batch_size]
            batch_messages = [build_vllm_distill_messages(t) for t in batch_tasks]
            stats.attempted += len(batch_tasks)

            if use_prefills:
                prefills = [build_vllm_think_prefill(t) for t in batch_tasks]
                outputs = gen_fn(batch_messages, prefills=prefills)
            else:
                outputs = gen_fn(batch_messages)
            batch_rel = 0
            batch_noisy = 0
            batch_rej: Counter[str] = Counter()
            for task, raw_text in zip(batch_tasks, outputs, strict=True):
                if len(completed_ids) + stats.succeeded >= target_count:
                    break
                record, reason = parse_and_verify_vllm_output_with_reason(raw_text, task, data_cfg)
                if record is None:
                    stats.rejected_verification += 1
                    batch_rej[reason or "unknown"] += 1
                    continue

                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                fh.flush()
                stats.succeeded += 1
                if task.mode == "relevant":
                    stats.relevant_succeeded += 1
                    batch_rel += 1
                else:
                    stats.noisy_succeeded += 1
                    batch_noisy += 1

            total_now = len(completed_ids) + stats.succeeded
            logger.info(
                "Batch %d: +%d verified (rel=%d, noisy=%d), rejected=%d %s, total=%d/%d",
                batch_idx,
                batch_rel + batch_noisy,
                batch_rel,
                batch_noisy,
                sum(batch_rej.values()),
                dict(batch_rej),
                total_now,
                target_count,
            )

    return stats


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.data.distill_rag_vllm",
        description="Batched vLLM RAG trace distillation on Colab GPU with JSONL resume.",
    )
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--input-file", default=None)
    parser.add_argument("--corpus-file", default=None)
    parser.add_argument("--output-file", default=None)
    parser.add_argument("--model", default=None, help="Explicit HF model override.")
    parser.add_argument("--limit", type=int, default=4400, help="Max candidate tasks to consider.")
    parser.add_argument("--target-count", type=int, default=2500, help="Target total verified rows.")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-model-len", type=int, default=6144)
    parser.add_argument("--max-tokens", type=int, default=2560)
    parser.add_argument("--temperature", type=float, default=0.4)
    parser.add_argument("--dtype", default="bfloat16", help="vLLM dtype (use `half` on V100 sm_70, `bfloat16` on L4/A100).")
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--attention-backend", default="")
    parser.add_argument("--use-v1", action="store_true", help="Keep vLLM V1 engine enabled.")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="CPU-only check without vLLM.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args = _build_parser().parse_args(list(argv) if argv is not None else None)
    env = load_env()
    data_cfg = load_data_config(args.config, env=env)

    problems = _load_jsonl_records(args.input_file) if args.input_file else None
    corpus = _load_jsonl_records(args.corpus_file) if args.corpus_file else None
    output_path = args.output_file or data_cfg.rag_distillation.output_file

    tasks = build_distillation_tasks(
        problems=problems,
        corpus=corpus,
        num_examples=args.limit,
        distractor_ratio=data_cfg.rag_distillation.distractor_ratio,
        max_context_docs=data_cfg.rag_distillation.max_context_docs,
        seed=data_cfg.seed,
    )

    if args.dry_run:
        completed = load_completed_ids(output_path) if not args.no_resume else set()
        print(
            json.dumps(
                {
                    "mode": "dry_run",
                    "tasks_built": len(tasks),
                    "already_completed": len(completed),
                    "target_count": args.target_count,
                    "model_a100_40gb": select_teacher_model(40.0, explicit_model=args.model),
                    "model_l4_24gb": select_teacher_model(24.0, explicit_model=args.model),
                },
                indent=2,
            )
        )
        return 0

    stats = run_vllm_distillation(
        tasks,
        output_path,
        data_cfg=data_cfg,
        model_name=args.model,
        target_count=args.target_count,
        batch_size=args.batch_size,
        max_model_len=args.max_model_len,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        dtype=args.dtype,
        tensor_parallel_size=args.tensor_parallel_size,
        attention_backend=args.attention_backend,
        use_v1=args.use_v1,
        gpu_memory_utilization=args.gpu_memory_utilization,
        resume=not args.no_resume,
        hf_token=env.hf_token,
    )
    print(
        json.dumps(
            {
                "requested": stats.requested,
                "resumed_skipped": stats.resumed_skipped,
                "attempted": stats.attempted,
                "succeeded": stats.succeeded,
                "relevant_succeeded": stats.relevant_succeeded,
                "noisy_succeeded": stats.noisy_succeeded,
                "rejected_verification": stats.rejected_verification,
                "output_path": stats.output_path,
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
