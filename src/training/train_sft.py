"""Multi-Stage SFT trainer (Stage 1 Cold-Start & Stage 2 RAG Adaptation) for Qwen2.5-7B on A100 40GB.

All GPU/training imports (`unsloth`, `torch`, `trl`, `wandb`, `datasets`) are deferred inside
`run_sft_training()` so `--dry_run` and CPU unit tests execute cleanly on macOS without GPU packages.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
from collections.abc import Sequence
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

from src.utils.config import EnvSettings, SFTConfig, load_env, load_sft_config
from src.utils.prompts import CONTEXT_OPEN, format_sft_example

logger = logging.getLogger(__name__)

IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
ASSISTANT_HEADER = f"{IM_START}assistant\n"


@dataclass
class PreparedSFTDataset:
    """Prepared train/val ChatML prompt-completion records with replay buffer diagnostics."""

    train_records: list[dict[str, Any]]
    val_records: list[dict[str, Any]]
    math_count: int
    rag_count: int
    replay_count: int
    requested_replay_ratio: float
    actual_replay_ratio: float
    used_synthetic_fallback: bool = False


def format_chatml_prompt_completion(messages: Sequence[dict[str, str]]) -> dict[str, str]:
    """Convert `[system?, user, ..., assistant]` chat messages into ChatML prompt/completion fields.

    Produces:
    - `prompt`: all turns before the final assistant response, ending with `<|im_start|>assistant\\n`
    - `completion`: `{assistant_content}<|im_end|>\\n`
    - `text`: `prompt + completion`

    This layout ensures TRL `SFTConfig(packing=False, completion_only_loss=True)` computes loss
    strictly on the assistant completion (never on system prompt, `<context>...</context>`, or user turn).
    """
    if len(messages) < 2:
        raise ValueError("SFT example must contain at least a user turn and an assistant turn")

    last = messages[-1]
    if last.get("role") != "assistant" or not str(last.get("content", "")).strip():
        raise ValueError("Final message must be a non-empty `assistant` turn")

    prior = messages[:-1]
    if not any(m.get("role") == "user" and str(m.get("content", "")).strip() for m in prior):
        raise ValueError("SFT example must contain at least one non-empty `user` turn")

    prompt_parts: list[str] = []
    for msg in prior:
        role = str(msg["role"]).strip()
        content = str(msg["content"]).strip()
        prompt_parts.append(f"{IM_START}{role}\n{content}{IM_END}\n")
    prompt_parts.append(ASSISTANT_HEADER)

    prompt = "".join(prompt_parts)
    completion = f"{str(last['content']).strip()}{IM_END}\n"
    return {
        "prompt": prompt,
        "completion": completion,
        "text": prompt + completion,
    }


def _load_records_file(path: str | Path) -> list[dict[str, Any]]:
    """Load dataset rows from JSONL (or Parquet if `pyarrow` is available)."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {file_path}")

    if file_path.suffix.lower() == ".parquet":
        import pyarrow.parquet as pq

        rows = pq.read_table(file_path).to_pylist()
        for row in rows:
            if isinstance(row.get("messages"), str):
                row["messages"] = json.loads(row["messages"])
        return rows

    records: list[dict[str, Any]] = []
    with file_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                records.append(json.loads(stripped))
    return records


def _extract_messages(row: dict[str, Any]) -> list[dict[str, str]]:
    """Extract normalized chat messages from a dataset row."""
    raw_msgs = row.get("messages")
    if isinstance(raw_msgs, str):
        raw_msgs = json.loads(raw_msgs)
    if isinstance(raw_msgs, list) and len(raw_msgs) >= 2:
        return [
            {"role": str(m["role"]), "content": str(m["content"])}
            for m in raw_msgs
            if isinstance(m, dict) and m.get("role") and m.get("content") is not None
        ]
    raise ValueError("Dataset row is missing valid `messages` list")


def _row_has_rag_context(messages: Sequence[dict[str, str]]) -> bool:
    return any(CONTEXT_OPEN in m.get("content", "") for m in messages if m.get("role") == "user")


def _build_synthetic_dry_run_rows(stage: int, *, seed: int = 42) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Generate small deterministic synthetic train/val rows for local CPU `--dry_run`."""
    _ = seed
    math_rows: list[dict[str, Any]] = []
    for i in range(17):
        if stage == 2:
            context = [
                {
                    "title": "Теорема Пифагора" if i % 2 == 0 else "Теорема Виета",
                    "text": "a^2 + b^2 = c^2" if i % 2 == 0 else "x_1 + x_2 = -p, x_1 * x_2 = q",
                    "source": "synthetic_corpus",
                }
            ]
            problem = (
                f"Найдите гипотенузу прямоугольного треугольника с катетами 3 и 4 (вариант {i})."
                if i % 2 == 0
                else f"Найдите сумму корней уравнения x^2 - {i + 5}x + 6 = 0."
            )
            thinking = (
                "Применяем теорему Пифагора из контекста: c = sqrt(3^2 + 4^2) = 5."
                if i % 2 == 0
                else f"По теореме Виета из контекста сумма корней равна {i + 5}."
            )
            answer = "5" if i % 2 == 0 else str(i + 5)
            msgs = format_sft_example(problem, thinking, answer, context=context)
        else:
            problem = f"Решите линейное уравнение 2x + {i} = {2 * (i + 3) + i}."
            thinking = f"Переносим {i} в правую часть: 2x = {2 * (i + 3)}, откуда x = {i + 3}."
            answer = str(i + 3)
            msgs = format_sft_example(problem, thinking, answer)

        math_rows.append(
            {
                "sample_id": f"synth_stage{stage}_math_{i:03d}",
                "source": "synthetic_rag" if stage == 2 else "synthetic_math",
                "is_replay": False,
                "messages": msgs,
            }
        )

    replay_rows: list[dict[str, Any]] = [
        {
            "sample_id": f"synth_tulu3_{i:03d}",
            "source": "tulu3_sft_replay",
            "is_replay": True,
            "messages": [
                {"role": "user", "content": f"Summarize key principles of clean software design (item {i})."},
                {"role": "assistant", "content": f"Clean design emphasizes modularity, clarity, and testability (item {i})."},
            ],
        }
        for i in range(6)
    ]

    train_rows = [*math_rows, *replay_rows]
    val_rows = math_rows[:2]
    return train_rows, val_rows


def _resolve_stage_dataset_path(cfg: SFTConfig, replay_ratio: float, explicit_path: str | None) -> Path:
    if explicit_path:
        return Path(explicit_path)
    default_path = Path(cfg.dataset_path)
    if replay_ratio == 0.0:
        no_replay_candidate = default_path.with_name(
            default_path.name.replace("_train", "_no_replay_train")
        )
        if no_replay_candidate.exists():
            return no_replay_candidate
    return default_path


def _format_row_for_sft(row: dict[str, Any]) -> dict[str, Any]:
    messages = _extract_messages(row)
    formatted = format_chatml_prompt_completion(messages)
    return {
        "sample_id": str(row.get("sample_id") or row.get("example_id") or row.get("id") or ""),
        "source": str(row.get("source") or "unknown"),
        "is_replay": bool(row.get("is_replay", False)),
        "has_rag_context": _row_has_rag_context(messages),
        "prompt": formatted["prompt"],
        "completion": formatted["completion"],
        "text": formatted["text"],
    }


def build_sft_dataset_records(
    cfg: SFTConfig,
    *,
    stage: int,
    replay_ratio: float = 0.15,
    dataset_path: str | None = None,
    val_dataset_path: str | None = None,
    rag_dataset_path: str | None = None,
    replay_path: str | None = None,
    allow_synthetic_fallback: bool = False,
) -> PreparedSFTDataset:
    """Load, mix replay buffer to target `replay_ratio`, and format records as ChatML prompt/completion."""
    if not (0.0 <= replay_ratio < 1.0):
        raise ValueError(f"replay_ratio must be in [0.0, 1.0), got {replay_ratio}")

    resolved_train = _resolve_stage_dataset_path(cfg, replay_ratio, dataset_path)
    resolved_val = Path(val_dataset_path) if val_dataset_path else (
        Path(cfg.val_dataset_path) if cfg.val_dataset_path else None
    )
    resolved_rag = Path(rag_dataset_path) if rag_dataset_path else (
        Path(cfg.rag_dataset_path) if (stage == 2 and cfg.rag_dataset_path) else None
    )

    used_synthetic = False
    if resolved_train.exists():
        raw_train = _load_records_file(resolved_train)
        raw_val = _load_records_file(resolved_val) if (resolved_val and resolved_val.exists()) else []
    elif allow_synthetic_fallback:
        logger.info(
            "Dataset %s not found locally; using synthetic fallback for --dry_run.",
            resolved_train,
        )
        raw_train, raw_val = _build_synthetic_dry_run_rows(stage, seed=cfg.training.seed)
        used_synthetic = True
    else:
        raise FileNotFoundError(
            f"Training dataset not found: {resolved_train}. Run Stage 1 data pipeline first or pass --dataset_path."
        )

    if stage == 2 and resolved_rag is not None and resolved_rag.exists():
        rag_rows = _load_records_file(resolved_rag)
        for r in rag_rows:
            r.setdefault("is_replay", False)
            r.setdefault("source", "rag_distilled")
        raw_train.extend(rag_rows)

    math_pool = [r for r in raw_train if not bool(r.get("is_replay", False))]
    replay_pool = [r for r in raw_train if bool(r.get("is_replay", False))]

    if replay_path:
        extra_replay = _load_records_file(replay_path)
        for r in extra_replay:
            r["is_replay"] = True
        replay_pool.extend(extra_replay)

    rng = random.Random(cfg.training.seed)
    rng.shuffle(math_pool)
    rng.shuffle(replay_pool)

    if replay_ratio == 0.0:
        selected_replay: list[dict[str, Any]] = []
    elif math_pool and replay_pool:
        desired_replay = round(len(math_pool) * replay_ratio / (1.0 - replay_ratio))
        n_replay = min(len(replay_pool), max(1, desired_replay))
        selected_replay = replay_pool[:n_replay]
    else:
        selected_replay = []

    combined_train = [*math_pool, *selected_replay]
    rng.shuffle(combined_train)

    formatted_train = [_format_row_for_sft(r) for r in combined_train]
    formatted_val = [_format_row_for_sft(r) for r in raw_val]

    total = len(formatted_train)
    replay_count = sum(1 for r in formatted_train if r["is_replay"])
    math_count = total - replay_count
    rag_count = sum(1 for r in formatted_train if r["has_rag_context"])
    actual_ratio = (replay_count / total) if total > 0 else 0.0

    return PreparedSFTDataset(
        train_records=formatted_train,
        val_records=formatted_val,
        math_count=math_count,
        rag_count=rag_count,
        replay_count=replay_count,
        requested_replay_ratio=replay_ratio,
        actual_replay_ratio=actual_ratio,
        used_synthetic_fallback=used_synthetic,
    )


def build_wandb_run_config(
    cfg: SFTConfig,
    *,
    stage: int,
    replay_ratio: float,
) -> dict[str, Any]:
    """Build W&B run metadata with stage and replay_ratio tags."""
    ratio_tag = f"replay_{replay_ratio:.2f}"
    stage_tag = f"stage{stage}"
    tags = list(dict.fromkeys([*cfg.wandb.tags, stage_tag, ratio_tag]))
    run_name = cfg.wandb.run_name
    if replay_ratio == 0.0 and "no-replay" not in run_name:
        run_name = f"{run_name}-no-replay"
    return {
        "enabled": cfg.wandb.enabled,
        "project": cfg.wandb.project,
        "run_name": run_name,
        "tags": tags,
        "config": {
            "stage": stage,
            "model_name": cfg.model_name,
            "init_adapter_path": cfg.init_adapter_path,
            "max_seq_length": cfg.max_seq_length,
            "packing": cfg.packing,
            "completion_only_loss": cfg.completion_only_loss,
            "lora_r": cfg.lora.r,
            "lora_alpha": cfg.lora.alpha,
            "target_modules": cfg.lora.target_modules,
            "learning_rate": cfg.training.learning_rate,
            "lr_scheduler_type": cfg.training.lr_scheduler_type,
            "replay_ratio": replay_ratio,
        },
    }


def resolve_checkpoint_resume(output_dir: str | Path, resume_arg: str | None) -> str | bool | None:
    """Resolve `--resume_from_checkpoint` flag into TRL-compatible `bool | str | None`."""
    if resume_arg is None:
        return None
    if resume_arg == "auto":
        out = Path(output_dir)
        ckpts = sorted(out.glob("checkpoint-*")) if out.exists() else []
        return True if ckpts else None
    return resume_arg


def filter_trl_config_kwargs(config_cls: type[Any], kwargs: dict[str, Any]) -> dict[str, Any]:
    """Adapt `SFTConfig`/`GRPOConfig` kwargs across TRL versions (e.g. `warmup_ratio` -> `warmup_steps`)."""
    valid_fields = {f.name for f in fields(config_cls)}
    adapted = dict(kwargs)
    if "warmup_ratio" in adapted and "warmup_ratio" not in valid_fields:
        ratio = adapted.pop("warmup_ratio")
        if "warmup_steps" in valid_fields and "warmup_steps" not in adapted:
            adapted["warmup_steps"] = ratio
    return {k: v for k, v in adapted.items() if k in valid_fields}


def run_dry_run(
    cfg: SFTConfig,
    *,
    stage: int,
    replay_ratio: float,
    dataset_path: str | None = None,
    val_dataset_path: str | None = None,
    rag_dataset_path: str | None = None,
    replay_path: str | None = None,
    num_preview: int = 2,
) -> PreparedSFTDataset:
    """Execute CPU-only validation: build dataset, verify replay proportion, print 2 formatted examples."""
    prepared = build_sft_dataset_records(
        cfg,
        stage=stage,
        replay_ratio=replay_ratio,
        dataset_path=dataset_path,
        val_dataset_path=val_dataset_path,
        rag_dataset_path=rag_dataset_path,
        replay_path=replay_path,
        allow_synthetic_fallback=True,
    )
    wandb_meta = build_wandb_run_config(cfg, stage=stage, replay_ratio=replay_ratio)

    summary = {
        "mode": "dry_run",
        "stage": stage,
        "model_name": cfg.model_name,
        "init_adapter_path": cfg.init_adapter_path,
        "learning_rate": cfg.training.learning_rate,
        "lr_scheduler_type": cfg.training.lr_scheduler_type,
        "packing": cfg.packing,
        "completion_only_loss": cfg.completion_only_loss,
        "lora": {"r": cfg.lora.r, "alpha": cfg.lora.alpha, "target_modules": cfg.lora.target_modules},
        "output_dir": cfg.output_dir,
        "train_total": len(prepared.train_records),
        "val_total": len(prepared.val_records),
        "math_count": prepared.math_count,
        "rag_count": prepared.rag_count,
        "replay_count": prepared.replay_count,
        "requested_replay_ratio": prepared.requested_replay_ratio,
        "actual_replay_ratio": round(prepared.actual_replay_ratio, 4),
        "used_synthetic_fallback": prepared.used_synthetic_fallback,
        "wandb": {"project": wandb_meta["project"], "run_name": wandb_meta["run_name"], "tags": wandb_meta["tags"]},
    }
    print("=== SFT DRY RUN SUMMARY ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    print(f"\n=== FORMATTED EXAMPLES (first {min(num_preview, len(prepared.train_records))}) ===")
    for idx, rec in enumerate(prepared.train_records[:num_preview], start=1):
        print(f"\n--- Example {idx} (source={rec['source']}, is_replay={rec['is_replay']}, rag={rec['has_rag_context']}) ---")
        print("[PROMPT]")
        print(rec["prompt"])
        print("[COMPLETION]")
        print(rec["completion"])

    return prepared


def run_sft_training(
    cfg: SFTConfig,
    *,
    env: EnvSettings,
    stage: int,
    replay_ratio: float = 0.15,
    resume_from_checkpoint: str | None = None,
    dataset_path: str | None = None,
    val_dataset_path: str | None = None,
    rag_dataset_path: str | None = None,
    replay_path: str | None = None,
) -> Path:
    """Run Unsloth + TRL Multi-Stage SFT on Google Colab A100 40GB."""
    # Lazy GPU imports so local macOS CPU dev/tests never import unsloth/torch/trl
    import torch
    import wandb
    from datasets import Dataset
    from trl import SFTConfig as TRLSFTConfig
    from trl import SFTTrainer
    from unsloth import FastLanguageModel

    prepared = build_sft_dataset_records(
        cfg,
        stage=stage,
        replay_ratio=replay_ratio,
        dataset_path=dataset_path,
        val_dataset_path=val_dataset_path,
        rag_dataset_path=rag_dataset_path,
        replay_path=replay_path,
        allow_synthetic_fallback=False,
    )

    if env.hf_token:
        os.environ.setdefault("HF_TOKEN", env.hf_token)

    if cfg.attn_implementation != "flash_attention_2":
        os.environ.setdefault("UNSLOTH_DISABLE_FLASH_ATTN", "1")

    dtype = torch.bfloat16 if cfg.bf16 else torch.float16
    if stage == 2 and cfg.init_adapter_path:
        adapter_dir = Path(cfg.init_adapter_path)
        if not adapter_dir.exists():
            raise FileNotFoundError(
                f"Stage 2 requires Stage 1 LoRA checkpoint at {adapter_dir}, but path does not exist."
            )
        logger.info("Loading Stage 1 LoRA adapter from %s for Stage 2 adaptation", adapter_dir)
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=str(adapter_dir),
            max_seq_length=cfg.max_seq_length,
            dtype=dtype,
            load_in_4bit=cfg.load_in_4bit,
            attn_implementation=cfg.attn_implementation,
            token=env.hf_token,
        )
        FastLanguageModel.for_training(model)
    else:
        logger.info("Loading base model %s for Stage %d SFT", cfg.model_name, stage)
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=cfg.model_name,
            max_seq_length=cfg.max_seq_length,
            dtype=dtype,
            load_in_4bit=cfg.load_in_4bit,
            attn_implementation=cfg.attn_implementation,
            token=env.hf_token,
        )
        model = FastLanguageModel.get_peft_model(
            model,
            r=cfg.lora.r,
            lora_alpha=cfg.lora.alpha,
            lora_dropout=cfg.lora.dropout,
            bias=cfg.lora.bias,
            target_modules=list(cfg.lora.target_modules),
            use_gradient_checkpointing=cfg.training.gradient_checkpointing,
            use_rslora=cfg.lora.use_rslora,
            random_state=cfg.training.seed,
        )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_ds = Dataset.from_list(
        [{"prompt": r["prompt"], "completion": r["completion"]} for r in prepared.train_records]
    )
    eval_ds = (
        Dataset.from_list(
            [{"prompt": r["prompt"], "completion": r["completion"]} for r in prepared.val_records]
        )
        if prepared.val_records
        else None
    )

    wandb_meta = build_wandb_run_config(cfg, stage=stage, replay_ratio=replay_ratio)
    report_to = "none"
    if wandb_meta["enabled"]:
        if env.wandb_api_key:
            os.environ["WANDB_API_KEY"] = env.wandb_api_key
        wandb.init(
            project=wandb_meta["project"],
            name=wandb_meta["run_name"],
            tags=wandb_meta["tags"],
            config={
                **wandb_meta["config"],
                "train_total": len(prepared.train_records),
                "math_count": prepared.math_count,
                "rag_count": prepared.rag_count,
                "replay_count": prepared.replay_count,
                "actual_replay_ratio": prepared.actual_replay_ratio,
            },
        )
        report_to = "wandb"

    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    sft_kwargs = filter_trl_config_kwargs(
        TRLSFTConfig,
        {
            "output_dir": str(output_dir),
            "max_length": cfg.max_seq_length,
            "packing": False,
            "completion_only_loss": cfg.completion_only_loss,
            "bf16": cfg.bf16,
            "fp16": cfg.fp16,
            "num_train_epochs": cfg.training.num_train_epochs,
            "max_steps": cfg.training.max_steps,
            "per_device_train_batch_size": cfg.training.per_device_train_batch_size,
            "per_device_eval_batch_size": cfg.training.per_device_eval_batch_size,
            "gradient_accumulation_steps": cfg.training.gradient_accumulation_steps,
            "learning_rate": cfg.training.learning_rate,
            "lr_scheduler_type": cfg.training.lr_scheduler_type,
            "warmup_ratio": cfg.training.warmup_ratio,
            "weight_decay": cfg.training.weight_decay,
            "max_grad_norm": cfg.training.max_grad_norm,
            "optim": cfg.training.optim,
            "logging_steps": cfg.training.logging_steps,
            "eval_strategy": "steps" if eval_ds is not None else "no",
            "eval_steps": cfg.training.eval_steps if eval_ds is not None else None,
            "save_strategy": "steps",
            "save_steps": cfg.training.save_steps,
            "save_total_limit": cfg.training.save_total_limit,
            "seed": cfg.training.seed,
            "report_to": report_to,
            "run_name": wandb_meta["run_name"],
        },
    )
    sft_args = TRLSFTConfig(**sft_kwargs)

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        args=sft_args,
    )

    resume_arg = resolve_checkpoint_resume(output_dir, resume_from_checkpoint)
    trainer.train(resume_from_checkpoint=resume_arg)

    final_dir = output_dir / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    logger.info("Saved Stage %d LoRA adapter and tokenizer to %s", stage, final_dir)

    if report_to == "wandb":
        wandb.finish()

    return final_dir


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.training.train_sft",
        description="Multi-Stage SFT (Stage 1 Cold-Start & Stage 2 RAG Adaptation) on Qwen2.5-7B.",
    )
    parser.add_argument("--stage", type=int, choices=[1, 2], required=True, help="SFT stage (1 or 2).")
    parser.add_argument("--config", default=None, help="Optional path to sft_stage{1,2}.yaml.")
    parser.add_argument(
        "--replay_ratio",
        type=float,
        default=0.15,
        help="Target fraction of Tulu-3 replay examples in train split (0.0 for no-replay ablation).",
    )
    parser.add_argument(
        "--resume_from_checkpoint",
        nargs="?",
        const="auto",
        default=None,
        help="Resume training from latest checkpoint ('auto') or explicit checkpoint path.",
    )
    parser.add_argument("--dataset_path", default=None, help="Override training dataset JSONL/Parquet.")
    parser.add_argument("--val_dataset_path", default=None, help="Override validation dataset path.")
    parser.add_argument("--rag_dataset_path", default=None, help="Override Stage 2 RAG JSONL path.")
    parser.add_argument("--replay_path", default=None, help="Optional separate replay JSONL path.")
    parser.add_argument("--output_dir", default=None, help="Override checkpoint output directory.")
    parser.add_argument("--init_adapter_path", default=None, help="Override Stage 1 adapter path for Stage 2.")
    parser.add_argument("--max_steps", type=int, default=None, help="Override max training steps.")
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="CPU-only validation without GPU/unsloth: verifies dataset, replay ratio, prints 2 examples.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args = _build_parser().parse_args(list(argv) if argv is not None else None)

    env = load_env()
    config_path = args.config or f"configs/sft_stage{args.stage}.yaml"
    cfg = load_sft_config(config_path, env=env)

    # Enforce packing=False and Stage 2 cosine LR 1e-5 defaults if not customized
    cfg.packing = False
    if args.output_dir:
        cfg.output_dir = args.output_dir
    elif args.replay_ratio == 0.0 and not cfg.output_dir.endswith("_no_replay"):
        cfg.output_dir = f"{cfg.output_dir}_no_replay"

    if args.init_adapter_path:
        cfg.init_adapter_path = args.init_adapter_path
    if args.max_steps is not None:
        cfg.training.max_steps = args.max_steps

    if args.dry_run:
        run_dry_run(
            cfg,
            stage=args.stage,
            replay_ratio=args.replay_ratio,
            dataset_path=args.dataset_path,
            val_dataset_path=args.val_dataset_path,
            rag_dataset_path=args.rag_dataset_path,
            replay_path=args.replay_path,
        )
        return 0

    run_sft_training(
        cfg,
        env=env,
        stage=args.stage,
        replay_ratio=args.replay_ratio,
        resume_from_checkpoint=args.resume_from_checkpoint,
        dataset_path=args.dataset_path,
        val_dataset_path=args.val_dataset_path,
        rag_dataset_path=args.rag_dataset_path,
        replay_path=args.replay_path,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
