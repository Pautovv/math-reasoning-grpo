"""GRPO / Dr. GRPO RL post-training for Qwen2.5-7B on Google Colab A100 40GB.

All GPU/training libraries (`unsloth`, `torch`, `trl`, `wandb`, `datasets`) are lazily imported
inside `run_grpo_training()` so `--dry_run` and CPU unit tests run cleanly on macOS.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from src.training.rewards import get_grpo_reward_funcs
from src.training.train_sft import filter_trl_config_kwargs, resolve_checkpoint_resume
from src.utils.config import EnvSettings, GRPOConfig, load_env, load_grpo_config
from src.utils.prompts import build_rag_messages, build_reasoning_messages

logger = logging.getLogger(__name__)


def build_grpo_wandb_config(cfg: GRPOConfig) -> dict[str, Any]:
    """Construct W&B metadata with GRPO/Dr. GRPO tags and hyperparameters."""
    loss_type = cfg.training.loss_type
    scale_rewards = False if loss_type == "dr_grpo" else cfg.training.scale_rewards
    tags = list(
        dict.fromkeys(
            [
                *cfg.wandb.tags,
                loss_type,
                f"beta_{cfg.training.beta}",
                f"gen_{cfg.training.num_generations}",
            ]
        )
    )
    run_name = cfg.wandb.run_name
    if loss_type == "dr_grpo" and "dr-grpo" not in run_name:
        run_name = f"{run_name}-dr-grpo"
    return {
        "enabled": cfg.wandb.enabled,
        "project": cfg.wandb.project,
        "run_name": run_name,
        "tags": tags,
        "config": {
            "model_name": cfg.model_name,
            "init_adapter_path": cfg.init_adapter_path,
            "loss_type": loss_type,
            "scale_rewards": scale_rewards,
            "beta": cfg.training.beta,
            "num_generations": cfg.training.num_generations,
            "max_prompt_length": cfg.training.max_prompt_length,
            "max_completion_length": cfg.training.max_completion_length,
            "max_steps": cfg.training.max_steps,
            "learning_rate": cfg.training.learning_rate,
            "vllm_gpu_memory_utilization": cfg.vllm.gpu_memory_utilization,
            "rewards": cfg.rewards.model_dump(),
        },
    }


def build_trl_grpo_kwargs(
    cfg: GRPOConfig,
    *,
    output_dir: str | Path,
    report_to: str = "wandb",
    run_name: str | None = None,
    use_vllm: bool | None = None,
) -> dict[str, Any]:
    """Build keyword arguments for `trl.GRPOConfig`, including GRPO vs Dr. GRPO switch."""
    loss_type = cfg.training.loss_type
    scale_rewards = False if loss_type == "dr_grpo" else cfg.training.scale_rewards
    eff_use_vllm = cfg.vllm.enabled if use_vllm is None else use_vllm

    return {
        "output_dir": str(output_dir),
        "learning_rate": cfg.training.learning_rate,
        "lr_scheduler_type": cfg.training.lr_scheduler_type,
        "warmup_ratio": cfg.training.warmup_ratio,
        "weight_decay": cfg.training.weight_decay,
        "max_grad_norm": cfg.training.max_grad_norm,
        "optim": cfg.training.optim,
        "bf16": cfg.bf16,
        "fp16": cfg.fp16,
        "use_vllm": eff_use_vllm,
        "gradient_checkpointing": True,
        "per_device_train_batch_size": cfg.training.per_device_train_batch_size,
        "gradient_accumulation_steps": cfg.training.gradient_accumulation_steps,
        "num_generations": cfg.training.num_generations,
        "max_prompt_length": cfg.training.max_prompt_length,
        "max_completion_length": cfg.training.max_completion_length,
        "beta": cfg.training.beta,
        "loss_type": loss_type,
        "scale_rewards": scale_rewards,
        "temperature": cfg.training.temperature,
        "top_p": cfg.training.top_p,
        "num_train_epochs": cfg.training.num_train_epochs,
        "max_steps": cfg.training.max_steps,
        "logging_steps": cfg.training.logging_steps,
        "save_strategy": "steps",
        "save_steps": cfg.training.save_steps,
        "save_total_limit": cfg.training.save_total_limit,
        "seed": cfg.training.seed,
        "log_completions": True,
        "report_to": report_to,
        "run_name": run_name or cfg.wandb.run_name,
    }


def _format_grpo_prompt_row(row: dict[str, Any]) -> dict[str, Any]:
    """Normalize prompt row into TRL `prompt` (chat messages) + `answer` column."""
    answer = str(row.get("answer") or row.get("ground_truth") or "").strip()
    if not answer:
        raise ValueError("GRPO dataset row missing `answer` / `ground_truth`")

    if isinstance(row.get("prompt"), list):
        prompt_msgs = row["prompt"]
    else:
        problem = str(row.get("problem") or row.get("question") or row.get("prompt") or "").strip()
        context = row.get("context_docs") or row.get("context")
        prompt_msgs = build_rag_messages(problem, context) if context else build_reasoning_messages(problem)

    return {
        "prompt": prompt_msgs,
        "answer": answer,
        "source": str(row.get("source") or "grpo"),
    }


def _load_grpo_rows(
    dataset_path: str | Path,
    *,
    allow_synthetic_fallback: bool = False,
) -> tuple[list[dict[str, Any]], bool]:
    path = Path(dataset_path)
    if path.exists():
        rows: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if stripped:
                    rows.append(_format_grpo_prompt_row(json.loads(stripped)))
        return rows, False

    if not allow_synthetic_fallback:
        raise FileNotFoundError(
            f"GRPO dataset not found: {path}. Run `src.training.filter_grpo_prompts` first or pass --dataset_path."
        )

    synthetic = [
        _format_grpo_prompt_row({"problem": "Решите уравнение 3x - 9 = 0.", "answer": "3"}),
        _format_grpo_prompt_row({"problem": "Найдите значение (1/2) + (1/4).", "answer": "\\frac{3}{4}"}),
    ]
    return synthetic, True


def run_dry_run(cfg: GRPOConfig, *, dataset_path: str | None = None) -> dict[str, Any]:
    """Validate GRPO / Dr. GRPO config, TRL kwargs, reward callables, and sample prompts on CPU."""
    rows, used_synthetic = _load_grpo_rows(
        dataset_path or cfg.dataset_path,
        allow_synthetic_fallback=True,
    )
    wandb_meta = build_grpo_wandb_config(cfg)
    trl_kwargs = build_trl_grpo_kwargs(
        cfg,
        output_dir=cfg.output_dir,
        report_to="wandb" if wandb_meta["enabled"] else "none",
        run_name=wandb_meta["run_name"],
    )
    reward_funcs = get_grpo_reward_funcs(cfg)

    # Smoke-test reward functions on synthetic completions
    sample_comp = "<think>\nРешаем по шагам и проверяем ответ.\n</think>\nОтвет: \\boxed{3}"
    reward_preview = {
        fn.__name__: fn([sample_comp], answer=[rows[0]["answer"]]) for fn in reward_funcs
    }

    summary = {
        "mode": "dry_run",
        "model_name": cfg.model_name,
        "init_adapter_path": cfg.init_adapter_path,
        "vllm": cfg.vllm.model_dump(),
        "trl_grpo_config": trl_kwargs,
        "reward_funcs": [fn.__name__ for fn in reward_funcs],
        "reward_smoke_scores": reward_preview,
        "dataset_rows": len(rows),
        "used_synthetic_fallback": used_synthetic,
        "wandb": {
            "project": wandb_meta["project"],
            "run_name": wandb_meta["run_name"],
            "tags": wandb_meta["tags"],
        },
    }
    print("=== GRPO DRY RUN SUMMARY ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def run_grpo_training(
    cfg: GRPOConfig,
    *,
    env: EnvSettings,
    dataset_path: str | None = None,
    resume_from_checkpoint: str | None = None,
) -> Path:
    """Run Unsloth + colocated vLLM GRPO/Dr. GRPO training on Google Colab A100 40GB."""
    # Lazy GPU imports so macOS CPU dev/tests never import unsloth/torch/trl
    import torch
    import wandb
    from datasets import Dataset
    from trl import GRPOConfig as TRLGRPOConfig
    from trl import GRPOTrainer
    from unsloth import FastLanguageModel

    rows, _ = _load_grpo_rows(dataset_path or cfg.dataset_path, allow_synthetic_fallback=False)
    train_ds = Dataset.from_list(rows)

    if env.hf_token:
        os.environ.setdefault("HF_TOKEN", env.hf_token)

    if cfg.attn_implementation != "flash_attention_2":
        os.environ.setdefault("UNSLOTH_DISABLE_FLASH_ATTN", "1")

    dtype = torch.bfloat16 if cfg.bf16 else torch.float16
    load_target = str(cfg.init_adapter_path) if cfg.init_adapter_path else cfg.model_name
    if cfg.init_adapter_path and not Path(cfg.init_adapter_path).exists():
        raise FileNotFoundError(
            f"SFT Stage 2 LoRA adapter not found at {cfg.init_adapter_path}. Run Stage 2 SFT first."
        )

    max_seq_len = cfg.training.max_prompt_length + cfg.training.max_completion_length
    use_vllm_effective = cfg.vllm.enabled
    if cfg.vllm.enabled:
        if cfg.vllm.attention_backend:
            os.environ.setdefault("VLLM_ATTENTION_BACKEND", cfg.vllm.attention_backend)
        if not cfg.vllm.use_v1:
            os.environ.setdefault("VLLM_USE_V1", "0")
        logger.info(
            "Loading %s with Unsloth fast_inference=True (gpu_memory_utilization=%.2f)",
            load_target,
            cfg.vllm.gpu_memory_utilization,
        )
        try:
            model, tokenizer = FastLanguageModel.from_pretrained(
                model_name=load_target,
                max_seq_length=max_seq_len,
                dtype=dtype,
                load_in_4bit=cfg.load_in_4bit,
                attn_implementation=cfg.attn_implementation,
                fast_inference=True,
                max_lora_rank=cfg.vllm.max_lora_rank,
                gpu_memory_utilization=cfg.vllm.gpu_memory_utilization,
                token=env.hf_token,
            )
        except Exception as exc:
            logger.warning(
                "Unsloth fast_inference=True failed (%s); falling back to native TRL generate (use_vllm=False).",
                exc,
            )
            use_vllm_effective = False
            model, tokenizer = FastLanguageModel.from_pretrained(
                model_name=load_target,
                max_seq_length=max_seq_len,
                dtype=dtype,
                load_in_4bit=cfg.load_in_4bit,
                attn_implementation=cfg.attn_implementation,
                fast_inference=False,
                token=env.hf_token,
            )
    else:
        logger.info("Loading %s with native TRL generate (use_vllm=False)", load_target)
        use_vllm_effective = False
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=load_target,
            max_seq_length=max_seq_len,
            dtype=dtype,
            load_in_4bit=cfg.load_in_4bit,
            attn_implementation=cfg.attn_implementation,
            fast_inference=False,
            token=env.hf_token,
        )
    if not cfg.init_adapter_path:
        model = FastLanguageModel.get_peft_model(
            model,
            r=cfg.lora.r,
            lora_alpha=cfg.lora.alpha,
            lora_dropout=cfg.lora.dropout,
            bias=cfg.lora.bias,
            target_modules=list(cfg.lora.target_modules),
            use_gradient_checkpointing="unsloth",
            random_state=cfg.training.seed,
        )
    else:
        FastLanguageModel.for_training(model)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if not getattr(tokenizer, "chat_template", None):
        from transformers import AutoTokenizer

        base_tok = AutoTokenizer.from_pretrained(cfg.model_name, token=env.hf_token)
        if getattr(base_tok, "chat_template", None):
            tokenizer.chat_template = base_tok.chat_template
            logger.info("Restored chat_template from base model %s", cfg.model_name)

    wandb_meta = build_grpo_wandb_config(cfg)
    report_to = "none"
    if wandb_meta["enabled"]:
        if env.wandb_api_key:
            os.environ["WANDB_API_KEY"] = env.wandb_api_key
        wandb.init(
            project=wandb_meta["project"],
            name=wandb_meta["run_name"],
            tags=wandb_meta["tags"],
            config={**wandb_meta["config"], "train_rows": len(rows)},
        )
        report_to = "wandb"

    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    trl_kwargs = build_trl_grpo_kwargs(
        cfg,
        output_dir=output_dir,
        report_to=report_to,
        run_name=wandb_meta["run_name"],
        use_vllm=use_vllm_effective,
    )
    if use_vllm_effective:
        trl_kwargs.update(
            {
                "vllm_mode": "colocate",
                "vllm_gpu_memory_utilization": cfg.vllm.gpu_memory_utilization,
                "vllm_max_model_length": max_seq_len,
            }
        )
    grpo_args = TRLGRPOConfig(**filter_trl_config_kwargs(TRLGRPOConfig, trl_kwargs))
    reward_funcs = get_grpo_reward_funcs(cfg, tokenizer=tokenizer)

    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=reward_funcs,
        args=grpo_args,
        train_dataset=train_ds,
    )

    resume_arg = resolve_checkpoint_resume(output_dir, resume_from_checkpoint)
    trainer.train(resume_from_checkpoint=resume_arg)

    final_dir = output_dir / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    if hasattr(model, "save_lora"):
        model.save_lora(str(final_dir))
    else:
        model.save_pretrained(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    logger.info("Saved GRPO LoRA adapter and tokenizer to %s", final_dir)

    if report_to == "wandb":
        wandb.finish()

    return final_dir


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.training.train_grpo",
        description="GRPO / Dr. GRPO RL post-training for Qwen2.5-7B on Colab A100 40GB.",
    )
    parser.add_argument("--config", default="configs/grpo.yaml", help="Path to grpo.yaml config.")
    parser.add_argument(
        "--loss_type",
        choices=["grpo", "dr_grpo"],
        default=None,
        help="Override RL objective (`grpo` or `dr_grpo` with scale_rewards=False).",
    )
    parser.add_argument(
        "--resume_from_checkpoint",
        nargs="?",
        const="auto",
        default=None,
        help="Resume from latest checkpoint ('auto') or explicit checkpoint path.",
    )
    parser.add_argument("--dataset_path", default=None, help="Override filtered GRPO prompts JSONL.")
    parser.add_argument("--init_adapter_path", default=None, help="Override SFT Stage 2 LoRA path.")
    parser.add_argument("--output_dir", default=None, help="Override checkpoint directory.")
    parser.add_argument("--max_steps", type=int, default=None, help="Override max training steps.")
    parser.add_argument(
        "--no_vllm",
        action="store_true",
        help="Disable Unsloth fast_inference / vLLM and use native TRL generate.",
    )
    parser.add_argument("--dry_run", action="store_true", help="CPU-only validation without GPU/unsloth.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args = _build_parser().parse_args(list(argv) if argv is not None else None)

    env = load_env()
    cfg = load_grpo_config(args.config, env=env)

    if args.loss_type is not None:
        cfg.training.loss_type = args.loss_type
        if args.loss_type == "dr_grpo":
            cfg.training.scale_rewards = False
    if args.init_adapter_path:
        cfg.init_adapter_path = args.init_adapter_path
    if args.output_dir:
        cfg.output_dir = args.output_dir
    if args.max_steps is not None:
        cfg.training.max_steps = args.max_steps
    if args.no_vllm:
        cfg.vllm.enabled = False

    if args.dry_run:
        run_dry_run(cfg, dataset_path=args.dataset_path)
        return 0

    run_grpo_training(
        cfg,
        env=env,
        dataset_path=args.dataset_path,
        resume_from_checkpoint=args.resume_from_checkpoint,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
