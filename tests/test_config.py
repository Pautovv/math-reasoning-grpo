"""Unit tests for `.env` loading, `${VAR}` interpolation, and YAML config schemas."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.utils.config import (
    DEFAULT_TARGET_MODULES,
    EnvSettings,
    load_all_configs,
    load_env,
    load_sft_config,
)


def test_load_env_from_custom_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "HF_TOKEN=hf_test_token",
                "WANDB_API_KEY=wandb_test_key",
                "GEMINI_API_KEY=gemini_test_key",
                "GEMINI_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/",
                "GEMINI_MODEL=gemini-3.5-flash-lite",
                "GEMINI_FALLBACK_MODEL=gemini-3.1-flash-lite",
                "GDRIVE_ROOT=/content/drive/MyDrive/custom-proj",
            ]
        ),
        encoding="utf-8",
    )
    for var in (
        "HF_TOKEN",
        "WANDB_API_KEY",
        "GEMINI_API_KEY",
        "GEMINI_BASE_URL",
        "GEMINI_MODEL",
        "GEMINI_FALLBACK_MODEL",
        "GDRIVE_ROOT",
    ):
        monkeypatch.delenv(var, raising=False)

    env = load_env(env_file, override=True)
    assert env.gemini_api_key == "gemini_test_key"
    assert env.gemini_model == "gemini-3.5-flash-lite"
    assert env.gemini_fallback_model == "gemini-3.1-flash-lite"
    assert env.gdrive_root == "/content/drive/MyDrive/custom-proj"


def test_env_settings_requires_non_empty_gemini_key() -> None:
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        EnvSettings(gemini_api_key="   ")


def test_load_all_project_configs_resolves_gdrive_and_lora() -> None:
    env = EnvSettings(
        gemini_api_key="dummy-key",
        gdrive_root="/content/drive/MyDrive/test-math-grpo",
    )
    configs = load_all_configs("configs", env=env)

    # Data config
    assert configs.data.gdrive_data_dir == "/content/drive/MyDrive/test-math-grpo/data"
    assert configs.data.rag_distillation.output_file.startswith(
        "/content/drive/MyDrive/test-math-grpo/data/processed/"
    )
    assert len(configs.data.sources) >= 4

    # SFT stage 1 & 2 (Colab L4 24GB sm_89 profile)
    for sft in (configs.sft_stage1, configs.sft_stage2):
        assert sft.model_name == "Qwen/Qwen2.5-7B"
        assert sft.bf16 is True
        assert sft.fp16 is False
        assert sft.load_in_4bit is True
        assert sft.attn_implementation == "sdpa"
        assert sft.lora.r == 32
        assert sft.lora.alpha == 64
        assert sft.lora.target_modules == DEFAULT_TARGET_MODULES
        assert len(sft.lora.target_modules) == 7
        assert sft.output_dir.startswith("/content/drive/MyDrive/test-math-grpo/checkpoints/")

    assert configs.sft_stage1.init_adapter_path is None
    assert configs.sft_stage2.init_adapter_path == (
        "/content/drive/MyDrive/test-math-grpo/checkpoints/sft_stage1/final"
    )

    # GRPO
    assert configs.grpo.model_name == "Qwen/Qwen2.5-7B"
    assert configs.grpo.bf16 is True
    assert configs.grpo.fp16 is False
    assert configs.grpo.load_in_4bit is True
    assert configs.grpo.attn_implementation == "sdpa"
    assert configs.grpo.lora.r == 32
    assert configs.grpo.lora.alpha == 64
    assert configs.grpo.lora.target_modules == DEFAULT_TARGET_MODULES
    assert configs.grpo.init_adapter_path == (
        "/content/drive/MyDrive/test-math-grpo/checkpoints/sft_stage2/final"
    )
    assert configs.grpo.vllm.enabled is True
    assert configs.grpo.vllm.gpu_memory_utilization == pytest.approx(0.45)
    assert configs.grpo.vllm.dtype == "bfloat16"
    assert configs.grpo.vllm.max_lora_rank == 32

    # RAG & Eval
    assert configs.rag.corpus_path.startswith("/content/drive/MyDrive/test-math-grpo/data/")
    assert configs.rag.index_dir == "/content/drive/MyDrive/test-math-grpo/rag_index"
    assert configs.eval.model_name == "Qwen/Qwen2.5-7B"
    assert configs.eval.bf16 is True
    assert configs.eval.fp16 is False
    assert configs.eval.vllm.dtype == "bfloat16"
    assert configs.eval.ragas.enabled is True
    assert configs.eval.ragas.use_env_gemini_endpoint is True


def test_unresolved_env_placeholder_raises(tmp_path: Path) -> None:
    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text(
        """
stage: stage1
model_name: Qwen/Qwen2.5-7B
dataset_path: ${MISSING_VAR_XYZ}/train.jsonl
output_dir: ${GDRIVE_ROOT}/out
training:
  learning_rate: 1.0e-4
wandb:
  run_name: test
""",
        encoding="utf-8",
    )
    env = EnvSettings(gemini_api_key="dummy")
    with pytest.raises(ValueError, match="MISSING_VAR_XYZ"):
        load_sft_config(bad_yaml, env=env)
