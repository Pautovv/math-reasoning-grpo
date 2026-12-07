"""CPU-only unit tests for Stage 2 Multi-Stage SFT formatting, replay mixing, and `--dry_run`."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from src.training.train_sft import (
    ASSISTANT_HEADER,
    IM_END,
    IM_START,
    build_sft_dataset_records,
    build_wandb_run_config,
    format_chatml_prompt_completion,
    main,
    resolve_checkpoint_resume,
)
from src.utils.config import EnvSettings, load_sft_config
from src.utils.prompts import format_sft_example


def test_format_chatml_prompt_completion_boundaries() -> None:
    msgs = format_sft_example(
        problem="Найдите гипотенузу при катетах 3 и 4.",
        thinking="По теореме Пифагора из контекста c = sqrt(9 + 16) = 5.",
        final_answer="5",
        context=[{"title": "Теорема Пифагора", "text": "a^2 + b^2 = c^2"}],
    )
    formatted = format_chatml_prompt_completion(msgs)

    assert formatted["prompt"].startswith(f"{IM_START}system\n")
    assert formatted["prompt"].endswith(ASSISTANT_HEADER)
    assert "<context>" in formatted["prompt"]
    assert "<context>" not in formatted["completion"]
    assert "<think>" in formatted["completion"]
    assert "Ответ: \\boxed{5}" in formatted["completion"]
    assert formatted["completion"].endswith(f"{IM_END}\n")
    assert formatted["text"] == formatted["prompt"] + formatted["completion"]


def test_format_chatml_rejects_invalid_messages() -> None:
    with pytest.raises(ValueError, match="at least"):
        format_chatml_prompt_completion([{"role": "user", "content": "hi"}])
    with pytest.raises(ValueError, match="assistant"):
        format_chatml_prompt_completion(
            [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}]
        )
    with pytest.raises(ValueError, match="user"):
        format_chatml_prompt_completion(
            [{"role": "system", "content": "sys"}, {"role": "assistant", "content": "ok"}]
        )


def test_replay_ratio_15_percent_and_zero_ablation(tmp_path: Path) -> None:
    env = EnvSettings(gemini_api_key="dummy", gdrive_root=str(tmp_path / "gdrive"))
    cfg = load_sft_config("configs/sft_stage1.yaml", env=env)
    assert cfg.packing is False
    assert cfg.completion_only_loss is True

    train_jsonl = tmp_path / "sft_stage1_train.jsonl"
    rows = []
    for i in range(17):
        rows.append(
            {
                "sample_id": f"m_{i}",
                "source": "openr1",
                "is_replay": False,
                "messages": format_sft_example(
                    f"Найдите 2 + {i}.",
                    f"Складываем числа: 2 + {i} = {2 + i}.",
                    str(2 + i),
                ),
            }
        )
    for i in range(6):
        rows.append(
            {
                "sample_id": f"r_{i}",
                "source": "tulu3",
                "is_replay": True,
                "messages": [
                    {"role": "user", "content": f"General task {i}"},
                    {"role": "assistant", "content": f"General answer {i}"},
                ],
            }
        )
    train_jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")

    # 15% replay ratio -> round(17 * 0.15 / 0.85) == 3 replay -> 3 / 20 == 0.15
    prep_15 = build_sft_dataset_records(
        cfg,
        stage=1,
        replay_ratio=0.15,
        dataset_path=str(train_jsonl),
    )
    assert prep_15.math_count == 17
    assert prep_15.replay_count == 3
    assert prep_15.actual_replay_ratio == pytest.approx(0.15, abs=1e-6)

    # 0.0 replay ratio -> control run without Replay Buffer
    prep_0 = build_sft_dataset_records(
        cfg,
        stage=1,
        replay_ratio=0.0,
        dataset_path=str(train_jsonl),
    )
    assert prep_0.math_count == 17
    assert prep_0.replay_count == 0
    assert prep_0.actual_replay_ratio == 0.0


def test_stage2_config_rag_merge_and_wandb_tags(tmp_path: Path) -> None:
    env = EnvSettings(gemini_api_key="dummy", gdrive_root=str(tmp_path / "gdrive"))
    cfg = load_sft_config("configs/sft_stage2.yaml", env=env)
    assert cfg.training.learning_rate == pytest.approx(1e-5)
    assert cfg.training.lr_scheduler_type == "cosine"
    assert cfg.packing is False
    assert cfg.init_adapter_path is not None and cfg.init_adapter_path.endswith("sft_stage1/final")

    base_jsonl = tmp_path / "stage2_base.jsonl"
    rag_jsonl = tmp_path / "stage2_rag.jsonl"
    base_jsonl.write_text(
        json.dumps(
            {
                "sample_id": "base_1",
                "is_replay": False,
                "messages": format_sft_example("2+2?", "Сумма 2+2 равна 4.", "4"),
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    rag_jsonl.write_text(
        json.dumps(
            {
                "example_id": "rag_1",
                "messages": format_sft_example(
                    "Катеты 3 и 4. Гипотенуза?",
                    "По теореме Пифагора из контекста c = 5.",
                    "5",
                    context=[{"title": "Теорема Пифагора", "text": "a^2 + b^2 = c^2"}],
                ),
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    prep = build_sft_dataset_records(
        cfg,
        stage=2,
        replay_ratio=0.0,
        dataset_path=str(base_jsonl),
        rag_dataset_path=str(rag_jsonl),
    )
    assert prep.math_count == 2
    assert prep.rag_count == 1

    wb_with = build_wandb_run_config(cfg, stage=2, replay_ratio=0.15)
    assert "stage2" in wb_with["tags"]
    assert "replay_0.15" in wb_with["tags"]
    assert "no-replay" not in wb_with["run_name"]

    wb_no = build_wandb_run_config(cfg, stage=2, replay_ratio=0.0)
    assert "replay_0.00" in wb_no["tags"]
    assert wb_no["run_name"].endswith("-no-replay")


def test_checkpoint_resume_resolution(tmp_path: Path) -> None:
    assert resolve_checkpoint_resume(tmp_path, None) is None
    assert resolve_checkpoint_resume(tmp_path, "auto") is None
    (tmp_path / "checkpoint-200").mkdir()
    assert resolve_checkpoint_resume(tmp_path, "auto") is True
    assert resolve_checkpoint_resume(tmp_path, "/custom/ckpt") == "/custom/ckpt"


def test_cli_dry_run_stage1_and_stage2_without_unsloth(capsys: pytest.CaptureFixture[str]) -> None:
    rc1 = main(["--stage", "1", "--replay_ratio", "0.15", "--dry_run"])
    out1 = capsys.readouterr().out
    assert rc1 == 0
    assert "SFT DRY RUN SUMMARY" in out1
    assert '"actual_replay_ratio": 0.15' in out1
    assert "--- Example 1" in out1
    assert "--- Example 2" in out1
    assert "unsloth" not in sys.modules
    assert "torch" not in sys.modules

    rc2 = main(["--stage", "2", "--replay_ratio", "0.0", "--dry_run"])
    out2 = capsys.readouterr().out
    assert rc2 == 0
    assert '"actual_replay_ratio": 0.0' in out2
    assert "<context>" in out2
    assert "unsloth" not in sys.modules
