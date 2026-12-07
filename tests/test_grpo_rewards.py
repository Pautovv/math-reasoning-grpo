"""CPU-only unit tests for Stage 3 GRPO rewards, prompt pass-rate filtering, and trainer config."""

from __future__ import annotations

import sys

import pytest

from src.training.filter_grpo_prompts import (
    filter_prompts_by_pass_rate,
    score_prompt_completions,
)
from src.training.rewards import (
    accuracy_reward,
    format_reward,
    get_grpo_reward_funcs,
    length_repetition_penalty,
)
from src.training.train_grpo import (
    build_grpo_wandb_config,
    build_trl_grpo_kwargs,
)
from src.training.train_grpo import (
    main as grpo_main,
)
from src.utils.config import EnvSettings, load_grpo_config


def test_ideal_response_rewards() -> None:
    comp = (
        "<think>\n"
        "Приведём дроби к общему знаменателю: 1/4 + 1/4 = 2/4 = 1/2.\n"
        "</think>\n"
        "Ответ: \\boxed{\\frac{1}{2}}"
    )
    assert accuracy_reward([comp], answer=["0.5"]) == [1.0]
    assert format_reward([comp]) == [0.2]
    assert length_repetition_penalty([comp]) == [0.0]


def test_boxed_inside_think_fails_format_reward() -> None:
    only_inside_think = "<think>\nЯ думаю ответ \\boxed{5}, но дальше текст.\n</think>\nОтвет: 5"
    assert format_reward([only_inside_think]) == [0.0]
    # Even if duplicated after </think>, placing \boxed{} inside <think> violates strict format
    duplicated = "<think>\nПромежуточно \\boxed{5}.\n</think>\nОтвет: \\boxed{5}"
    assert format_reward([duplicated]) == [0.0]


def test_empty_or_malformed_think_fails_format_reward() -> None:
    assert format_reward(["<think></think>\nОтвет: \\boxed{5}"]) == [0.0]
    assert format_reward(["<think>   \n\t </think>\nОтвет: \\boxed{5}"]) == [0.0]
    assert format_reward(["Ответ: \\boxed{5}"]) == [0.0]
    assert format_reward(["<think>a</think><think>b</think>\nОтвет: \\boxed{5}"]) == [0.0]
    assert format_reward(["Prefix text before <think>reasoning</think>\nОтвет: \\boxed{5}"]) == [0.0]


def test_length_and_repetition_penalty_bounds() -> None:
    looping = (
        "<think>\n"
        + ("We now substitute x equals two back into the quadratic expression. " * 7)
        + "\n</think>\nОтвет: \\boxed{4}"
    )
    pen_loop = length_repetition_penalty([looping])[0]
    assert -0.3 <= pen_loop < 0.0

    overlong = "<think>\n" + ("word " * 2200) + "\n</think>\nОтвет: \\boxed{4}"
    pen_long = length_repetition_penalty([overlong])[0]
    assert -0.3 <= pen_long <= -0.15

    both = "<think>\n" + ("repeat this exact phrase over and over again. " * 400) + "\n</think>\nОтвет: \\boxed{4}"
    pen_both = length_repetition_penalty([both])[0]
    assert pen_both == pytest.approx(-0.3)


def test_multiple_boxed_scores_last_in_accuracy_and_rejects_in_format() -> None:
    wrong_then_right = "<think>\nРассмотрим шаги.\n</think>\nСначала \\boxed{10}, итог: \\boxed{\\frac{3}{4}}"
    right_then_wrong = "<think>\nРассмотрим шаги.\n</think>\nСначала \\boxed{\\frac{3}{4}}, итог: \\boxed{10}"

    assert accuracy_reward([wrong_then_right], answer=["0.75"]) == [1.0]
    assert accuracy_reward([right_then_wrong], answer=["0.75"]) == [0.0]
    assert format_reward([wrong_then_right]) == [0.0]
    assert format_reward([right_then_wrong]) == [0.0]


def test_conversational_trl_completions_and_reward_func_names() -> None:
    conv_completions = [
        [{"role": "assistant", "content": "<think>\n2 * 3 = 6.\n</think>\nОтвет: \\boxed{6}"}],
        [{"role": "assistant", "content": "<think>\n2 * 3 = 7.\n</think>\nОтвет: \\boxed{7}"}],
    ]
    env = EnvSettings(gemini_api_key="dummy")
    cfg = load_grpo_config("configs/grpo.yaml", env=env)
    funcs = get_grpo_reward_funcs(cfg)

    assert [f.__name__ for f in funcs] == [
        "accuracy_reward",
        "format_reward",
        "length_repetition_penalty",
    ]
    assert funcs[0](conv_completions, answer=["6", "6"]) == [1.0, 0.0]
    assert funcs[1](conv_completions) == [0.2, 0.2]
    assert funcs[2](conv_completions) == [0.0, 0.0]


def test_filter_grpo_prompts_keeps_0_2_to_0_8_pass_rate() -> None:
    items = [
        {"id": "too_hard", "problem": "p1", "ground_truth": "10"},
        {"id": "border_low", "problem": "p2", "ground_truth": "10"},
        {"id": "sweet_spot", "problem": "p3", "ground_truth": "10"},
        {"id": "too_easy", "problem": "p4", "ground_truth": "10"},
    ]
    good = "<think>\nReasoning.\n</think>\nОтвет: \\boxed{10}"
    bad = "<think>\nReasoning.\n</think>\nОтвет: \\boxed{99}"

    completions = [
        [bad] * 8,                 # 0/8 = 0.0 -> drop
        [good] * 2 + [bad] * 6,    # 2/8 = 0.25 -> keep
        [good] * 5 + [bad] * 3,    # 5/8 = 0.625 -> keep
        [good] * 8,                # 8/8 = 1.0 -> drop
    ]

    assert score_prompt_completions("10", completions[1]) == (2, 0.25)
    kept, stats = filter_prompts_by_pass_rate(items, completions, min_pass_rate=0.2, max_pass_rate=0.8)
    assert [x["id"] for x in kept] == ["border_low", "sweet_spot"]
    assert stats["dropped_too_hard"] == 1
    assert stats["dropped_too_easy"] == 1


def test_grpo_and_dr_grpo_config_and_dry_run(capsys: pytest.CaptureFixture[str]) -> None:
    env = EnvSettings(gemini_api_key="dummy", gdrive_root="/content/drive/MyDrive/test-grpo")
    cfg = load_grpo_config("configs/grpo.yaml", env=env)
    grpo_kwargs = build_trl_grpo_kwargs(cfg, output_dir=cfg.output_dir)
    assert grpo_kwargs["num_generations"] == 4
    assert grpo_kwargs["fp16"] is False
    assert grpo_kwargs["bf16"] is True
    assert grpo_kwargs["use_vllm"] is True
    assert grpo_kwargs["gradient_checkpointing"] is True
    assert grpo_kwargs["max_completion_length"] == 2048
    assert grpo_kwargs["beta"] == pytest.approx(0.02)
    assert grpo_kwargs["max_steps"] == 350
    assert grpo_kwargs["save_steps"] == 50
    assert grpo_kwargs["loss_type"] == "grpo"
    assert grpo_kwargs["scale_rewards"] is True

    # Switch to Dr. GRPO
    cfg.training.loss_type = "dr_grpo"
    dr_kwargs = build_trl_grpo_kwargs(cfg, output_dir=cfg.output_dir)
    assert dr_kwargs["loss_type"] == "dr_grpo"
    assert dr_kwargs["scale_rewards"] is False
    wb_dr = build_grpo_wandb_config(cfg)
    assert "dr_grpo" in wb_dr["tags"]
    assert wb_dr["run_name"].endswith("-dr-grpo")

    rc = grpo_main(["--loss_type", "dr_grpo", "--dry_run"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "GRPO DRY RUN SUMMARY" in out
    assert '"loss_type": "dr_grpo"' in out
    assert '"scale_rewards": false' in out
    assert "unsloth" not in sys.modules
    assert "vllm" not in sys.modules
