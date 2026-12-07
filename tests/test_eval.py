"""CPU-only unit tests for Stage 5 evaluation (`evaluate.py`) and ablation summary (`summarize_results.py`)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

from src.eval.evaluate import (
    check_ifeval_instruction,
    format_eval_prompts,
    run_evaluation,
    score_ifeval_benchmark,
    score_math_benchmark,
)
from src.eval.evaluate import (
    main as eval_main,
)
from src.eval.summarize_results import (
    ABLATION_END,
    ABLATION_START,
    load_result_files,
    render_ablation_markdown,
    update_readme_table,
)
from src.utils.config import EnvSettings, load_eval_config


def test_math_and_ifeval_scoring() -> None:
    math_items = [
        {"id": "1", "problem": "1/4 + 1/4", "ground_truth": r"\frac{1}{2}"},
        {"id": "2", "problem": "2 + 2", "ground_truth": "4"},
    ]
    math_preds = [
        "<think>\nHalf.\n</think>\nОтвет: \\boxed{0.5}",
        "Solution: #### 5",
    ]
    acc, details = score_math_benchmark(math_items, math_preds, allow_hash_fallback=True)
    assert acc == pytest.approx(0.5)
    assert details[0]["correct"] is True
    assert details[1]["correct"] is False

    # IFEval strict prompt-level check (strips <think>...</think> before validating constraints)
    assert (
        check_ifeval_instruction(
            '<think>\nNote, with comma inside think.\n</think>\n{"status": "ok"}',
            "detectable_format:json_format",
            {},
        )
        is True
    )
    assert (
        check_ifeval_instruction(
            '<think>\nNote, with comma inside think.\n</think>\n{"status": "ok"}',
            "punctuation:no_comma",
            {},
        )
        is True
    )

    ifeval_items = [
        {
            "id": "if_1",
            "prompt": "Output valid JSON with no commas.",
            "instruction_id_list": ["detectable_format:json_format", "punctuation:no_comma"],
            "kwargs": [{}, {}],
        },
        {
            "id": "if_2",
            "prompt": "Include keyword alpha and avoid beta.",
            "instruction_id_list": ["keywords:existence", "keywords:forbidden_words"],
            "kwargs": [{"keywords": ["alpha"]}, {"forbidden_words": ["beta"]}],
        },
    ]
    ifeval_preds = [
        '<think>\nCheck.\n</think>\n{"a": 1}',
        "alpha and beta both appear here",
    ]
    strict_acc, if_details = score_ifeval_benchmark(ifeval_items, ifeval_preds)
    assert strict_acc == pytest.approx(0.5)
    assert if_details[0]["strict_pass"] is True
    assert if_details[1]["strict_pass"] is False


def test_format_eval_prompts_modes_including_rag() -> None:
    items = [{"id": "m1", "problem": "Find sin(2x).", "ground_truth": "2sin(x)cos(x)"}]

    p_base = format_eval_prompts(items, benchmark="math500", mode="base_4shot")
    assert "Problem: What is 12 + 15?" in p_base[0]
    assert "<think>" not in p_base[0]

    p_reas = format_eval_prompts(items, benchmark="math500", mode="reasoning")
    assert "<|im_start|>system" in p_reas[0]
    assert "<think>" in p_reas[0]

    class _FakeRetriever:
        def retrieve(self, _query: str) -> list[dict[str, str]]:
            return [{"title": "Double Angle", "text": r"\sin(2x) = 2\sin(x)\cos(x)", "source": "PW"}]

        def format_context(self, chunks: list[dict[str, str]]) -> str:
            return f"<context>\n[1] {chunks[0]['title']}: {chunks[0]['text']}\n</context>"

    p_rag = format_eval_prompts(
        items, benchmark="math500", mode="reasoning_rag", retriever=_FakeRetriever()
    )
    assert "<context>" in p_rag[0]
    assert "Double Angle" in p_rag[0]


def test_run_evaluation_saves_local_and_drive_and_dry_run_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    env = EnvSettings(gemini_api_key="dummy", gdrive_root=str(tmp_path / "gdrive"))
    cfg = load_eval_config("configs/eval.yaml", env=env)
    results_dir = tmp_path / "results"
    drive_dir = tmp_path / "gdrive" / "eval_results"
    drive_dir.parent.mkdir(parents=True, exist_ok=True)

    rc = eval_main(
        [
            "--run_name",
            "grpo_smoke",
            "--mode",
            "reasoning",
            "--results_dir",
            str(results_dir),
            "--drive_dir",
            str(drive_dir),
            "--dry_run",
        ]
    )
    out = capsys.readouterr().out
    assert rc == 0
    assert '"math500_pass1": 1.0' in out
    assert '"gsm8k_pass1": 1.0' in out
    assert '"ifeval_strict": 1.0' in out
    assert (results_dir / "grpo_smoke.json").exists()
    assert (drive_dir / "grpo_smoke.json").exists()
    assert "vllm" not in sys.modules

    # Direct run_evaluation call check
    payload = run_evaluation(
        run_name="base_4shot",
        mode="base_4shot",
        cfg=cfg,
        benchmarks=("math500",),
        results_dir=results_dir,
        drive_dir=drive_dir,
        benchmark_data={"math500": [{"id": "1", "problem": "2+2", "ground_truth": "4"}]},
        generate_fn=lambda prompts, _max_toks: ["Final answer: \\boxed{4}" for _ in prompts],
    )
    assert payload["metrics"]["math500_pass1"] == 1.0


def test_summarize_results_renders_ablation_and_updates_readme(tmp_path: Path) -> None:
    results_dir = tmp_path / "results"
    results_dir.mkdir()

    def _write_run(name: str, mode: str, metrics: dict[str, Any]) -> None:
        (results_dir / f"{name}.json").write_text(
            json.dumps({"run_name": name, "mode": mode, "metrics": metrics}),
            encoding="utf-8",
        )

    _write_run("base_4shot", "base_4shot", {"math500_pass1": 0.40, "gsm8k_pass1": 0.70, "ifeval_strict": 0.50})
    _write_run("sft_stage1", "reasoning", {"math500_pass1": 0.55, "gsm8k_pass1": 0.80, "ifeval_strict": 0.48})
    _write_run("grpo_rag", "reasoning_rag", {"math500_pass1": 0.68, "gsm8k_pass1": 0.86, "ifeval_strict": 0.49})

    runs = load_result_files(results_dir)
    assert [r["run_name"] for r in runs] == ["base_4shot", "sft_stage1", "grpo_rag"]

    md = render_ablation_markdown(runs)
    assert "| `base_4shot` | `base_4shot` | 40.0% | 70.0% | 50.0% | 55.0% |" in md
    assert "| `grpo_rag` | `reasoning_rag` | 68.0% (+28.0) | 86.0% (+16.0) | 49.0% (-1.0) | 77.0% |" in md

    readme = tmp_path / "README.md"
    readme.write_text(f"# Title\n\n{ABLATION_START}\nold\n{ABLATION_END}\n", encoding="utf-8")
    assert update_readme_table(readme, md) is True
    updated = readme.read_text(encoding="utf-8")
    assert "68.0% (+28.0)" in updated
    assert "old" not in updated
