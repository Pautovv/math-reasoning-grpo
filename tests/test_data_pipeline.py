"""CPU-only unit tests for Stage 1 Data Engineering (`verifier`, `distill_rag`, `clean_and_decontaminate`)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.data.clean_and_decontaminate import (
    BenchmarkDecontaminator,
    CleanedRecord,
    MinHashDeduplicator,
    RawMathSample,
    ReplayInstructionSample,
    StageFunnelStats,
    run_cleaning_pipeline,
)
from src.data.distill_rag import (
    AsyncRateLimiter,
    DistilledRAGOutput,
    build_distillation_tasks,
    load_completed_ids,
    run_rag_distillation,
)
from src.data.distill_rag_vllm import (
    MODEL_LARGE_40GB,
    MODEL_SMALL_24GB,
    parse_and_verify_vllm_output,
    run_vllm_distillation,
    select_teacher_model,
)
from src.data.verifier import (
    detect_repetition_loop,
    extract_last_boxed,
    validate_think_structure,
    verify_math_equivalence,
    verify_trace,
)
from src.utils.config import EnvSettings, load_data_config


def test_extract_last_boxed_nested_escaped_and_multiple() -> None:
    assert extract_last_boxed(r"Answer: \boxed{\frac{1}{2}}") == r"\frac{1}{2}"
    assert extract_last_boxed(r"\boxed{\frac{1+\sqrt{5}}{2}}") == r"\frac{1+\sqrt{5}}{2}"
    assert extract_last_boxed(r"Set is \boxed{\{1, 2, 3\}}.") == r"\{1, 2, 3\}"
    assert extract_last_boxed(r"First \boxed{10}, final \boxed{\frac{3}{4}}") == r"\frac{3}{4}"
    assert extract_last_boxed(r"Broken \boxed{\frac{1}{2}") is None
    assert extract_last_boxed("No boxed answer here") is None


def test_verify_math_equivalence_math_verify_and_sympy_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # math-verify primary checks
    assert verify_math_equivalence(r"\frac{1}{2}", "0.5").is_equivalent is True
    assert verify_math_equivalence(r"\frac{2}{4}", r"\frac{1}{2}").is_equivalent is True
    assert verify_math_equivalence("x^2 - 1", "(x - 1)(x + 1)").is_equivalent is True
    assert verify_math_equivalence(r"\sqrt{8}", r"2\sqrt{2}").is_equivalent is True
    assert verify_math_equivalence(r"\frac{1}{3}", "0.5").is_equivalent is False

    # Force math_verify to fail -> verify SymPy fallback works
    def _boom(*_args: object, **_kwargs: object) -> list[Any]:
        raise RuntimeError("forced math_verify failure")

    monkeypatch.setattr("src.data.verifier.mv_parse", _boom)
    res_frac = verify_math_equivalence(r"\frac{6}{8}", r"\frac{3}{4}")
    assert res_frac.is_equivalent is True
    assert res_frac.method == "sympy"

    res_poly = verify_math_equivalence("(x+1)^2", "x^2 + 2*x + 1")
    assert res_poly.is_equivalent is True
    assert res_poly.method == "sympy"


def test_repetition_detector_and_think_validator() -> None:
    clean_trace = (
        "<think>\n"
        "Разложим уравнение x^2 - 5x + 6 = 0 на множители: (x - 2)(x - 3) = 0.\n"
        "Корни равны 2 и 3, сумма корней 2 + 3 = 5.\n"
        "</think>\n"
        "Ответ: \\boxed{5}"
    )
    assert detect_repetition_loop(clean_trace).has_loop is False
    assert validate_think_structure(clean_trace, require_answer_prefix=True).is_valid is True
    assert verify_trace(clean_trace, "5", require_answer_prefix=True).passed is True

    # N-gram repetition loop
    loop_trace = "<think>\n" + ("Therefore we substitute x equals two into equation. " * 6) + "\n</think>\nОтвет: \\boxed{5}"
    rep = detect_repetition_loop(loop_trace, ngram_size=6, max_repeats=4)
    assert rep.has_loop is True
    report_loop = verify_trace(loop_trace, "5", require_answer_prefix=True)
    assert report_loop.passed is False
    assert report_loop.rejection_reason == "repetition_loop"

    # Invalid <think> structures
    assert validate_think_structure("<think>short</think>\nОтвет: \\boxed{5}", min_think_chars=20).is_valid is False
    assert validate_think_structure("<think>abc</think><think>def</think>\nОтвет: \\boxed{5}").is_valid is False
    assert validate_think_structure("</think>abc<think>\nОтвет: \\boxed{5}").is_valid is False
    assert validate_think_structure("<think>Достаточно длинное рассуждение без ответа.</think>\nОтвет: 5").is_valid is False


def test_minhash_lsh_deduplication() -> None:
    def _rec(sid: str, problem: str) -> CleanedRecord:
        return CleanedRecord(
            sample_id=sid,
            source="test",
            stage="stage1",
            is_replay=False,
            problem=problem,
            ground_truth="42",
            messages=[],
        )

    base = (
        "Let ABC be a right triangle with legs of lengths six and eight centimeters. "
        "Find the exact perimeter and area of triangle ABC in square centimeters and round to two decimal places."
    )
    near_dup = (
        "Let ABC be a right triangle with legs of lengths six and eight centimeters. "
        "Find the exact perimeter and area of triangle ABC in square centimeters and round to nearest integer."
    )
    distinct = (
        "Suppose a regular hexagon has side length five meters. "
        "Compute the sum of all interior angles and the shortest diagonal length."
    )

    deduper = MinHashDeduplicator(num_perm=128, jaccard_threshold=0.80, ngram_size=4)
    kept, removed = deduper.deduplicate(
        [_rec("1", base), _rec("2", near_dup), _rec("3", distinct)]
    )
    assert removed == 1
    assert [r.sample_id for r in kept] == ["1", "3"]


def test_13gram_and_embedding_decontamination() -> None:
    bench_gsm8k = [
        "Janet's ducks lay sixteen eggs per day and she eats three for breakfast every morning and bakes muffins."
    ]
    bench_math500 = [
        "Find the sum of all positive integers n such that n squared plus twelve n minus two thousand is prime."
    ]

    def _mock_embed(texts: list[str] | Any) -> np.ndarray:
        vecs = []
        for t in texts:
            if "eggs" in t or "semantically identical" in t:
                vecs.append([1.0, 0.0, 0.0])
            elif "two thousand is prime" in t:
                vecs.append([0.0, 1.0, 0.0])
            else:
                vecs.append([0.0, 0.0, 1.0])
        return np.array(vecs, dtype=np.float32)

    decontam = BenchmarkDecontaminator(
        {"gsm8k": bench_gsm8k, "math500": bench_math500},
        ngram_size=13,
        embedding_threshold=0.90,
        embed_fn=_mock_embed,
    )

    # Exact 13-gram overlap with GSM8K
    contaminated_13 = (
        "Bonus question: Janet's ducks lay sixteen eggs per day and she eats three for breakfast every morning "
        "how much does she sell?"
    )
    # Only 6-gram overlap -> should pass 13-gram check (and distinct embedding)
    safe_short_overlap = "Compute the sum of all positive integers k where k is smaller than ten."
    # Paraphrase caught by embedding similarity
    paraphrase_embed = "This problem is semantically identical to the first benchmark item."

    records = [
        CleanedRecord("c1", "src", "stage1", False, contaminated_13, "18", []),
        CleanedRecord("ok", "src", "stage1", False, safe_short_overlap, "45", []),
        CleanedRecord("emb", "src", "stage1", False, paraphrase_embed, "18", []),
    ]
    stats = StageFunnelStats()
    clean = decontam.decontaminate(records, stats)

    assert [r.sample_id for r in clean] == ["ok"]
    assert stats.removed_decontam_ngram == 1
    assert stats.removed_decontam_embedding == 1
    assert stats.removed_decontam_by_benchmark["gsm8k"] == 2


def test_clean_and_decontaminate_pipeline_ablation_and_report(tmp_path: Path) -> None:
    env = EnvSettings(gemini_api_key="dummy-key", gdrive_root=str(tmp_path / "gdrive"))
    cfg = load_data_config("configs/data.yaml", env=env)
    cfg.splits.output_formats = ["jsonl"]
    cfg.splits.val_ratio = 0.1
    cfg.splits.replay_ratio = 0.15

    good_solution = (
        "<think>\n"
        "Вычислим значение линейного выражения пошагово и проверим подстановкой результата.\n"
        "</think>\nОтвет: \\boxed{14}"
    )

    math_samples: list[RawMathSample] = []
    # 17 valid distinct stage1 samples
    for i in range(17):
        math_samples.append(
            RawMathSample(
                sample_id=f"s1_{i}",
                problem=f"Задача номер {i}: найдите значение выражения 2 * 7 + {i} - {i} при данных условиях.",
                solution=good_solution,
                ground_truth="14",
                source="openr1",
                stage="stage1",
            )
        )
    # 1 wrong answer + 1 loop + 1 contaminated (MATH-500 13-gram)
    math_samples.append(
        RawMathSample(
            sample_id="s1_wrong",
            problem="Задача с неверным ответом: найдите значение 2 + 2 в натуральных числах.",
            solution="<think>\nСложим два числа: два плюс два даёт пять по ошибке.\n</think>\nОтвет: \\boxed{5}",
            ground_truth="4",
            source="openr1",
            stage="stage1",
        )
    )
    math_samples.append(
        RawMathSample(
            sample_id="s1_loop",
            problem="Задача с зацикливанием: найдите значение 10 + 4 в десятичной системе.",
            solution="<think>\n" + ("Повторяем один и тот же шаг вычисления снова. " * 6) + "\n</think>\nОтвет: \\boxed{14}",
            ground_truth="14",
            source="openr1",
            stage="stage1",
        )
    )
    bench_problem = "Find the value of x such that three x plus seven equals twenty two in algebra."
    math_samples.append(
        RawMathSample(
            sample_id="s1_contam",
            problem=f"Warmup: {bench_problem}",
            solution=good_solution,
            ground_truth="14",
            source="openr1",
            stage="stage1",
        )
    )
    # Stage 2 samples
    for i in range(5):
        math_samples.append(
            RawMathSample(
                sample_id=f"s2_{i}",
                problem=f"Сложная олимпиадная задача #{i}: докажите и найдите сумму корней уравнения.",
                solution=good_solution,
                ground_truth="14",
                source="limo",
                stage="stage2",
            )
        )

    replay_samples = [
        ReplayInstructionSample(
            sample_id=f"tulu_{i}",
            messages=[
                {"role": "user", "content": f"Write a short summary about topic #{i}."},
                {"role": "assistant", "content": f"Summary for topic #{i}."},
            ],
        )
        for i in range(10)
    ]

    out_dir = tmp_path / "processed"
    report = run_cleaning_pipeline(
        cfg,
        math_samples=math_samples,
        replay_samples=replay_samples,
        benchmarks={"math500": [bench_problem], "gsm8k": []},
        output_dir=out_dir,
    )

    s1 = report["stages"]["stage1"]
    assert s1["raw_loaded"] == 20
    assert s1["rejected_wrong_answer"] == 1
    assert s1["rejected_repetition_loop"] == 1
    assert s1["removed_decontam_ngram"] == 1
    assert s1["after_decontamination"] == 17
    assert s1["train_no_replay_count"] == 15
    assert s1["val_math_count"] == 2
    assert s1["replay_added_count"] == 3  # round(15 * 0.15 / 0.85) == 3
    assert s1["train_with_replay_count"] == 18

    assert (out_dir / "sft_stage1_train.jsonl").exists()
    assert (out_dir / "sft_stage1_no_replay_train.jsonl").exists()
    assert (out_dir / "data_pipeline_report.json").exists()

    with_replay_rows = [
        json.loads(line)
        for line in (out_dir / "sft_stage1_train.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    no_replay_rows = [
        json.loads(line)
        for line in (out_dir / "sft_stage1_no_replay_train.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert sum(1 for r in with_replay_rows if r["is_replay"]) == 3
    assert sum(1 for r in no_replay_rows if r["is_replay"]) == 0


def test_distill_rag_limit_5_and_resume(tmp_path: Path) -> None:
    env = EnvSettings(gemini_api_key="dummy-key", gdrive_root=str(tmp_path / "gdrive"))
    cfg = load_data_config("configs/data.yaml", env=env)
    tasks = build_distillation_tasks(num_examples=5, distractor_ratio=0.4, seed=42)
    assert len(tasks) == 5
    modes = {t.mode for t in tasks}
    assert modes == {"relevant", "noisy"}

    class _MockLLM:
        def __init__(self) -> None:
            self.calls: list[str] = []

        async def generate_structured(
            self,
            messages: list[dict[str, str]],
            response_model: type[DistilledRAGOutput],
            **_kwargs: Any,
        ) -> DistilledRAGOutput:
            user_msg = messages[-1]["content"]
            # Extract problem & gt from user message
            for t in tasks:
                if t.problem in user_msg:
                    self.calls.append(t.example_id)
                    if t.mode == "relevant":
                        return response_model(
                            thinking=(
                                f"Используем из контекста утверждение «{t.relevant_theorem_title}». "
                                "Подставляя данные задачи в формулу, получаем искомый результат."
                            ),
                            final_answer=t.ground_truth,
                            cited_theorem_title=t.relevant_theorem_title,
                            used_context=True,
                        )
                    return response_model(
                        thinking=(
                            "Приведённые в контексте фрагменты являются шумом и не относятся к задаче. "
                            "Игнорируем их и решаем задачу напрямую из первых принципов."
                        ),
                        final_answer=t.ground_truth,
                        cited_theorem_title=None,
                        used_context=False,
                    )
            raise AssertionError("Unknown task prompt")

    out_jsonl = tmp_path / "distilled_rag.jsonl"
    # Pre-seed 1 completed ID to verify resume skips it
    out_jsonl.write_text(
        json.dumps({"example_id": tasks[0].example_id, "mode": tasks[0].mode}) + "\n",
        encoding="utf-8",
    )
    assert load_completed_ids(out_jsonl) == {tasks[0].example_id}

    mock_llm = _MockLLM()

    async def _fast_sleep(_sec: float) -> None:
        return None

    stats = asyncio.run(
        run_rag_distillation(
            tasks,
            out_jsonl,
            llm_client=mock_llm,  # type: ignore[arg-type]
            data_cfg=cfg,
            rpm_limit=100,
            max_concurrency=2,
            resume=True,
            sleep_fn=_fast_sleep,
        )
    )

    assert stats.resumed_skipped == 1
    assert stats.attempted == 4
    assert stats.succeeded == 4
    assert len(mock_llm.calls) == 4
    assert tasks[0].example_id not in mock_llm.calls
    assert len(load_completed_ids(out_jsonl)) == 5


def test_async_rate_limiter_enforces_rpm_window() -> None:
    now = [0.0]
    sleeps: list[float] = []

    def _clock() -> float:
        return now[0]

    async def _sleep(dt: float) -> None:
        sleeps.append(dt)
        now[0] += dt

    async def _run() -> None:
        limiter = AsyncRateLimiter(rpm_limit=2, window_seconds=10.0, clock=_clock, sleep_fn=_sleep)
        await limiter.acquire()
        await limiter.acquire()
        await limiter.acquire()  # 3rd request must wait until t=10.0

    asyncio.run(_run())
    assert len(sleeps) == 1
    assert sleeps[0] >= 10.0


def test_distill_rag_vllm_selection_r1_parse_and_resume(tmp_path: Path) -> None:
    assert select_teacher_model(40.0) == MODEL_LARGE_40GB
    assert select_teacher_model(24.0) == MODEL_SMALL_24GB
    assert select_teacher_model(24.0, explicit_model="custom/model") == "custom/model"

    env = EnvSettings(gemini_api_key="dummy-key", gdrive_root=str(tmp_path / "gdrive"))
    cfg = load_data_config("configs/data.yaml", env=env)
    tasks = build_distillation_tasks(num_examples=5, distractor_ratio=0.4, seed=42)

    # Test R1 prefilled <think> output (starts without <think>, has </think> + \boxed)
    rel_task = next(t for t in tasks if t.mode == "relevant")
    r1_out = (
        f"Используем теорему «{rel_task.relevant_theorem_title}» и подставляем данные.\n"
        "</think>\n"
        f"Ответ: \\boxed{{{rel_task.ground_truth}}}"
    )
    parsed = parse_and_verify_vllm_output(r1_out, rel_task, cfg)
    assert parsed is not None
    assert parsed["teacher_backend"] == "vllm"
    assert parsed["used_context"] is True

    out_jsonl = tmp_path / "vllm_distilled.jsonl"
    out_jsonl.write_text(
        json.dumps({"example_id": tasks[0].example_id, "mode": tasks[0].mode}) + "\n",
        encoding="utf-8",
    )

    def _fake_gen(batch_msgs: list[list[dict[str, str]]]) -> list[str]:
        replies = []
        for msgs in batch_msgs:
            user_text = msgs[-1]["content"]
            matched = next(t for t in tasks if t.problem in user_text)
            if matched.mode == "relevant":
                replies.append(
                    f"<think>\nОпираемся на {matched.relevant_theorem_title} для решения.\n</think>\n"
                    f"Ответ: \\boxed{{{matched.ground_truth}}}"
                )
            else:
                replies.append(
                    "<think>\nКонтекст является шумом, решаем напрямую.\n</think>\n"
                    f"Ответ: \\boxed{{{matched.ground_truth}}}"
                )
        return replies

    stats = run_vllm_distillation(
        tasks,
        out_jsonl,
        data_cfg=cfg,
        target_count=4,
        batch_size=2,
        resume=True,
        generate_batch_fn=_fake_gen,
    )
    assert stats.resumed_skipped == 1
    assert stats.succeeded == 3
    assert len(load_completed_ids(out_jsonl)) == 4
