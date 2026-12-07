"""Async RAG teacher distillation over Google AI Studio (`GeminiLLMClient`) with resume."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import random
import time
from collections import deque
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from src.data.verifier import verify_trace
from src.utils.config import DataConfig, EnvSettings, load_data_config, load_env
from src.utils.llm_client import GeminiLLMClient
from src.utils.prompts import (
    RAG_DISTILLATION_SYSTEM_PROMPT,
    build_rag_messages,
    format_assistant_response,
    format_context_block,
    format_sft_example,
)

logger = logging.getLogger(__name__)

SleepFn = Callable[[float], Awaitable[None]]
ClockFn = Callable[[], float]


DEFAULT_THEOREM_BANK: list[dict[str, str]] = [
    {
        "id": "thm_pythagoras",
        "topic": "geometry",
        "title": "Теорема Пифагора",
        "text": "В прямоугольном треугольнике с катетами a, b и гипотенузой c выполняется равенство a^2 + b^2 = c^2.",
        "source": "geometry_core",
    },
    {
        "id": "thm_vieta",
        "topic": "algebra",
        "title": "Теорема Виета",
        "text": "Для квадратного уравнения x^2 + px + q = 0 сумма корней равна -p, а произведение корней равно q.",
        "source": "algebra_core",
    },
    {
        "id": "thm_am_gm",
        "topic": "inequalities",
        "title": "Неравенство Коши (AM-GM)",
        "text": "Для любых положительных чисел a, b >= 0 выполняется (a + b)/2 >= sqrt(ab), равенство достигается при a = b.",
        "source": "inequalities_core",
    },
    {
        "id": "thm_fermat_little",
        "topic": "number_theory",
        "title": "Малая теорема Ферма",
        "text": "Если p — простое число и a не делится на p, то a^(p-1) ≡ 1 (mod p).",
        "source": "number_theory_core",
    },
    {
        "id": "thm_arithmetic_sum",
        "topic": "sequences",
        "title": "Сумма арифметической прогрессии",
        "text": "Сумма первых n членов арифметической прогрессии равна S_n = n * (a_1 + a_n) / 2.",
        "source": "sequences_core",
    },
    {
        "id": "thm_combinations",
        "topic": "combinatorics",
        "title": "Биномиальные коэффициенты",
        "text": "Число сочетаний из n элементов по k вычисляется как C(n, k) = n! / (k! * (n - k)!).",
        "source": "combinatorics_core",
    },
    {
        "id": "thm_triangle_area_heron",
        "topic": "geometry",
        "title": "Формула Герона",
        "text": "Площадь треугольника со сторонами a, b, c и полупериметром s = (a+b+c)/2 равна sqrt(s(s-a)(s-b)(s-c)).",
        "source": "geometry_core",
    },
    {
        "id": "thm_geometric_series",
        "topic": "sequences",
        "title": "Бесконечно убывающая геометрическая прогрессия",
        "text": "При |q| < 1 сумма бесконечно убывающей геометрической прогрессии равна S = b_1 / (1 - q).",
        "source": "sequences_core",
    },
]

DEFAULT_SEED_PROBLEMS: list[dict[str, str]] = [
    {
        "id": "seed_001",
        "topic": "geometry",
        "theorem_id": "thm_pythagoras",
        "problem": "Катеты прямоугольного треугольника равны 5 и 12. Найдите длину гипотенузы.",
        "ground_truth": "13",
    },
    {
        "id": "seed_002",
        "topic": "algebra",
        "theorem_id": "thm_vieta",
        "problem": "Найдите сумму квадратов корней уравнения x^2 - 7x + 10 = 0.",
        "ground_truth": "29",
    },
    {
        "id": "seed_003",
        "topic": "inequalities",
        "theorem_id": "thm_am_gm",
        "problem": "Найдите минимальное значение выражения x + 9/x при x > 0.",
        "ground_truth": "6",
    },
    {
        "id": "seed_004",
        "topic": "number_theory",
        "theorem_id": "thm_fermat_little",
        "problem": "Найдите остаток от деления 2^100 на 7.",
        "ground_truth": "2",
    },
    {
        "id": "seed_005",
        "topic": "sequences",
        "theorem_id": "thm_arithmetic_sum",
        "problem": "Найдите сумму всех целых чисел от 1 до 50 включительно.",
        "ground_truth": "1275",
    },
    {
        "id": "seed_006",
        "topic": "combinatorics",
        "theorem_id": "thm_combinations",
        "problem": "Сколькими способами можно выбрать комитет из 3 человек из группы в 8 человек?",
        "ground_truth": "56",
    },
    {
        "id": "seed_007",
        "topic": "sequences",
        "theorem_id": "thm_geometric_series",
        "problem": "Вычислите сумму бесконечного ряда 1 + 1/3 + 1/9 + 1/27 + ...",
        "ground_truth": "\\frac{3}{2}",
    },
]


class DistilledRAGOutput(BaseModel):
    """Structured JSON output returned by the teacher Gemini model."""

    thinking: str = Field(min_length=20)
    final_answer: str = Field(min_length=1)
    cited_theorem_title: str | None = None
    used_context: bool


@dataclass(frozen=True)
class DistillationTask:
    """Single RAG distillation task (either `relevant` or `noisy` context)."""

    example_id: str
    problem: str
    ground_truth: str
    mode: Literal["relevant", "noisy"]
    context_docs: list[dict[str, str]]
    relevant_theorem_title: str | None = None


@dataclass
class DistillationStats:
    """Counters summarizing a RAG distillation run."""

    requested: int = 0
    resumed_skipped: int = 0
    attempted: int = 0
    succeeded: int = 0
    relevant_succeeded: int = 0
    noisy_succeeded: int = 0
    rejected_verification: int = 0
    rejected_grounding: int = 0
    failed_llm: int = 0
    output_path: str = ""
    errors: list[str] = field(default_factory=list)


class AsyncRateLimiter:
    """Sliding-window requests-per-minute (RPM) rate limiter for free-tier Gemini API."""

    def __init__(
        self,
        rpm_limit: int,
        *,
        window_seconds: float = 60.0,
        clock: ClockFn | None = None,
        sleep_fn: SleepFn | None = None,
    ) -> None:
        if rpm_limit < 1:
            raise ValueError("rpm_limit must be >= 1")
        self.rpm_limit = rpm_limit
        self.window_seconds = window_seconds
        self._clock: ClockFn = clock or time.monotonic
        self._sleep: SleepFn = sleep_fn or asyncio.sleep
        self._timestamps: deque[float] = deque()
        self._last_acquire: float | None = None
        self._min_interval: float = (
            (self.window_seconds / self.rpm_limit) * 0.85 if self.window_seconds >= 30.0 else 0.0
        )
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        """Wait until a request slot is free inside the sliding RPM window (with smooth pacing)."""
        while True:
            async with self._lock:
                now = self._clock()
                cutoff = now - self.window_seconds
                while self._timestamps and self._timestamps[0] <= cutoff:
                    self._timestamps.popleft()

                spacing_wait = 0.0
                if self._min_interval > 0.0 and self._last_acquire is not None:
                    elapsed = now - self._last_acquire
                    if elapsed < self._min_interval:
                        spacing_wait = self._min_interval - elapsed

                if len(self._timestamps) < self.rpm_limit and spacing_wait <= 0.0:
                    self._timestamps.append(now)
                    self._last_acquire = now
                    return

                window_wait = (
                    max(0.01, (self._timestamps[0] + self.window_seconds) - now)
                    if len(self._timestamps) >= self.rpm_limit
                    else 0.0
                )
                wait_for = max(spacing_wait, window_wait, 0.01)

            await self._sleep(wait_for)


def load_completed_ids(output_path: str | Path) -> set[str]:
    """Read already-saved `example_id` values from an existing JSONL file for resume."""
    path = Path(output_path)
    if not path.exists():
        return set()

    completed: set[str] = set()
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError:
                logger.warning("Skipping truncated/corrupt JSONL line during resume in %s", path)
                continue
            ex_id = record.get("example_id")
            if isinstance(ex_id, str) and ex_id:
                completed.add(ex_id)
    return completed


def _load_jsonl_records(path: str | Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if stripped:
                records.append(json.loads(stripped))
    return records


def build_distillation_tasks(
    problems: Sequence[dict[str, Any]] | None = None,
    corpus: Sequence[dict[str, Any]] | None = None,
    *,
    num_examples: int = 2500,
    distractor_ratio: float = 0.4,
    max_context_docs: int = 5,
    seed: int = 42,
) -> list[DistillationTask]:
    """Assemble balanced `relevant` and `noisy` RAG distillation tasks."""
    rng = random.Random(seed)
    source_problems = list(problems) if problems else list(DEFAULT_SEED_PROBLEMS)
    source_corpus = list(corpus) if corpus else list(DEFAULT_THEOREM_BANK)

    if not source_problems:
        raise ValueError("Problem list for RAG distillation cannot be empty")
    if not source_corpus:
        raise ValueError("Theorem corpus for RAG distillation cannot be empty")

    corpus_by_id = {str(doc.get("id", idx)): doc for idx, doc in enumerate(source_corpus)}
    corpus_by_topic: dict[str, list[dict[str, Any]]] = {}
    for doc in source_corpus:
        topic = str(doc.get("topic") or "general")
        corpus_by_topic.setdefault(topic, []).append(doc)

    target_count = min(num_examples, len(source_problems)) if problems else min(num_examples, len(source_problems))
    tasks: list[DistillationTask] = []

    for idx in range(target_count):
        item = source_problems[idx]
        ex_id = str(item.get("id") or f"rag_{idx:05d}")
        problem_text = str(item.get("problem") or item.get("question") or "").strip()
        gt = str(item.get("ground_truth") or item.get("answer") or "").strip()
        topic = str(item.get("topic") or "general")
        theorem_id = item.get("theorem_id")

        if not problem_text or not gt:
            continue

        is_noisy = rng.random() < distractor_ratio
        relevant_doc: dict[str, Any] | None = None
        if theorem_id and str(theorem_id) in corpus_by_id:
            relevant_doc = corpus_by_id[str(theorem_id)]
        elif topic in corpus_by_topic and corpus_by_topic[topic]:
            relevant_doc = corpus_by_topic[topic][0]

        if not is_noisy and relevant_doc is None:
            is_noisy = True

        distractors = [
            doc
            for doc in source_corpus
            if doc is not relevant_doc and str(doc.get("topic") or "") != topic
        ]
        if not distractors:
            distractors = [doc for doc in source_corpus if doc is not relevant_doc]

        rng.shuffle(distractors)

        if is_noisy:
            selected = distractors[:max_context_docs]
            docs_payload = [
                {
                    "title": str(d.get("title") or "Заметка"),
                    "text": str(d.get("text") or d.get("content") or ""),
                    "source": str(d.get("source") or "corpus"),
                }
                for d in selected
            ]
            tasks.append(
                DistillationTask(
                    example_id=ex_id,
                    problem=problem_text,
                    ground_truth=gt,
                    mode="noisy",
                    context_docs=docs_payload,
                    relevant_theorem_title=None,
                )
            )
        else:
            assert relevant_doc is not None
            n_distractors = max(0, max_context_docs - 1)
            selected = [relevant_doc, *distractors[:n_distractors]]
            # Keep deterministic or shuffled placement inside context
            docs_payload = [
                {
                    "title": str(d.get("title") or "Теорема"),
                    "text": str(d.get("text") or d.get("content") or ""),
                    "source": str(d.get("source") or "corpus"),
                }
                for d in selected
            ]
            tasks.append(
                DistillationTask(
                    example_id=ex_id,
                    problem=problem_text,
                    ground_truth=gt,
                    mode="relevant",
                    context_docs=docs_payload,
                    relevant_theorem_title=str(relevant_doc.get("title") or ""),
                )
            )

    return tasks


def _build_teacher_messages(task: DistillationTask) -> list[dict[str, str]]:
    """Build teacher prompt for Gemini distillation enforcing explicit citation or noise rejection."""
    context_block = format_context_block(task.context_docs)
    if task.mode == "relevant":
        mode_instruction = (
            f"Режим: РЕЛЕВАНТНЫЙ КОНТЕКСТ.\n"
            f"Внутри <context>...</context> есть полезная теорема ({task.relevant_theorem_title}). "
            "Внутри поля `thinking` обязательно явно сошлись на название этой теоремы и примени её для вывода ответа. "
            "Игнорируй посторонние фрагменты. Установи `used_context: true`."
        )
    else:
        mode_instruction = (
            "Режим: ШУМОВОЙ КОНТЕКСТ (DISTRACTORS ONLY).\n"
            "Фрагменты внутри <context>...</context> НЕ относятся к этой задаче. "
            "Явно отметь в начале или по ходу `thinking`, что контекст не релевантен, "
            "проигнорируй его и реши задачу самостоятельно из первых принципов. "
            "Установи `used_context: false` и `cited_theorem_title: null`."
        )

    user_prompt = (
        f"{context_block}\n\n"
        f"Задача:\n{task.problem}\n\n"
        f"Эталонный ответ для самопроверки корректности рассуждения: {task.ground_truth}\n"
        f"{mode_instruction}\n"
        "Поле `final_answer` должно содержать только ответ в LaTeX/числовом виде (без `Ответ:` и без лишнего текста)."
    )
    return [
        {"role": "system", "content": RAG_DISTILLATION_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]


def _check_theorem_citation(thinking: str, relevant_title: str | None) -> bool:
    """Verify that `<think>` references the relevant theorem or its key words."""
    if not relevant_title:
        return True
    lowered = thinking.lower()
    title_lower = relevant_title.lower().strip()
    if title_lower in lowered:
        return True
    keywords = [w for w in title_lower.replace("(", " ").replace(")", " ").split() if len(w) >= 4]
    return any(kw in lowered for kw in keywords)


async def distill_single_task(
    task: DistillationTask,
    llm_client: GeminiLLMClient,
    rate_limiter: AsyncRateLimiter,
    *,
    temperature: float = 0.2,
    data_cfg: DataConfig | None = None,
) -> dict[str, Any] | None:
    """Distill and verify one RAG example; returns JSONL record dict or None on rejection."""
    await rate_limiter.acquire()
    messages = _build_teacher_messages(task)
    parsed = await llm_client.generate_structured(
        messages,
        DistilledRAGOutput,
        temperature=temperature,
        max_tokens=2048,
    )

    assistant_text = format_assistant_response(parsed.thinking, parsed.final_answer)
    verification = verify_trace(
        assistant_text,
        task.ground_truth,
        require_answer_prefix=True,
        filtering_cfg=data_cfg.filtering if data_cfg else None,
    )
    if not verification.passed:
        logger.info("Rejected distilled %s: %s", task.example_id, verification.rejection_reason)
        return None

    if task.mode == "relevant":
        if not parsed.used_context or not _check_theorem_citation(
            parsed.thinking, task.relevant_theorem_title
        ):
            logger.info("Rejected distilled %s: missing theorem citation", task.example_id)
            return None
    else:
        if parsed.used_context:
            logger.info("Rejected distilled %s: falsely claimed noisy context usage", task.example_id)
            return None

    sft_messages = format_sft_example(
        problem=task.problem,
        thinking=parsed.thinking,
        final_answer=verification.extracted_answer or parsed.final_answer,
        context=task.context_docs,
    )
    # Keep prompts aligned with build_rag_messages
    _ = build_rag_messages(task.problem, task.context_docs)

    return {
        "example_id": task.example_id,
        "mode": task.mode,
        "problem": task.problem,
        "ground_truth": task.ground_truth,
        "predicted_answer": verification.extracted_answer or parsed.final_answer,
        "relevant_theorem_title": task.relevant_theorem_title,
        "cited_theorem_title": parsed.cited_theorem_title,
        "used_context": parsed.used_context,
        "context_docs": task.context_docs,
        "messages": sft_messages,
        "verification_method": verification.math_outcome.method if verification.math_outcome else None,
    }


async def run_rag_distillation(
    tasks: Sequence[DistillationTask],
    output_path: str | Path,
    *,
    llm_client: GeminiLLMClient | None = None,
    env: EnvSettings | None = None,
    data_cfg: DataConfig | None = None,
    rpm_limit: int | None = None,
    max_concurrency: int | None = None,
    temperature: float | None = None,
    target_count: int | None = None,
    resume: bool = True,
    clock: ClockFn | None = None,
    sleep_fn: SleepFn | None = None,
) -> DistillationStats:
    """Run async RAG distillation with RPM limiting, semaphore concurrency, and JSONL resume."""
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    cfg = data_cfg or load_data_config()
    eff_rpm = rpm_limit or cfg.rag_distillation.rpm_limit
    eff_concurrency = max_concurrency or cfg.rag_distillation.max_concurrency
    eff_temp = temperature if temperature is not None else cfg.rag_distillation.temperature

    completed_ids = load_completed_ids(out_file) if resume else set()
    pending = [t for t in tasks if t.example_id not in completed_ids]

    stats = DistillationStats(
        requested=len(tasks),
        resumed_skipped=len(tasks) - len(pending),
        output_path=str(out_file),
    )
    if not pending or (target_count is not None and len(completed_ids) >= target_count):
        return stats

    owns_client = llm_client is None
    active_client = llm_client or GeminiLLMClient(
        env=env or load_env(),
        max_concurrency=eff_concurrency,
        sleep_fn=sleep_fn,
    )
    limiter = AsyncRateLimiter(eff_rpm, clock=clock, sleep_fn=sleep_fn)
    write_lock = asyncio.Lock()
    stop_event = asyncio.Event()
    queue: asyncio.Queue[DistillationTask] = asyncio.Queue()
    for t in pending:
        queue.put_nowait(t)

    file_mode = "a" if resume and out_file.exists() else "w"
    try:
        with out_file.open(file_mode, encoding="utf-8") as fh:

            async def _worker() -> None:
                while not stop_event.is_set():
                    try:
                        task = queue.get_nowait()
                    except asyncio.QueueEmpty:
                        return
                    try:
                        if stop_event.is_set():
                            return
                        stats.attempted += 1
                        try:
                            record = await distill_single_task(
                                task,
                                active_client,
                                limiter,
                                temperature=eff_temp,
                                data_cfg=cfg,
                            )
                        except Exception as exc:
                            stats.failed_llm += 1
                            stats.errors.append(f"{task.example_id}: {exc}")
                            logger.warning("LLM distillation failed for %s: %s", task.example_id, exc)
                            continue

                        if record is None:
                            stats.rejected_verification += 1
                            continue

                        async with write_lock:
                            if target_count is not None and (len(completed_ids) + stats.succeeded) >= target_count:
                                stop_event.set()
                                continue
                            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                            fh.flush()
                            stats.succeeded += 1
                            if task.mode == "relevant":
                                stats.relevant_succeeded += 1
                            else:
                                stats.noisy_succeeded += 1
                            if target_count is not None and (len(completed_ids) + stats.succeeded) >= target_count:
                                stop_event.set()
                    finally:
                        queue.task_done()

            await asyncio.gather(*(_worker() for _ in range(eff_concurrency)))
    finally:
        if owns_client:
            await active_client.aclose()

    return stats


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.data.distill_rag",
        description="Async Gemini RAG trace distillation with RPM limiter and JSONL resume.",
    )
    parser.add_argument("--config", default="configs/data.yaml", help="Path to data.yaml config.")
    parser.add_argument("--input-file", default=None, help="Optional JSONL file of math problems.")
    parser.add_argument("--corpus-file", default=None, help="Optional JSONL file of theorems.")
    parser.add_argument("--output-file", default=None, help="Override JSONL output path.")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of examples (e.g. 5).")
    parser.add_argument("--target-count", type=int, default=None, help="Stop once output JSONL reaches N examples.")
    parser.add_argument("--rpm", type=int, default=None, help="Override RPM rate limit.")
    parser.add_argument("--concurrency", type=int, default=None, help="Override async concurrency.")
    parser.add_argument("--no-resume", action="store_true", help="Overwrite output JSONL instead of resuming.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args = _build_parser().parse_args(list(argv) if argv is not None else None)

    env = load_env()
    data_cfg = load_data_config(args.config, env=env)
    problems = _load_jsonl_records(args.input_file) if args.input_file else None
    corpus = _load_jsonl_records(args.corpus_file) if args.corpus_file else None

    target_n = args.limit if args.limit is not None else data_cfg.rag_distillation.num_examples
    output_path = args.output_file or data_cfg.rag_distillation.output_file

    tasks = build_distillation_tasks(
        problems=problems,
        corpus=corpus,
        num_examples=target_n,
        distractor_ratio=data_cfg.rag_distillation.distractor_ratio,
        max_context_docs=data_cfg.rag_distillation.max_context_docs,
        seed=data_cfg.seed,
    )
    stats = asyncio.run(
        run_rag_distillation(
            tasks,
            output_path,
            env=env,
            data_cfg=data_cfg,
            rpm_limit=args.rpm,
            max_concurrency=args.concurrency,
            target_count=args.target_count,
            resume=not args.no_resume,
        )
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
                "failed_llm": stats.failed_llm,
                "output_path": stats.output_path,
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
