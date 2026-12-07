"""Unified prompt templates and response parsers for reasoning and RAG modes."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"
CONTEXT_OPEN = "<context>"
CONTEXT_CLOSE = "</context>"
ANSWER_PREFIX = "Ответ:"

REASONING_SYSTEM_PROMPT = (
    "Ты — экспертный математический ассистент.\n"
    "Решай задачу последовательно и строго проверяй каждый шаг.\n"
    "Весь ход рассуждений помещай строго внутрь тегов <think>...</think>.\n"
    "После закрывающего тега </think> укажи только финальный ответ строго в формате:\n"
    "Ответ: \\boxed{...}"
)

RAG_SYSTEM_PROMPT = (
    "Ты — экспертный математический ассистент с доступом к базе теорем и формул.\n"
    "Во входном сообщении может присутствовать блок <context>...</context> с извлечёнными "
    "утверждениями, теоремами и леммами.\n"
    "Правила работы с контекстом:\n"
    "1. Опирайся только на релевантные задаче теоремы и факты из <context>...</context>.\n"
    "2. Игнорируй нерелевантные, шумные или отвлекающие фрагменты контекста.\n"
    "3. Если ни один фрагмент контекста не подходит, решай задачу самостоятельно из первых принципов.\n"
    "Весь ход рассуждений помещай строго внутрь тегов <think>...</think>, а затем выведи "
    "финальный ответ строго в формате:\n"
    "Ответ: \\boxed{...}"
)

RAG_DISTILLATION_SYSTEM_PROMPT = (
    "Ты — математик-методист, создающий эталонные обучающие траектории для RAG-модели.\n"
    "Дан блок <context>...</context>, содержащий как полезные теоремы, так и возможный шум (distractors), "
    "а также математическая задача.\n"
    "Сформируй подробное пошаговое рассуждение в тегах <think>...</think>, которое:\n"
    "- явно опирается на релевантные теоремы из контекста (если они полезны),\n"
    "- игнорирует отвлекающие и нерелевантные фрагменты,\n"
    "- завершается точным ответом после </think> в формате: Ответ: \\boxed{...}"
)

_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)


def format_context_block(documents: Sequence[str | Mapping[str, Any]]) -> str:
    """Format retrieved theorem/document snippets into a `<context>...</context>` block."""
    if not documents:
        return f"{CONTEXT_OPEN}\n[Контекст отсутствует]\n{CONTEXT_CLOSE}"

    lines: list[str] = []
    for idx, doc in enumerate(documents, start=1):
        if isinstance(doc, str):
            body = doc.strip()
            lines.append(f"[{idx}] {body}")
        else:
            title = str(doc.get("title") or doc.get("theorem") or "").strip()
            text = str(doc.get("text") or doc.get("content") or "").strip()
            source = str(doc.get("source") or "").strip()
            header_parts = [f"[{idx}]"]
            if title:
                header_parts.append(title)
            if source:
                header_parts.append(f"({source})")
            header = " ".join(header_parts)
            lines.append(f"{header}: {text}" if text else header)

    joined = "\n\n".join(lines)
    return f"{CONTEXT_OPEN}\n{joined}\n{CONTEXT_CLOSE}"


def build_reasoning_messages(
    problem: str,
    *,
    system_prompt: str | None = None,
) -> list[dict[str, str]]:
    """Build chat messages for standard math reasoning without RAG context."""
    return [
        {"role": "system", "content": system_prompt or REASONING_SYSTEM_PROMPT},
        {"role": "user", "content": f"Задача:\n{problem.strip()}"},
    ]


def build_rag_messages(
    problem: str,
    context: str | Sequence[str | Mapping[str, Any]],
    *,
    system_prompt: str | None = None,
) -> list[dict[str, str]]:
    """Build chat messages for RAG mode with `<context>...</context>` and distractor resistance."""
    if isinstance(context, str):
        stripped = context.strip()
        if stripped.startswith(CONTEXT_OPEN) and stripped.endswith(CONTEXT_CLOSE):
            context_block = stripped
        else:
            context_block = f"{CONTEXT_OPEN}\n{stripped}\n{CONTEXT_CLOSE}"
    else:
        context_block = format_context_block(context)

    user_content = f"{context_block}\n\nЗадача:\n{problem.strip()}"
    return [
        {"role": "system", "content": system_prompt or RAG_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def format_assistant_response(thinking: str, final_answer: str) -> str:
    """Format canonical assistant target `<think>...</think>\\nОтвет: \\boxed{...}`."""
    clean_think = thinking.strip()
    clean_answer = final_answer.strip()
    if clean_answer.startswith("\\boxed{") and clean_answer.endswith("}"):
        boxed = clean_answer
    else:
        boxed = f"\\boxed{{{clean_answer}}}"
    return f"{THINK_OPEN}\n{clean_think}\n{THINK_CLOSE}\n{ANSWER_PREFIX} {boxed}"


def format_sft_example(
    problem: str,
    thinking: str,
    final_answer: str,
    *,
    context: str | Sequence[str | Mapping[str, Any]] | None = None,
) -> list[dict[str, str]]:
    """Build full `[system, user, assistant]` chat trajectory for SFT."""
    if context is None:
        messages = build_reasoning_messages(problem)
    else:
        messages = build_rag_messages(problem, context)
    messages.append(
        {"role": "assistant", "content": format_assistant_response(thinking, final_answer)}
    )
    return messages


def extract_think(text: str) -> str | None:
    """Extract inner reasoning trace from `<think>...</think>`."""
    match = _THINK_RE.search(text)
    if not match:
        return None
    return match.group(1).strip()


def extract_boxed_answer(text: str) -> str | None:
    """Extract the last brace-balanced `\\boxed{...}` expression from model output."""
    marker = "\\boxed{"
    last_idx = text.rfind(marker)
    if last_idx == -1:
        return None

    idx = last_idx + len(marker)
    depth = 1
    chars: list[str] = []
    while idx < len(text) and depth > 0:
        ch = text[idx]
        if ch == "{":
            depth += 1
            chars.append(ch)
        elif ch == "}":
            depth -= 1
            if depth > 0:
                chars.append(ch)
        else:
            chars.append(ch)
        idx += 1

    if depth != 0:
        return None
    return "".join(chars).strip()


def validate_reasoning_format(text: str) -> bool:
    """Check strict format compliance: non-empty `<think>...</think>` followed by `Ответ: \\boxed{...}`."""
    match = _THINK_RE.search(text)
    if not match or not match.group(1).strip():
        return False
    after_think = text[match.end() :].strip()
    if ANSWER_PREFIX not in after_think:
        return False
    return extract_boxed_answer(after_think) is not None
