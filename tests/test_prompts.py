"""Unit tests for unified reasoning and RAG prompt templates & parsers."""

from __future__ import annotations

from src.utils.prompts import (
    build_rag_messages,
    build_reasoning_messages,
    extract_boxed_answer,
    extract_think,
    format_assistant_response,
    format_sft_example,
    validate_reasoning_format,
)


def test_build_reasoning_messages_contains_format_tags() -> None:
    msgs = build_reasoning_messages("Найдите 2 + 2.")
    assert len(msgs) == 2
    assert msgs[0]["role"] == "system"
    assert "<think>" in msgs[0]["content"]
    assert "Ответ: \\boxed{...}" in msgs[0]["content"]
    assert msgs[1]["role"] == "user"
    assert "Найдите 2 + 2." in msgs[1]["content"]


def test_build_rag_messages_includes_context_and_noise_instruction() -> None:
    docs = [
        {"title": "Теорема Пифагора", "text": "a^2 + b^2 = c^2"},
        {"title": "Шум", "text": "Случайная нерелевантная заметка о погоде."},
    ]
    msgs = build_rag_messages("Найдите гипотенузу при катетах 3 и 4.", docs)
    assert len(msgs) == 2
    assert "<context>" in msgs[0]["content"]
    assert "Игнорируй" in msgs[0]["content"]
    assert "<context>" in msgs[1]["content"]
    assert "</context>" in msgs[1]["content"]
    assert "Теорема Пифагора" in msgs[1]["content"]
    assert "a^2 + b^2 = c^2" in msgs[1]["content"]


def test_extract_boxed_answer_handles_nested_braces_and_multiple_boxes() -> None:
    text = (
        "<think>\nПромежуточно получаем \\boxed{10}, но уточняем дробь.\n</think>\n"
        "Ответ: \\boxed{\\frac{1}{2}}"
    )
    assert extract_think(text) == "Промежуточно получаем \\boxed{10}, но уточняем дробь."
    assert extract_boxed_answer(text) == "\\frac{1}{2}"
    assert validate_reasoning_format(text) is True


def test_format_sft_example_and_validation() -> None:
    msgs = format_sft_example(
        problem="Решите x + 3 = 7.",
        thinking="Вычтем 3 из обеих частей: x = 4.",
        final_answer="4",
    )
    assert len(msgs) == 3
    assert msgs[-1]["role"] == "assistant"
    assert msgs[-1]["content"] == format_assistant_response(
        "Вычтем 3 из обеих частей: x = 4.", "4"
    )
    assert validate_reasoning_format(msgs[-1]["content"]) is True
    assert validate_reasoning_format("Ответ: \\boxed{4}") is False
    assert validate_reasoning_format("<think></think>\nОтвет: \\boxed{4}") is False
