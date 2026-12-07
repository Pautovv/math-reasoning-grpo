"""TRL-compatible reward functions for mathematical reasoning GRPO / Dr. GRPO training."""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

from src.data.verifier import (
    detect_repetition_loop,
    extract_last_boxed,
    verify_math_equivalence,
)

if TYPE_CHECKING:
    from src.utils.config import GRPOConfig

_STRICT_FORMAT_RE = re.compile(r"^\s*<think>(?P<think>.*?)</think>(?P<after>.*)$", re.DOTALL)


def _extract_completion_text(completion: Any) -> str:
    """Normalize either raw string completion or TRL chat completion `[{'role': ..., 'content': ...}]`."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, Sequence) and completion:
        last_turn = completion[-1]
        if isinstance(last_turn, dict):
            return str(last_turn.get("content", ""))
    if isinstance(completion, dict):
        return str(completion.get("content", ""))
    return str(completion or "")


def _resolve_ground_truths(
    n: int,
    answer: Sequence[Any] | Any | None = None,
    ground_truth: Sequence[Any] | Any | None = None,
    solution: Sequence[Any] | Any | None = None,
) -> list[str]:
    """Resolve per-completion ground-truth strings from TRL dataset columns."""
    raw = answer if answer is not None else (ground_truth if ground_truth is not None else solution)
    if raw is None:
        return [""] * n
    if isinstance(raw, str):
        return [raw] * n
    if isinstance(raw, Sequence):
        values = [str(x or "") for x in raw]
        if len(values) == n:
            return values
        if len(values) == 1:
            return values * n
        # Fallback if padded/mismatched
        return [values[i % len(values)] for i in range(n)] if values else [""] * n
    return [str(raw)] * n


def accuracy_reward(
    completions: Sequence[Any],
    *,
    prompts: Sequence[Any] | None = None,
    answer: Sequence[Any] | Any | None = None,
    ground_truth: Sequence[Any] | Any | None = None,
    solution: Sequence[Any] | Any | None = None,
    reward_weight: float = 1.0,
    **kwargs: Any,
) -> list[float]:
    """Score algebraic equivalence of the last `\\boxed{...}` answer (`1.0` or `0.0`)."""
    _ = prompts, kwargs
    texts = [_extract_completion_text(c) for c in completions]
    golds = _resolve_ground_truths(len(texts), answer=answer, ground_truth=ground_truth, solution=solution)

    scores: list[float] = []
    for text, gold in zip(texts, golds, strict=True):
        pred = extract_last_boxed(text)
        if pred is None or not gold.strip():
            scores.append(0.0)
            continue
        outcome = verify_math_equivalence(pred, gold)
        scores.append(float(reward_weight) if outcome.is_equivalent else 0.0)
    return scores


def format_reward(
    completions: Sequence[Any],
    *,
    prompts: Sequence[Any] | None = None,
    reward_value: float = 0.2,
    **kwargs: Any,
) -> list[float]:
    """Enforce strict `<think>...</think>` followed by a single `\\boxed{...}` strictly after `</think>`."""
    _ = prompts, kwargs
    scores: list[float] = []
    for comp in completions:
        text = _extract_completion_text(comp)
        if text.count("<think>") != 1 or text.count("</think>") != 1:
            scores.append(0.0)
            continue

        match = _STRICT_FORMAT_RE.match(text)
        if not match:
            scores.append(0.0)
            continue

        think_body = match.group("think")
        after_body = match.group("after")
        if not think_body.strip():
            scores.append(0.0)
            continue
        if "\\boxed{" in think_body:
            scores.append(0.0)
            continue
        if after_body.count("\\boxed{") != 1 or extract_last_boxed(after_body) is None:
            scores.append(0.0)
            continue

        scores.append(float(reward_value))
    return scores


def _estimate_token_count(text: str, tokenizer: Any | None = None) -> int:
    if tokenizer is not None:
        try:
            return len(tokenizer.encode(text, add_special_tokens=False))
        except Exception:
            pass
    return max(len(text.split()), len(text) // 4)


def length_repetition_penalty(
    completions: Sequence[Any],
    *,
    prompts: Sequence[Any] | None = None,
    soft_token_limit: int = 1536,
    hard_token_limit: int = 2048,
    max_penalty: float = 0.3,
    ngram_size: int = 8,
    max_repeats: int = 4,
    max_repeat_ratio: float = 0.35,
    tokenizer: Any | None = None,
    **kwargs: Any,
) -> list[float]:
    """Compute soft anti-bloat and anti-loop penalty in `[-max_penalty, 0.0]` (`[-0.3, 0.0]`)."""
    _ = prompts, kwargs
    penalties: list[float] = []
    span = max(1, hard_token_limit - soft_token_limit)

    for comp in completions:
        text = _extract_completion_text(comp)
        tok_count = _estimate_token_count(text, tokenizer=tokenizer)

        len_pen = 0.0
        if tok_count > soft_token_limit:
            if tok_count <= hard_token_limit:
                len_pen = -0.15 * ((tok_count - soft_token_limit) / span)
            else:
                overflow_ratio = min(1.0, (tok_count - hard_token_limit) / span)
                len_pen = -0.15 - (0.15 * overflow_ratio)

        rep = detect_repetition_loop(
            text,
            ngram_size=ngram_size,
            max_repeats=max_repeats,
            max_repeat_ratio=max_repeat_ratio,
        )
        rep_pen = 0.0
        if rep.has_loop:
            rep_pen = -max_penalty if rep.max_ngram_repeats >= max_repeats + 2 else -0.25
        elif rep.repeated_ratio > 0.15:
            rep_pen = -0.15 * min(1.0, (rep.repeated_ratio - 0.15) / 0.20)

        total = max(-float(max_penalty), min(0.0, len_pen + rep_pen))
        penalties.append(round(total, 6))

    return penalties


def get_grpo_reward_funcs(
    cfg: GRPOConfig | None = None,
    *,
    tokenizer: Any | None = None,
) -> list[Callable[..., list[float]]]:
    """Build configured reward callables preserving function names for TRL W&B logging."""
    acc_w = cfg.rewards.accuracy if cfg else 1.0
    fmt_w = cfg.rewards.format_strict if cfg else 0.2
    len_w = cfg.rewards.length_penalty if cfg else 0.3
    soft_lim = cfg.rewards.soft_token_limit if cfg else 1536
    hard_lim = cfg.rewards.hard_token_limit if cfg else 2048

    def accuracy_reward_fn(completions: Sequence[Any], **kwargs: Any) -> list[float]:
        return accuracy_reward(completions, reward_weight=acc_w, **kwargs)

    def format_reward_fn(completions: Sequence[Any], **kwargs: Any) -> list[float]:
        return format_reward(completions, reward_value=fmt_w, **kwargs)

    def length_repetition_penalty_fn(completions: Sequence[Any], **kwargs: Any) -> list[float]:
        return length_repetition_penalty(
            completions,
            soft_token_limit=soft_lim,
            hard_token_limit=hard_lim,
            max_penalty=len_w,
            tokenizer=tokenizer,
            **kwargs,
        )

    accuracy_reward_fn.__name__ = "accuracy_reward"
    format_reward_fn.__name__ = "format_reward"
    length_repetition_penalty_fn.__name__ = "length_repetition_penalty"
    return [accuracy_reward_fn, format_reward_fn, length_repetition_penalty_fn]
