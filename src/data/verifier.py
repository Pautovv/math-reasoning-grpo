"""Mathematical answer extraction, algebraic equivalence verification, and trace validation."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import sympy
from math_verify import parse as mv_parse
from math_verify import verify as mv_verify
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

if TYPE_CHECKING:
    from src.utils.config import FilteringConfig

_SYMPY_TRANSFORMS = standard_transformations + (
    implicit_multiplication_application,
    convert_xor,
)

_THINK_OPEN = "<think>"
_THINK_CLOSE = "</think>"
_ANSWER_PREFIX = "Ответ:"

_WHITESPACE_RE = re.compile(r"\s+")
_TOKEN_RE = re.compile(r"[A-Za-zА-Яа-яЁё0-9]+|\\[A-Za-z]+")
_SENTENCE_SPLIT_RE = re.compile(r"(?:\n+|(?<=[.!?])\s+)")
_VAR_ASSIGN_RE = re.compile(r"^[A-Za-z](?:_[A-Za-z0-9{}]+)?\s*=\s*(.+)$")


@dataclass(frozen=True)
class VerificationOutcome:
    """Result of algebraic/numeric equivalence check between prediction and ground truth."""

    is_equivalent: bool
    method: Literal["exact", "math_verify", "sympy", "failed"]
    predicted_norm: str
    ground_truth_norm: str
    error: str | None = None


@dataclass(frozen=True)
class RepetitionResult:
    """Result of repetition / infinite-loop detection on a reasoning trace."""

    has_loop: bool
    reason: str | None = None
    max_ngram_repeats: int = 0
    repeated_ratio: float = 0.0


@dataclass(frozen=True)
class ThinkStructureResult:
    """Result of validating `<think>...</think>` and final answer structure."""

    is_valid: bool
    think_content: str | None = None
    after_think: str | None = None
    error: str | None = None


@dataclass(frozen=True)
class TraceVerificationReport:
    """End-to-end verification report for a generated or dataset reasoning trace."""

    passed: bool
    extracted_answer: str | None
    structure: ThinkStructureResult
    repetition: RepetitionResult
    math_outcome: VerificationOutcome | None
    rejection_reason: str | None = None


def extract_last_boxed(text: str) -> str | None:
    """Extract the content of the last `\\boxed{...}` block, supporting nested and escaped braces."""
    marker = "\\boxed{"
    last_idx = text.rfind(marker)
    if last_idx == -1:
        return None

    idx = last_idx + len(marker)
    depth = 1
    chars: list[str] = []

    while idx < len(text) and depth > 0:
        ch = text[idx]
        # Respect escaped braces (`\{`, `\}`) as literal characters without changing brace depth.
        if ch == "\\" and idx + 1 < len(text) and text[idx + 1] in ("{", "}"):
            chars.append(text[idx : idx + 2])
            idx += 2
            continue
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
    result = "".join(chars).strip()
    return result if result else None


def normalize_math_expr(expr: str) -> str:
    """Normalize LaTeX/math delimiters and whitespace for comparison."""
    cleaned = expr.strip()

    # Unwrap outer $...$, $$...$$, \(...\), \[...\]
    for left, right in (("$$", "$$"), ("$", "$"), ("\\(", "\\)"), ("\\[", "\\]")):
        if cleaned.startswith(left) and cleaned.endswith(right) and len(cleaned) > len(left) + len(right):
            cleaned = cleaned[len(left) : -len(right)].strip()

    cleaned = cleaned.replace("\\left", "").replace("\\right", "")
    cleaned = cleaned.replace("\\,", "").replace("\\!", "").replace("\\;", "").replace("\\:", "")
    cleaned = cleaned.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    cleaned = cleaned.rstrip(".,;")
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    return cleaned


def _strip_single_var_lhs(expr: str) -> str:
    match = _VAR_ASSIGN_RE.match(expr)
    if match:
        return match.group(1).strip()
    return expr


def _parse_with_sympy(expr: str) -> Any | None:
    """Attempt parsing a normalized LaTeX or plain-text math expression into a SymPy object."""
    normalized = _strip_single_var_lhs(normalize_math_expr(expr))
    if not normalized:
        return None

    # First try latex2sympy2_extended (available alongside math-verify)
    try:
        from latex2sympy2_extended import latex2sympy

        parsed = latex2sympy(normalized)
        if parsed is not None:
            return parsed
    except Exception:
        pass

    # Fallback to SymPy's Python-like math parser
    py_like = (
        normalized.replace("\\cdot", "*")
        .replace("\\times", "*")
        .replace("\\pi", "pi")
        .replace("\\infty", "oo")
    )
    try:
        return parse_expr(py_like, transformations=_SYMPY_TRANSFORMS, evaluate=True)
    except Exception:
        return None


def _sympy_equivalent(pred_expr: str, gold_expr: str) -> bool:
    """Check algebraic or high-precision numeric equivalence using SymPy."""
    pred_sym = _parse_with_sympy(pred_expr)
    gold_sym = _parse_with_sympy(gold_expr)
    if pred_sym is None or gold_sym is None:
        return False

    try:
        if pred_sym == gold_sym:
            return True
        if isinstance(pred_sym, (list, tuple)) and isinstance(gold_sym, (list, tuple)):
            if len(pred_sym) != len(gold_sym):
                return False
            return all(
                sympy.simplify(sympy.sympify(a) - sympy.sympify(b)) == 0
                for a, b in zip(pred_sym, gold_sym, strict=True)
            )
        diff = sympy.simplify(sympy.sympify(gold_sym) - sympy.sympify(pred_sym))
        if diff == 0:
            return True
        if getattr(diff, "free_symbols", None):
            # Symbolic difference didn't simplify to 0; try expand + factor
            if sympy.simplify(sympy.expand(diff)) == 0:
                return True
            return False
        num_diff = complex(sympy.N(diff, 15))
        return abs(num_diff) < 1e-9
    except Exception:
        return False


def verify_math_equivalence(
    predicted: str,
    ground_truth: str,
    *,
    timeout_seconds: int = 5,
) -> VerificationOutcome:
    """Verify mathematical equivalence using exact match, `math-verify`, and `sympy` fallback."""
    pred_norm = normalize_math_expr(predicted)
    gold_norm = normalize_math_expr(ground_truth)

    if not pred_norm or not gold_norm:
        return VerificationOutcome(
            is_equivalent=False,
            method="failed",
            predicted_norm=pred_norm,
            ground_truth_norm=gold_norm,
            error="Empty expression",
        )

    pred_cmp = _strip_single_var_lhs(pred_norm)
    gold_cmp = _strip_single_var_lhs(gold_norm)

    # 1. Fast normalized exact match
    if pred_norm == gold_norm or pred_cmp == gold_cmp:
        return VerificationOutcome(
            is_equivalent=True,
            method="exact",
            predicted_norm=pred_norm,
            ground_truth_norm=gold_norm,
        )

    # 2. Primary check via math-verify (wrap in $...$ so LaTeX extracts reliably)
    mv_error: str | None = None
    try:
        parsed_gold = mv_parse(f"${gold_cmp}$", parsing_timeout=timeout_seconds)
        parsed_pred = mv_parse(f"${pred_cmp}$", parsing_timeout=timeout_seconds)
        if parsed_gold and parsed_pred and mv_verify(parsed_gold, parsed_pred, timeout_seconds=timeout_seconds):
            return VerificationOutcome(
                is_equivalent=True,
                method="math_verify",
                predicted_norm=pred_norm,
                ground_truth_norm=gold_norm,
            )
    except Exception as exc:
        mv_error = f"math_verify error: {exc}"

    # 3. Fallback via SymPy
    try:
        if _sympy_equivalent(pred_cmp, gold_cmp):
            return VerificationOutcome(
                is_equivalent=True,
                method="sympy",
                predicted_norm=pred_norm,
                ground_truth_norm=gold_norm,
                error=mv_error,
            )
    except Exception as exc:
        err = f"{mv_error}; sympy error: {exc}" if mv_error else f"sympy error: {exc}"
        return VerificationOutcome(
            is_equivalent=False,
            method="failed",
            predicted_norm=pred_norm,
            ground_truth_norm=gold_norm,
            error=err,
        )

    return VerificationOutcome(
        is_equivalent=False,
        method="failed",
        predicted_norm=pred_norm,
        ground_truth_norm=gold_norm,
        error=mv_error,
    )


def detect_repetition_loop(
    text: str,
    *,
    ngram_size: int = 8,
    max_repeats: int = 4,
    max_repeat_ratio: float = 0.35,
    min_phrase_chars: int = 24,
    max_phrase_repeats: int = 3,
) -> RepetitionResult:
    """Detect degenerate n-gram or phrase repetition loops in reasoning traces."""
    stripped = text.strip()
    if not stripped:
        return RepetitionResult(has_loop=False)

    # 1. Check repeated non-trivial sentences or lines
    segments = [
        _WHITESPACE_RE.sub(" ", seg.strip().lower())
        for seg in _SENTENCE_SPLIT_RE.split(stripped)
        if len(seg.strip()) >= min_phrase_chars
    ]
    if segments:
        seg_counts = Counter(segments)
        top_seg, top_seg_count = seg_counts.most_common(1)[0]
        if top_seg_count >= max_phrase_repeats:
            return RepetitionResult(
                has_loop=True,
                reason=f"repeated_phrase ({top_seg_count}x): {top_seg[:60]}",
                max_ngram_repeats=top_seg_count,
                repeated_ratio=round(top_seg_count / len(segments), 4),
            )

    # 2. Check n-gram frequency & repeated n-gram ratio over tokens
    tokens = _TOKEN_RE.findall(stripped.lower())
    if len(tokens) < ngram_size * 2:
        return RepetitionResult(has_loop=False)

    ngrams = [tuple(tokens[i : i + ngram_size]) for i in range(len(tokens) - ngram_size + 1)]
    counts = Counter(ngrams)
    top_ngram, top_count = counts.most_common(1)[0]
    repeated_occurrences = sum(c - 1 for c in counts.values() if c > 1)
    repeated_ratio = repeated_occurrences / len(ngrams)

    if top_count >= max_repeats:
        return RepetitionResult(
            has_loop=True,
            reason=f"repeated_{ngram_size}gram ({top_count}x): {' '.join(top_ngram)}",
            max_ngram_repeats=top_count,
            repeated_ratio=round(repeated_ratio, 4),
        )

    if len(ngrams) >= 24 and repeated_ratio > max_repeat_ratio:
        return RepetitionResult(
            has_loop=True,
            reason=f"high_ngram_repetition_ratio ({repeated_ratio:.2f} > {max_repeat_ratio:.2f})",
            max_ngram_repeats=top_count,
            repeated_ratio=round(repeated_ratio, 4),
        )

    return RepetitionResult(
        has_loop=False,
        max_ngram_repeats=top_count,
        repeated_ratio=round(repeated_ratio, 4),
    )


def validate_think_structure(
    text: str,
    *,
    min_think_chars: int = 20,
    require_answer_prefix: bool = False,
) -> ThinkStructureResult:
    """Validate single well-formed `<think>...</think>` block followed by `\\boxed{...}`."""
    open_count = text.count(_THINK_OPEN)
    close_count = text.count(_THINK_CLOSE)

    if open_count != 1 or close_count != 1:
        return ThinkStructureResult(
            is_valid=False,
            error=f"Expected exactly 1 <think> and 1 </think>, got {open_count} and {close_count}",
        )

    start_idx = text.find(_THINK_OPEN)
    end_idx = text.find(_THINK_CLOSE)
    if end_idx <= start_idx:
        return ThinkStructureResult(
            is_valid=False,
            error="</think> appears before <think>",
        )

    think_content = text[start_idx + len(_THINK_OPEN) : end_idx].strip()
    if len(think_content) < min_think_chars:
        return ThinkStructureResult(
            is_valid=False,
            think_content=think_content,
            error=f"Think content too short ({len(think_content)} < {min_think_chars} chars)",
        )

    after_think = text[end_idx + len(_THINK_CLOSE) :].strip()
    if not after_think:
        return ThinkStructureResult(
            is_valid=False,
            think_content=think_content,
            after_think=after_think,
            error="Missing final answer after </think>",
        )

    if require_answer_prefix and _ANSWER_PREFIX not in after_think:
        return ThinkStructureResult(
            is_valid=False,
            think_content=think_content,
            after_think=after_think,
            error=f"Missing '{_ANSWER_PREFIX}' prefix after </think>",
        )

    if extract_last_boxed(after_think) is None:
        return ThinkStructureResult(
            is_valid=False,
            think_content=think_content,
            after_think=after_think,
            error="Missing valid \\boxed{...} answer after </think>",
        )

    return ThinkStructureResult(
        is_valid=True,
        think_content=think_content,
        after_think=after_think,
    )


def verify_trace(
    trace: str,
    ground_truth: str,
    *,
    require_answer_prefix: bool = False,
    require_think_structure: bool = True,
    filtering_cfg: FilteringConfig | None = None,
) -> TraceVerificationReport:
    """Run full verification: `<think>` structure, repetition check, `\\boxed{}` extraction, and math equivalence."""
    min_think_chars = filtering_cfg.min_think_chars if filtering_cfg else 20
    ngram_size = filtering_cfg.repetition_ngram_size if filtering_cfg else 8
    max_repeats = filtering_cfg.repetition_max_repeats if filtering_cfg else 4
    max_ratio = filtering_cfg.repetition_max_ratio if filtering_cfg else 0.35

    structure = validate_think_structure(
        trace,
        min_think_chars=min_think_chars,
        require_answer_prefix=require_answer_prefix,
    )
    if require_think_structure and not structure.is_valid:
        return TraceVerificationReport(
            passed=False,
            extracted_answer=extract_last_boxed(trace),
            structure=structure,
            repetition=RepetitionResult(has_loop=False),
            math_outcome=None,
            rejection_reason="invalid_think_structure",
        )

    text_for_loop = structure.think_content if structure.think_content else trace
    repetition = detect_repetition_loop(
        text_for_loop,
        ngram_size=ngram_size,
        max_repeats=max_repeats,
        max_repeat_ratio=max_ratio,
    )
    if repetition.has_loop:
        return TraceVerificationReport(
            passed=False,
            extracted_answer=extract_last_boxed(trace),
            structure=structure,
            repetition=repetition,
            math_outcome=None,
            rejection_reason="repetition_loop",
        )

    search_region = structure.after_think if structure.after_think else trace
    extracted = extract_last_boxed(search_region) or extract_last_boxed(trace)
    if extracted is None:
        return TraceVerificationReport(
            passed=False,
            extracted_answer=None,
            structure=structure,
            repetition=repetition,
            math_outcome=None,
            rejection_reason="missing_boxed",
        )

    math_outcome = verify_math_equivalence(extracted, ground_truth)
    if not math_outcome.is_equivalent:
        return TraceVerificationReport(
            passed=False,
            extracted_answer=extracted,
            structure=structure,
            repetition=repetition,
            math_outcome=math_outcome,
            rejection_reason="wrong_answer",
        )

    return TraceVerificationReport(
        passed=True,
        extracted_answer=extracted,
        structure=structure,
        repetition=repetition,
        math_outcome=math_outcome,
    )
