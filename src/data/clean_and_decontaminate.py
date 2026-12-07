"""Stage 1 data engineering: loading, rejection sampling, MinHash LSH dedup, decontamination & replay mixing."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import logging
import random
import re
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from datasketch import MinHash, MinHashLSH

from src.data.verifier import extract_last_boxed, verify_trace
from src.utils.config import DataConfig, DataSourceSpec, FilteringConfig, load_data_config, load_env
from src.utils.prompts import (
    THINK_CLOSE,
    THINK_OPEN,
    build_reasoning_messages,
    format_assistant_response,
    format_sft_example,
)

logger = logging.getLogger(__name__)

_NORM_SPACE_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"[a-zа-яё0-9]+")

EmbedFn = Callable[[Sequence[str]], np.ndarray]


@dataclass(frozen=True)
class RawMathSample:
    """Normalized math reasoning sample prior to filtering."""

    sample_id: str
    problem: str
    solution: str
    ground_truth: str
    source: str
    stage: str


@dataclass(frozen=True)
class ReplayInstructionSample:
    """Normalized general-instruction sample (e.g. Tulu-3) for replay buffer mixing."""

    sample_id: str
    messages: list[dict[str, str]]
    source: str = "tulu3_replay"


@dataclass(frozen=True)
class CleanedRecord:
    """Verified, deduplicated, and decontaminated SFT record."""

    sample_id: str
    source: str
    stage: str
    is_replay: bool
    problem: str
    ground_truth: str | None
    messages: list[dict[str, str]]
    verification_method: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "source": self.source,
            "stage": self.stage,
            "is_replay": self.is_replay,
            "problem": self.problem,
            "ground_truth": self.ground_truth,
            "messages": self.messages,
            "verification_method": self.verification_method,
        }


@dataclass
class StageFunnelStats:
    """Counts at every filtering stage for a single split (stage1 or stage2)."""

    raw_loaded: int = 0
    rejected_length: int = 0
    rejected_invalid_think_structure: int = 0
    rejected_repetition_loop: int = 0
    rejected_missing_boxed: int = 0
    rejected_wrong_answer: int = 0
    after_rejection_sampling: int = 0
    removed_minhash_duplicates: int = 0
    after_minhash_dedup: int = 0
    removed_decontam_ngram: int = 0
    removed_decontam_embedding: int = 0
    removed_decontam_by_benchmark: dict[str, int] = field(default_factory=dict)
    after_decontamination: int = 0
    train_math_count: int = 0
    val_math_count: int = 0
    replay_added_count: int = 0
    train_with_replay_count: int = 0
    train_no_replay_count: int = 0


def _normalize_text(text: str) -> str:
    return _NORM_SPACE_RE.sub(" ", text.lower()).strip()


def _tokenize_words(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


def ensure_canonical_math_trace(solution: str, ground_truth: str) -> str:
    """Ensure a raw solution uses `<think>...</think>\\nОтвет: \\boxed{...}` format."""
    stripped = solution.strip()
    if THINK_OPEN in stripped and THINK_CLOSE in stripped:
        end_idx = stripped.find(THINK_CLOSE)
        think_inner = stripped[stripped.find(THINK_OPEN) + len(THINK_OPEN) : end_idx].strip()
        after_think = stripped[end_idx + len(THINK_CLOSE) :].strip()
        ans = extract_last_boxed(after_think) or extract_last_boxed(stripped) or ground_truth.strip()
        return format_assistant_response(think_inner, ans)

    ans = extract_last_boxed(stripped) or ground_truth.strip()
    return format_assistant_response(stripped, ans)


def _extract_gsm8k_answer(raw_answer: str) -> tuple[str, str]:
    """Split GSM8K `rationale\\n#### final_number` into `(rationale, final_answer)`."""
    if "####" in raw_answer:
        rationale, final_part = raw_answer.rsplit("####", 1)
        return rationale.strip(), final_part.strip()
    return raw_answer.strip(), (extract_last_boxed(raw_answer) or "").strip()


def _map_hf_math_row(row: dict[str, Any], spec: DataSourceSpec, idx: int) -> RawMathSample | None:
    """Normalize heterogeneous HF dataset rows (OpenR1-Math-220k, NuminaMath, LIMO, GSM8K)."""
    problem = str(
        row.get("problem")
        or row.get("question")
        or row.get("prompt")
        or row.get("query")
        or ""
    ).strip()
    if not problem:
        return None

    solution = ""
    ground_truth = str(row.get("answer") or row.get("expected_answer") or "").strip()

    # OpenR1-Math-220k often stores a list of reasoning `generations` and `solution`
    generations = row.get("generations")
    if isinstance(generations, list) and generations:
        solution = str(generations[0] or "").strip()
    if not solution:
        solution = str(
            row.get("solution")
            or row.get("reasoning")
            or row.get("response")
            or row.get("cot")
            or ""
        ).strip()

    if not solution and "answer" in row and "####" in str(row["answer"]):
        solution, ground_truth = _extract_gsm8k_answer(str(row["answer"]))

    if not ground_truth:
        ground_truth = extract_last_boxed(solution) or ""

    if not solution or not ground_truth:
        return None

    sample_id = str(row.get("id") or row.get("uuid") or f"{spec.name}_{idx:07d}")
    return RawMathSample(
        sample_id=sample_id,
        problem=problem,
        solution=solution,
        ground_truth=ground_truth,
        source=spec.name,
        stage=spec.stage,
    )


def load_hf_math_sources(specs: Sequence[DataSourceSpec]) -> list[RawMathSample]:
    """Lazy-load HuggingFace math datasets according to `configs/data.yaml`."""
    from datasets import load_dataset

    samples: list[RawMathSample] = []
    for spec in specs:
        if spec.stage not in ("stage1", "stage2"):
            continue
        ds = load_dataset(spec.hf_dataset, spec.subset, split=spec.split, streaming=True)
        if spec.skip_samples > 0:
            ds = ds.skip(spec.skip_samples)
        count = 0
        for idx, row in enumerate(ds, start=spec.skip_samples):
            sample = _map_hf_math_row(dict(row), spec, idx)
            if sample is not None:
                samples.append(sample)
                count += 1
            if spec.max_samples is not None and count >= spec.max_samples:
                break
        logger.info("Loaded %d samples from %s (%s)", count, spec.hf_dataset, spec.stage)
    return samples


def load_hf_replay_source(specs: Sequence[DataSourceSpec]) -> list[ReplayInstructionSample]:
    """Lazy-load general instruction replay buffer (e.g. `allenai/tulu-3-sft-mixture`)."""
    from datasets import load_dataset

    samples: list[ReplayInstructionSample] = []
    for spec in specs:
        if spec.stage != "replay":
            continue
        ds = load_dataset(spec.hf_dataset, spec.subset, split=spec.split, streaming=True)
        count = 0
        for idx, row in enumerate(ds):
            raw_msgs = row.get("messages")
            if not isinstance(raw_msgs, list) or len(raw_msgs) < 2:
                continue
            normalized_msgs = [
                {"role": str(m.get("role", "user")), "content": str(m.get("content", ""))}
                for m in raw_msgs
                if isinstance(m, dict) and m.get("content")
            ]
            if len(normalized_msgs) < 2:
                continue
            samples.append(
                ReplayInstructionSample(
                    sample_id=str(row.get("id") or f"{spec.name}_{idx:07d}"),
                    messages=normalized_msgs,
                    source=spec.name,
                )
            )
            count += 1
            if spec.max_samples is not None and count >= spec.max_samples:
                break
        logger.info("Loaded %d replay samples from %s", count, spec.hf_dataset)
    return samples


def load_hf_eval_benchmarks(
    benchmark_names: Sequence[str],
) -> dict[str, list[str]]:
    """Lazy-load evaluation benchmark prompts (MATH-500, GSM8K, AIME24) for decontamination."""
    from datasets import load_dataset

    registry: dict[str, tuple[str, str | None, str, tuple[str, ...]]] = {
        "gsm8k": ("openai/gsm8k", "main", "test", ("question", "problem")),
        "math500": ("HuggingFaceH4/MATH-500", None, "test", ("problem", "question")),
        "aime24": ("Maxwell-Jia/AIME_2024", None, "train", ("Problem", "problem", "question")),
    }
    out: dict[str, list[str]] = {}
    for name in benchmark_names:
        key = name.lower()
        if key not in registry:
            continue
        dataset_id, subset, split, fields = registry[key]
        ds = load_dataset(dataset_id, subset, split=split)
        texts: list[str] = []
        for row in ds:
            for field_name in fields:
                val = row.get(field_name)
                if isinstance(val, str) and val.strip():
                    texts.append(val.strip())
                    break
        out[key] = texts
        logger.info("Loaded %d benchmark texts for decontamination (%s)", len(texts), key)
    return out


def load_jsonl_math_samples(path: str | Path, *, source: str = "local", stage: str = "stage1") -> list[RawMathSample]:
    """Load `RawMathSample` records from a local JSONL file."""
    samples: list[RawMathSample] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            problem = str(row.get("problem") or row.get("question") or "").strip()
            solution = str(row.get("solution") or row.get("response") or "").strip()
            gt = str(row.get("ground_truth") or row.get("answer") or "").strip()
            if not gt and solution:
                gt = extract_last_boxed(solution) or ""
            if problem and solution and gt:
                samples.append(
                    RawMathSample(
                        sample_id=str(row.get("sample_id") or row.get("id") or f"{source}_{idx:06d}"),
                        problem=problem,
                        solution=solution,
                        ground_truth=gt,
                        source=str(row.get("source") or source),
                        stage=str(row.get("stage") or stage),
                    )
                )
    return samples


def load_jsonl_replay_samples(path: str | Path) -> list[ReplayInstructionSample]:
    """Load `ReplayInstructionSample` records from a local JSONL file."""
    samples: list[ReplayInstructionSample] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            msgs = row.get("messages")
            if isinstance(msgs, list) and len(msgs) >= 2:
                samples.append(
                    ReplayInstructionSample(
                        sample_id=str(row.get("sample_id") or row.get("id") or f"replay_{idx:06d}"),
                        messages=[{"role": str(m["role"]), "content": str(m["content"])} for m in msgs],
                        source=str(row.get("source") or "tulu3_replay"),
                    )
                )
    return samples


def run_rejection_sampling(
    samples: Sequence[RawMathSample],
    filtering_cfg: FilteringConfig,
    stats: StageFunnelStats,
) -> list[CleanedRecord]:
    """Filter raw math traces via length bounds, `<think>` structure, loop check & math verification."""
    stats.raw_loaded += len(samples)
    accepted: list[CleanedRecord] = []

    for sample in samples:
        if not (filtering_cfg.min_question_chars <= len(sample.problem) <= filtering_cfg.max_question_chars):
            stats.rejected_length += 1
            continue
        if not (filtering_cfg.min_solution_chars <= len(sample.solution) <= filtering_cfg.max_solution_chars):
            stats.rejected_length += 1
            continue

        canonical_assistant = ensure_canonical_math_trace(sample.solution, sample.ground_truth)
        report = verify_trace(
            canonical_assistant,
            sample.ground_truth,
            require_answer_prefix=True,
            filtering_cfg=filtering_cfg,
        )
        if not report.passed:
            reason = report.rejection_reason
            if reason == "invalid_think_structure":
                stats.rejected_invalid_think_structure += 1
            elif reason == "repetition_loop":
                stats.rejected_repetition_loop += 1
            elif reason == "missing_boxed":
                stats.rejected_missing_boxed += 1
            else:
                stats.rejected_wrong_answer += 1
            continue

        think_text = report.structure.think_content or ""
        final_ans = report.extracted_answer or sample.ground_truth
        messages = format_sft_example(sample.problem, think_text, final_ans)
        accepted.append(
            CleanedRecord(
                sample_id=sample.sample_id,
                source=sample.source,
                stage=sample.stage,
                is_replay=False,
                problem=sample.problem,
                ground_truth=sample.ground_truth,
                messages=messages,
                verification_method=report.math_outcome.method if report.math_outcome else None,
            )
        )

    stats.after_rejection_sampling = len(accepted)
    return accepted


class MinHashDeduplicator:
    """Near-duplicate text deduplicator backed by `datasketch.MinHash` + `MinHashLSH`."""

    def __init__(
        self,
        *,
        num_perm: int = 128,
        jaccard_threshold: float = 0.85,
        ngram_size: int = 5,
    ) -> None:
        self.num_perm = num_perm
        self.jaccard_threshold = jaccard_threshold
        self.ngram_size = ngram_size

    def _make_minhash(self, text: str) -> MinHash:
        tokens = _tokenize_words(text)
        if not tokens:
            tokens = [text.strip().lower()]

        if len(tokens) < self.ngram_size:
            shingles = {" ".join(tokens)}
        else:
            shingles = {
                " ".join(tokens[i : i + self.ngram_size])
                for i in range(len(tokens) - self.ngram_size + 1)
            }

        mh = MinHash(num_perm=self.num_perm)
        for sh in shingles:
            mh.update(sh.encode("utf-8"))
        return mh

    def deduplicate(self, records: Sequence[CleanedRecord]) -> tuple[list[CleanedRecord], int]:
        """Return `(kept_records, removed_count)` removing near-duplicates above `jaccard_threshold`."""
        lsh = MinHashLSH(threshold=self.jaccard_threshold, num_perm=self.num_perm)
        kept: list[CleanedRecord] = []
        removed = 0

        for idx, rec in enumerate(records):
            mh = self._make_minhash(rec.problem)
            if lsh.query(mh):
                removed += 1
                continue
            key = f"{idx}:{hashlib.blake2b(rec.sample_id.encode('utf-8'), digest_size=6).hexdigest()}"
            lsh.insert(key, mh)
            kept.append(rec)

        return kept, removed


class BenchmarkDecontaminator:
    """N-gram overlap (13-gram) and optional embedding cosine similarity decontaminator."""

    def __init__(
        self,
        benchmarks: dict[str, Sequence[str]],
        *,
        ngram_size: int = 13,
        embedding_threshold: float | None = 0.90,
        embed_fn: EmbedFn | None = None,
    ) -> None:
        self.ngram_size = ngram_size
        self.embedding_threshold = embedding_threshold
        self.embed_fn = embed_fn

        self._ngram_index: dict[tuple[str, ...], str] = {}
        self._short_exact_index: dict[str, str] = {}
        self._benchmark_names: list[str] = []
        self._benchmark_texts: list[str] = []
        self._benchmark_text_owners: list[str] = []

        for bench_name, texts in benchmarks.items():
            self._benchmark_names.append(bench_name)
            for txt in texts:
                norm = _normalize_text(txt)
                if not norm:
                    continue
                self._benchmark_texts.append(txt)
                self._benchmark_text_owners.append(bench_name)
                tokens = _tokenize_words(norm)
                if len(tokens) < self.ngram_size:
                    self._short_exact_index.setdefault(norm, bench_name)
                else:
                    for i in range(len(tokens) - self.ngram_size + 1):
                        ng = tuple(tokens[i : i + self.ngram_size])
                        self._ngram_index.setdefault(ng, bench_name)

        self._bench_embeddings: np.ndarray | None = None
        if self.embed_fn is not None and self.embedding_threshold is not None and self._benchmark_texts:
            raw_emb = np.asarray(self.embed_fn(self._benchmark_texts), dtype=np.float32)
            self._bench_embeddings = self._l2_normalize(raw_emb)

    @staticmethod
    def _l2_normalize(mat: np.ndarray) -> np.ndarray:
        if mat.ndim == 1:
            mat = mat.reshape(1, -1)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms = np.where(norms == 0.0, 1.0, norms)
        return mat / norms

    def find_ngram_match(self, text: str) -> str | None:
        """Return matching benchmark name if `text` has a 13-gram (or short exact) overlap."""
        norm = _normalize_text(text)
        if norm in self._short_exact_index:
            return self._short_exact_index[norm]
        tokens = _tokenize_words(norm)
        if len(tokens) < self.ngram_size:
            return None
        for i in range(len(tokens) - self.ngram_size + 1):
            ng = tuple(tokens[i : i + self.ngram_size])
            if ng in self._ngram_index:
                return self._ngram_index[ng]
        return None

    def decontaminate(
        self,
        records: Sequence[CleanedRecord],
        stats: StageFunnelStats,
    ) -> list[CleanedRecord]:
        """Remove records overlapping evaluation benchmarks by 13-gram or embedding similarity."""
        survivors_after_ngram: list[CleanedRecord] = []
        for rec in records:
            matched_bench = self.find_ngram_match(rec.problem)
            if matched_bench is not None:
                stats.removed_decontam_ngram += 1
                stats.removed_decontam_by_benchmark[matched_bench] = (
                    stats.removed_decontam_by_benchmark.get(matched_bench, 0) + 1
                )
                continue
            survivors_after_ngram.append(rec)

        if (
            self.embed_fn is None
            or self._bench_embeddings is None
            or self.embedding_threshold is None
            or not survivors_after_ngram
        ):
            stats.after_decontamination = len(survivors_after_ngram)
            return survivors_after_ngram

        rec_emb = self._l2_normalize(
            np.asarray(self.embed_fn([r.problem for r in survivors_after_ngram]), dtype=np.float32)
        )
        sims = rec_emb @ self._bench_embeddings.T
        best_indices = np.argmax(sims, axis=1)
        best_scores = sims[np.arange(len(survivors_after_ngram)), best_indices]

        final_records: list[CleanedRecord] = []
        for rec, score, b_idx in zip(survivors_after_ngram, best_scores, best_indices, strict=True):
            if float(score) >= self.embedding_threshold:
                bench_name = self._benchmark_text_owners[int(b_idx)]
                stats.removed_decontam_embedding += 1
                stats.removed_decontam_by_benchmark[bench_name] = (
                    stats.removed_decontam_by_benchmark.get(bench_name, 0) + 1
                )
                continue
            final_records.append(rec)

        stats.after_decontamination = len(final_records)
        return final_records


def _split_train_val(
    records: Sequence[CleanedRecord],
    *,
    val_ratio: float,
    seed: int,
    max_train: int,
) -> tuple[list[CleanedRecord], list[CleanedRecord]]:
    items = list(records)
    rng = random.Random(seed)
    rng.shuffle(items)

    if len(items) <= 1:
        return items[:max_train], []

    n_val = max(1, round(len(items) * val_ratio)) if len(items) >= 10 else 0
    val_split = items[:n_val]
    train_split = items[n_val : n_val + max_train]
    return train_split, val_split


def build_replay_ablation_splits(
    math_train: Sequence[CleanedRecord],
    replay_pool: Sequence[ReplayInstructionSample],
    *,
    stage: str,
    replay_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[list[CleanedRecord], list[CleanedRecord]]:
    """Build `(with_replay, without_replay)` train splits for IFEval replay-buffer ablation."""
    without_replay = list(math_train)
    if replay_ratio <= 0.0 or not replay_pool or not math_train:
        return list(without_replay), without_replay

    # Choose n_replay so n_replay / (n_math + n_replay) ≈ replay_ratio
    desired_replay = round(len(math_train) * replay_ratio / (1.0 - replay_ratio))
    n_replay = min(len(replay_pool), max(1, desired_replay))

    rng = random.Random(seed)
    pool_copy = list(replay_pool)
    rng.shuffle(pool_copy)
    chosen = pool_copy[:n_replay]

    replay_records = [
        CleanedRecord(
            sample_id=r.sample_id,
            source=r.source,
            stage=stage,
            is_replay=True,
            problem=r.messages[0]["content"],
            ground_truth=None,
            messages=r.messages,
            verification_method=None,
        )
        for r in chosen
    ]
    with_replay = [*without_replay, *replay_records]
    rng.shuffle(with_replay)
    return with_replay, without_replay


def save_records(
    records: Sequence[CleanedRecord],
    output_dir: str | Path,
    stem: str,
    *,
    formats: Sequence[str] = ("jsonl", "parquet"),
) -> dict[str, str]:
    """Persist records to JSONL and/or Parquet (falling back cleanly if `pyarrow` is absent)."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: dict[str, str] = {}
    rows = [r.to_dict() for r in records]

    if "jsonl" in formats:
        jsonl_path = out_dir / f"{stem}.jsonl"
        with jsonl_path.open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        saved_paths["jsonl"] = str(jsonl_path)

    if "parquet" in formats:
        if importlib.util.find_spec("pyarrow") is not None:
            import pyarrow as pa
            import pyarrow.parquet as pq

            pq_path = out_dir / f"{stem}.parquet"
            table = pa.Table.from_pylist(
                [
                    {
                        **row,
                        "messages": json.dumps(row["messages"], ensure_ascii=False),
                    }
                    for row in rows
                ]
            )
            pq.write_table(table, pq_path)
            saved_paths["parquet"] = str(pq_path)
        else:
            logger.info("Skipping Parquet export for %s (`pyarrow` not installed locally)", stem)

    return saved_paths


def run_cleaning_pipeline(
    data_cfg: DataConfig,
    *,
    math_samples: Sequence[RawMathSample] | None = None,
    replay_samples: Sequence[ReplayInstructionSample] | None = None,
    benchmarks: dict[str, Sequence[str]] | None = None,
    output_dir: str | Path | None = None,
    report_path: str | Path | None = None,
    embed_fn: EmbedFn | None = None,
) -> dict[str, Any]:
    """Execute full Stage 1 & Stage 2 cleaning, dedup, decontamination, replay ablation, and reporting."""
    raw_math = list(math_samples) if math_samples is not None else load_hf_math_sources(data_cfg.sources)
    raw_replay = (
        list(replay_samples) if replay_samples is not None else load_hf_replay_source(data_cfg.sources)
    )
    eval_benchmarks = (
        benchmarks
        if benchmarks is not None
        else load_hf_eval_benchmarks(data_cfg.dedup.eval_contamination_benchmarks)
    )

    deduper = MinHashDeduplicator(
        num_perm=data_cfg.dedup.minhash_num_perm,
        jaccard_threshold=data_cfg.dedup.jaccard_threshold,
        ngram_size=data_cfg.dedup.ngram_size,
    )
    decontaminator = BenchmarkDecontaminator(
        eval_benchmarks,
        ngram_size=data_cfg.dedup.decontamination_ngram_size,
        embedding_threshold=data_cfg.dedup.decontamination_embedding_threshold,
        embed_fn=embed_fn,
    )

    target_out_dir = Path(output_dir or data_cfg.processed_dir)
    target_report = Path(report_path or (target_out_dir / "data_pipeline_report.json"))
    formats = tuple(data_cfg.splits.output_formats)

    # Split replay pool cleanly between stage1 and stage2
    replay_copy = list(raw_replay)
    random.Random(data_cfg.seed).shuffle(replay_copy)
    split_idx = int(len(replay_copy) * 0.8) if len(replay_copy) > 1 else len(replay_copy)
    replay_pools = {
        "stage1": replay_copy[:split_idx],
        "stage2": replay_copy[split_idx:] or replay_copy[:split_idx],
    }

    stage_targets = {
        "stage1": data_cfg.splits.stage1_target_samples,
        "stage2": data_cfg.splits.stage2_target_samples,
    }

    report: dict[str, Any] = {
        "seed": data_cfg.seed,
        "replay_ratio": data_cfg.splits.replay_ratio,
        "benchmarks_indexed": {k: len(v) for k, v in eval_benchmarks.items()},
        "stages": {},
        "artifacts": {},
    }

    for stage_name in ("stage1", "stage2"):
        stage_raw = [s for s in raw_math if s.stage == stage_name]
        stats = StageFunnelStats()

        verified = run_rejection_sampling(stage_raw, data_cfg.filtering, stats)
        deduped, removed_dup = deduper.deduplicate(verified)
        stats.removed_minhash_duplicates = removed_dup
        stats.after_minhash_dedup = len(deduped)

        clean_records = decontaminator.decontaminate(deduped, stats)

        math_train, math_val = _split_train_val(
            clean_records,
            val_ratio=data_cfg.splits.val_ratio,
            seed=data_cfg.seed,
            max_train=stage_targets[stage_name],
        )
        stats.train_math_count = len(math_train)
        stats.val_math_count = len(math_val)

        with_replay, no_replay = build_replay_ablation_splits(
            math_train,
            replay_pools[stage_name],
            stage=stage_name,
            replay_ratio=data_cfg.splits.replay_ratio,
            seed=data_cfg.seed,
        )
        stats.train_with_replay_count = len(with_replay)
        stats.train_no_replay_count = len(no_replay)
        stats.replay_added_count = len(with_replay) - len(no_replay)

        report["stages"][stage_name] = asdict(stats)
        report["artifacts"][f"sft_{stage_name}_train"] = save_records(
            with_replay, target_out_dir, f"sft_{stage_name}_train", formats=formats
        )
        report["artifacts"][f"sft_{stage_name}_no_replay_train"] = save_records(
            no_replay, target_out_dir, f"sft_{stage_name}_no_replay_train", formats=formats
        )
        report["artifacts"][f"sft_{stage_name}_val"] = save_records(
            math_val, target_out_dir, f"sft_{stage_name}_val", formats=formats
        )

    target_report.parent.mkdir(parents=True, exist_ok=True)
    target_report.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    report["report_path"] = str(target_report)
    return report


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.data.clean_and_decontaminate",
        description="Run Stage 1 cleaning, rejection sampling, MinHash LSH dedup, and decontamination.",
    )
    parser.add_argument("--config", default="configs/data.yaml", help="Path to data.yaml config.")
    parser.add_argument("--output-dir", default=None, help="Override processed output directory.")
    parser.add_argument("--report-file", default=None, help="Override JSON report path.")
    parser.add_argument("--local-stage1", default=None, help="Optional local JSONL for stage1 math.")
    parser.add_argument("--local-stage2", default=None, help="Optional local JSONL for stage2 math.")
    parser.add_argument("--local-replay", default=None, help="Optional local JSONL for replay buffer.")
    parser.add_argument(
        "--enable-embedding-decontam",
        action="store_true",
        help="Enable cosine embedding similarity decontamination via sentence-transformers.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args = _build_parser().parse_args(list(argv) if argv is not None else None)

    env = load_env()
    data_cfg = load_data_config(args.config, env=env)

    math_samples: list[RawMathSample] | None = None
    if args.local_stage1 or args.local_stage2:
        math_samples = []
        if args.local_stage1:
            math_samples.extend(load_jsonl_math_samples(args.local_stage1, stage="stage1"))
        if args.local_stage2:
            math_samples.extend(load_jsonl_math_samples(args.local_stage2, stage="stage2"))

    replay_samples = load_jsonl_replay_samples(args.local_replay) if args.local_replay else None

    embed_fn: EmbedFn | None = None
    if args.enable_embedding_decontam:
        from sentence_transformers import SentenceTransformer

        st_model = SentenceTransformer("BAAI/bge-m3")
        embed_fn = lambda texts: st_model.encode(list(texts), normalize_embeddings=True)  # noqa: E731

    # Ensure build_reasoning_messages stays referenced as canonical prompt builder
    _ = build_reasoning_messages

    report = run_cleaning_pipeline(
        data_cfg,
        math_samples=math_samples,
        replay_samples=replay_samples,
        output_dir=args.output_dir,
        report_path=args.report_file,
        embed_fn=embed_fn,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
