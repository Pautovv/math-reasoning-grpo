"""Aggregate `results/*.json` evaluation reports into a Markdown Ablation Study table."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

ABLATION_START = "<!-- ABLATION_TABLE_START -->"
ABLATION_END = "<!-- ABLATION_TABLE_END -->"

_STAGE_ORDER = [
    "base_4shot",
    "sft_stage1_no_replay",
    "sft_stage1",
    "sft_stage2_no_replay",
    "sft_stage2",
    "grpo",
    "dr_grpo",
    "grpo_rag",
    "dr_grpo_rag",
]


def _sort_key(run: dict[str, Any]) -> tuple[int, str]:
    name = str(run.get("run_name", "")).lower()
    for idx, prefix in enumerate(_STAGE_ORDER):
        if name == prefix or name.startswith(prefix):
            return (idx, name)
    return (len(_STAGE_ORDER), name)


def _fmt_pct(val: float | None, baseline: float | None = None) -> str:
    if val is None:
        return "—"
    pct = val * 100.0
    if baseline is None:
        return f"{pct:.1f}%"
    delta = (val - baseline) * 100.0
    sign = "+" if delta >= 0 else ""
    return f"{pct:.1f}% ({sign}{delta:.1f})"


def load_result_files(results_dir: str | Path = "results") -> list[dict[str, Any]]:
    """Load all `*.json` evaluation result payloads from `results_dir`."""
    base = Path(results_dir)
    if not base.exists():
        return []
    runs: list[dict[str, Any]] = []
    for path in sorted(base.glob("*.json")):
        if path.name.startswith("."):
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, dict) and "metrics" in payload:
            payload.setdefault("run_name", path.stem)
            runs.append(payload)
    runs.sort(key=_sort_key)
    return runs


def render_ablation_markdown(runs: Sequence[dict[str, Any]]) -> str:
    """Render a GitHub-Flavored Markdown Ablation Study table from evaluation runs."""
    header = (
        "| Run / Stage | Mode | MATH-500 (Pass@1) | GSM8K (Pass@1) | IFEval (Strict) | Avg Math |\n"
        "| :--- | :--- | :---: | :---: | :---: | :---: |"
    )
    if not runs:
        return f"{header}\n| _No results yet_ | — | — | — | — | — |"

    baseline_run = next(
        (r for r in runs if str(r.get("mode")) == "base_4shot" or "base" in str(r.get("run_name", "")).lower()),
        None,
    )
    base_metrics = baseline_run.get("metrics", {}) if baseline_run else {}
    base_math500 = base_metrics.get("math500_pass1")
    base_gsm8k = base_metrics.get("gsm8k_pass1")
    base_ifeval = base_metrics.get("ifeval_strict")

    rows: list[str] = [header]
    for run in runs:
        name = str(run.get("run_name", "unknown"))
        mode = str(run.get("mode", "—"))
        m = run.get("metrics", {})
        math500 = m.get("math500_pass1")
        gsm8k = m.get("gsm8k_pass1")
        ifeval = m.get("ifeval_strict")

        is_base = run is baseline_run
        m500_str = _fmt_pct(math500, None if is_base else base_math500)
        gsm_str = _fmt_pct(gsm8k, None if is_base else base_gsm8k)
        ifev_str = _fmt_pct(ifeval, None if is_base else base_ifeval)

        math_vals = [v for v in (math500, gsm8k) if v is not None]
        avg_math = (sum(math_vals) / len(math_vals)) if math_vals else None
        avg_str = _fmt_pct(avg_math)

        rows.append(f"| `{name}` | `{mode}` | {m500_str} | {gsm_str} | {ifev_str} | {avg_str} |")

    return "\n".join(rows)


def update_readme_table(readme_path: str | Path, markdown_table: str) -> bool:
    """Replace content between `ABLATION_START` and `ABLATION_END` markers inside `README.md`."""
    path = Path(readme_path)
    text = path.read_text(encoding="utf-8")
    if ABLATION_START not in text or ABLATION_END not in text:
        raise ValueError(f"Markers {ABLATION_START} / {ABLATION_END} not found in {path}")

    before, rest = text.split(ABLATION_START, 1)
    _, after = rest.split(ABLATION_END, 1)
    updated = f"{before}{ABLATION_START}\n{markdown_table}\n{ABLATION_END}{after}"
    path.write_text(updated, encoding="utf-8")
    return True


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.eval.summarize_results",
        description="Aggregate results/*.json into a Markdown Ablation Study table.",
    )
    parser.add_argument("--results_dir", default="results", help="Directory containing <run_name>.json files.")
    parser.add_argument(
        "--update_readme",
        default=None,
        help="Optional path to README.md to inject the table between ABLATION_TABLE markers.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(list(argv) if argv is not None else None)
    runs = load_result_files(args.results_dir)
    table = render_ablation_markdown(runs)
    print(table)
    if args.update_readme:
        update_readme_table(args.update_readme, table)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
