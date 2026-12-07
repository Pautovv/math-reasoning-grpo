"""Generate publication-grade evaluation and W&B training figures for the README report.

Usage:
    .venv/bin/python scripts/plot_report.py
    .venv/bin/python scripts/plot_report.py --cache-dir /tmp/wandb_cache
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from dotenv import load_dotenv

WANDB_RUNS: dict[str, str] = {
    "sft_stage1": "ch3romanii-ch3romanii/math-reasoning-grpo/p2lfglov",
    "sft_stage2_no_replay": "ch3romanii-ch3romanii/math-reasoning-grpo/9twvq70c",
    "sft_stage2_replay15": "ch3romanii-ch3romanii/math-reasoning-grpo/ddfrzj1m",
    "grpo_350": "ch3romanii-ch3romanii/math-reasoning-grpo/b3ruw5zg",
}

STAGE_SPECS: list[tuple[str, str]] = [
    ("base_4shot", "Base\n(4-Shot)"),
    ("sft_stage2_no_replay", "SFT-2\n(0% Replay)"),
    ("sft_stage2", "SFT-2\n(15% Replay)"),
    ("grpo", "GRPO\n(350 steps)"),
    ("grpo_rag", "GRPO +\nHybrid RAG"),
]

# Publication-grade palette (colorblind-safe, high contrast on light canvas)
PALETTE = {
    "slate": "#1E293B",
    "muted": "#64748B",
    "grid": "#E2E8F0",
    "blue": "#2563EB",
    "teal": "#0D9488",
    "orange": "#EA580C",
    "amber": "#D97706",
    "purple": "#7C3AED",
    "rose": "#E11D48",
    "green": "#16A34A",
    "gray_bar": "#94A3B8",
}

STAGE_COLORS = [
    "#94A3B8",  # base_4shot
    "#60A5FA",  # sft_stage2_no_replay
    "#2563EB",  # sft_stage2
    "#0D9488",  # grpo
    "#F97316",  # grpo_rag
]


def configure_matplotlib() -> None:
    """Apply clean publication-grade typography and light-background styling."""
    plt.rcParams.update(
        {
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "savefig.facecolor": "#FFFFFF",
            "savefig.edgecolor": "#FFFFFF",
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "axes.labelcolor": PALETTE["slate"],
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "xtick.color": PALETTE["slate"],
            "ytick.color": PALETTE["slate"],
            "xtick.labelsize": 9.2,
            "ytick.labelsize": 9.2,
            "grid.color": PALETTE["grid"],
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
            "grid.alpha": 0.85,
            "legend.frameon": True,
            "legend.facecolor": "#FFFFFF",
            "legend.edgecolor": "#CBD5E1",
            "legend.framealpha": 0.92,
            "legend.fontsize": 8.8,
        }
    )


def ema(values: Sequence[float], alpha: float = 0.25) -> np.ndarray:
    """Compute exponential moving average for smoothing noisy training curves."""
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return arr
    out = np.empty_like(arr)
    out[0] = arr[0]
    for idx in range(1, arr.size):
        out[idx] = alpha * arr[idx] + (1.0 - alpha) * out[idx - 1]
    return out


def fetch_wandb_histories(
    runs: dict[str, str],
    *,
    env_path: Path = Path(".env"),
    cache_dir: Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Fetch run histories via `wandb.Api()` (using `.env`), with optional local JSON cache."""
    load_dotenv(env_path)
    histories: dict[str, dict[str, Any]] = {}
    missing: dict[str, str] = {}

    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        for key, run_path in runs.items():
            cached = cache_dir / f"{key}.json"
            if cached.exists():
                histories[key] = json.loads(cached.read_text(encoding="utf-8"))
            else:
                missing[key] = run_path
    else:
        missing = dict(runs)

    if missing:
        import wandb

        api = wandb.Api()
        for key, run_path in missing.items():
            run = api.run(run_path)
            hist = list(run.scan_history())
            summary = {k: v for k, v in dict(run.summary).items() if not k.startswith("_")}
            payload = {
                "name": run.name,
                "state": run.state,
                "summary": summary,
                "history": hist,
            }
            histories[key] = payload
            if cache_dir is not None:
                (cache_dir / f"{key}.json").write_text(
                    json.dumps(payload, default=str),
                    encoding="utf-8",
                )

    return histories


def load_eval_results(results_dir: Path) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Load `results/*.json` benchmark scores and `results/ragas/ragas_report.json`."""
    evals: dict[str, dict[str, Any]] = {}
    for run_key, _ in STAGE_SPECS:
        path = results_dir / f"{run_key}.json"
        if not path.exists():
            raise FileNotFoundError(f"Missing evaluation result file: {path}")
        evals[run_key] = json.loads(path.read_text(encoding="utf-8"))

    ragas_path = results_dir / "ragas" / "ragas_report.json"
    ragas = json.loads(ragas_path.read_text(encoding="utf-8")) if ragas_path.exists() else {}
    return evals, ragas


def _extract_series(
    history: Sequence[dict[str, Any]],
    step_key: str,
    value_key: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract sorted `(steps, values)` arrays filtering out null entries."""
    pairs: list[tuple[float, float]] = []
    for row in history:
        step = row.get(step_key)
        val = row.get(value_key)
        if step is not None and val is not None:
            pairs.append((float(step), float(val)))
    pairs.sort(key=lambda item: item[0])
    if not pairs:
        return np.array([]), np.array([])
    xs, ys = zip(*pairs, strict=True)
    return np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)


def plot_ablation_benchmarks(
    evals: dict[str, dict[str, Any]],
    ragas: dict[str, Any],
    output_path: Path,
) -> None:
    """Plot 2x2 grouped benchmark comparison across all 5 evaluation stages."""
    labels = [label for _, label in STAGE_SPECS]
    keys = [key for key, _ in STAGE_SPECS]

    def _get_vals(metric: str) -> list[float]:
        if metric == "avg_math":
            return [
                50.0 * (evals[k]["metrics"]["math500_pass1"] + evals[k]["metrics"]["gsm8k_pass1"])
                for k in keys
            ]
        return [100.0 * evals[k]["metrics"][metric] for k in keys]

    panels = [
        ("math500_pass1", "MATH-500 (Pass@1, n=500)", 82.0),
        ("gsm8k_pass1", "GSM8K (Pass@1, n=1,319)", 108.0),
        ("ifeval_strict", "IFEval (Strict Prompt-Level, n=541)", 30.0),
        ("avg_math", "Average Math (MATH-500 & GSM8K)", 94.0),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(13.0, 8.6), dpi=300)
    x = np.arange(len(keys))
    bar_width = 0.62

    for ax, (metric, title, ymax) in zip(axes.flat, panels, strict=True):
        vals = _get_vals(metric)
        base_val = vals[0]
        best_idx = int(np.argmax(vals))

        bars = ax.bar(
            x,
            vals,
            width=bar_width,
            color=STAGE_COLORS,
            edgecolor="#334155",
            linewidth=0.7,
            zorder=3,
        )
        bars[best_idx].set_edgecolor("#0F172A")
        bars[best_idx].set_linewidth(1.8)

        ax.axhline(
            base_val,
            color=PALETTE["muted"],
            linestyle=":",
            linewidth=1.1,
            zorder=2,
        )

        for idx, (bar, val) in enumerate(zip(bars, vals, strict=True)):
            if metric == "avg_math":
                delta = val - base_val
            else:
                delta = (evals[keys[idx]]["metrics"][metric] - evals["base_4shot"]["metrics"][metric]) * 100.0
            if idx == 0:
                text = f"{val:.1f}%\n(base)"
                color = PALETTE["muted"]
            else:
                sign = "+" if delta >= 0 else ""
                text = f"{val:.1f}%\n({sign}{delta:.1f})"
                color = PALETTE["slate"] if idx == best_idx else "#334155"
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + ymax * 0.022,
                text,
                ha="center",
                va="bottom",
                fontsize=8.6,
                fontweight="bold" if idx == best_idx else "normal",
                color=color,
                linespacing=1.15,
                bbox={"boxstyle": "round,pad=0.1", "fc": "#FFFFFF", "ec": "none", "alpha": 0.78},
            )

        ax.set_title(title, pad=10, color=PALETTE["slate"])
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylabel("Score (%)")
        ax.set_ylim(0, ymax)
        ax.grid(axis="y", zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    ragas_metrics = ragas.get("metrics", {})
    ragas_note = ""
    if ragas_metrics:
        cr = ragas_metrics.get("context_recall", 0.0)
        faith = ragas_metrics.get("faithfulness", 0.0)
        n_ragas = ragas.get("num_samples", 50)
        ragas_note = (
            f"  |  GRPO+RAG RAGAS (n={n_ragas}): Context Recall = {cr:.3f}, Faithfulness = {faith:.3f}"
        )

    fig.suptitle(
        "Qwen2.5-7B Post-Training Ablation Across Reasoning & Instruction-Following Benchmarks",
        fontsize=14,
        fontweight="bold",
        color=PALETTE["slate"],
        y=0.98,
    )
    fig.text(
        0.5,
        0.012,
        f"Bold outline indicates best stage per benchmark. Deltas (pp) are relative to Base (4-Shot).{ragas_note}",
        ha="center",
        va="bottom",
        fontsize=8.8,
        color=PALETTE["muted"],
    )

    fig.tight_layout(rect=(0.0, 0.035, 1.0, 0.94))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def plot_sft_training_curves(
    histories: dict[str, dict[str, Any]],
    output_path: Path,
) -> None:
    """Plot 2-panel SFT training dynamics: Stage 1 (938 steps) and Stage 2 Replay Ablation."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4), dpi=300)

    # --- Panel (a): SFT Stage 1 ---
    h1 = histories["sft_stage1"]["history"]
    s1_t_steps, s1_t_loss = _extract_series(h1, "train/global_step", "train/loss")
    s1_e_steps, s1_e_loss = _extract_series(h1, "train/global_step", "eval/loss")
    s1_t_acc_steps, s1_t_acc = _extract_series(h1, "train/global_step", "train/mean_token_accuracy")
    s1_e_acc_steps, s1_e_acc = _extract_series(h1, "train/global_step", "eval/mean_token_accuracy")

    ax1_r = ax1.twinx()

    l1 = ax1.plot(s1_t_steps, s1_t_loss, color=PALETTE["blue"], alpha=0.22, linewidth=1.1)[0]
    l2 = ax1.plot(
        s1_t_steps,
        ema(s1_t_loss, alpha=0.2),
        color=PALETTE["blue"],
        linewidth=2.2,
        label="Train Loss (EMA)",
    )[0]
    l3 = ax1.plot(
        s1_e_steps,
        s1_e_loss,
        color="#1D4ED8",
        marker="o",
        markersize=5.5,
        linewidth=1.6,
        linestyle="--",
        label="Eval Loss",
    )[0]

    l4 = ax1_r.plot(s1_t_acc_steps, s1_t_acc * 100.0, color=PALETTE["teal"], alpha=0.22, linewidth=1.1)[0]
    l5 = ax1_r.plot(
        s1_t_acc_steps,
        ema(s1_t_acc * 100.0, alpha=0.2),
        color=PALETTE["teal"],
        linewidth=2.2,
        label="Train Token Acc (EMA)",
    )[0]
    l6 = ax1_r.plot(
        s1_e_acc_steps,
        s1_e_acc * 100.0,
        color="#0F766E",
        marker="s",
        markersize=5.0,
        linewidth=1.6,
        linestyle="--",
        label="Eval Token Acc",
    )[0]
    _ = l1, l4

    ax1.set_title("(a) SFT Stage 1: Cold-Start Reasoning (938 steps)", pad=10)
    ax1.set_xlabel("Global Step")
    ax1.set_ylabel("Cross-Entropy Loss", color=PALETTE["blue"])
    ax1_r.set_ylabel("Mean Token Accuracy (%)", color=PALETTE["teal"])
    ax1.tick_params(axis="y", labelcolor=PALETTE["blue"])
    ax1_r.tick_params(axis="y", labelcolor=PALETTE["teal"])
    ax1.set_ylim(0.38, 0.74)
    ax1_r.set_ylim(80.5, 89.0)
    ax1.grid(True, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1_r.spines["top"].set_visible(False)

    ax1.annotate(
        f"Final Eval: {s1_e_loss[-1]:.3f}",
        xy=(s1_e_steps[-1], s1_e_loss[-1]),
        xytext=(s1_e_steps[-1] - 320, s1_e_loss[-1] - 0.042),
        fontsize=8.5,
        color="#1D4ED8",
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": "#1D4ED8", "lw": 1.0},
    )
    ax1_r.annotate(
        f"Eval Acc: {s1_e_acc[-1] * 100:.2f}%",
        xy=(s1_e_acc_steps[-1], s1_e_acc[-1] * 100.0),
        xytext=(s1_e_acc_steps[-1] - 350, s1_e_acc[-1] * 100.0 + 1.35),
        fontsize=8.5,
        color="#0F766E",
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": "#0F766E", "lw": 1.0},
    )

    handles1 = [l2, l3, l5, l6]
    labels1 = [h.get_label() for h in handles1]
    ax1.legend(handles1, labels1, loc="center right", bbox_to_anchor=(0.98, 0.52))

    # --- Panel (b): SFT Stage 2 (0% Replay vs 15% Replay) ---
    h2a = histories["sft_stage2_no_replay"]["history"]
    h2b = histories["sft_stage2_replay15"]["history"]

    s2a_steps, s2a_loss = _extract_series(h2a, "train/global_step", "train/loss")
    s2a_esteps, s2a_eloss = _extract_series(h2a, "train/global_step", "eval/loss")
    s2a_asteps, s2a_acc = _extract_series(h2a, "train/global_step", "train/mean_token_accuracy")

    s2b_steps, s2b_loss = _extract_series(h2b, "train/global_step", "train/loss")
    s2b_esteps, s2b_eloss = _extract_series(h2b, "train/global_step", "eval/loss")
    s2b_asteps, s2b_acc = _extract_series(h2b, "train/global_step", "train/mean_token_accuracy")

    ax2_r = ax2.twinx()

    # Loss curves (left axis)
    ax2.plot(s2a_steps, s2a_loss, color=PALETTE["orange"], alpha=0.22, linewidth=1.1)
    p1 = ax2.plot(
        s2a_steps,
        ema(s2a_loss, alpha=0.35),
        color=PALETTE["orange"],
        linewidth=2.2,
        label="0% Replay — Train Loss",
    )[0]
    p2 = ax2.plot(
        s2a_esteps,
        s2a_eloss,
        color="#C2410C",
        marker="o",
        markersize=5.5,
        linestyle=":",
        linewidth=1.5,
        label="0% Replay — Eval Loss",
    )[0]

    ax2.plot(s2b_steps, s2b_loss, color=PALETTE["blue"], alpha=0.22, linewidth=1.1)
    p3 = ax2.plot(
        s2b_steps,
        ema(s2b_loss, alpha=0.35),
        color=PALETTE["blue"],
        linewidth=2.2,
        label="15% Replay — Train Loss",
    )[0]
    p4 = ax2.plot(
        s2b_esteps,
        s2b_eloss,
        color="#1D4ED8",
        marker="s",
        markersize=5.5,
        linestyle=":",
        linewidth=1.5,
        label="15% Replay — Eval Loss",
    )[0]

    # Token accuracy curves (right axis)
    ax2_r.plot(s2a_asteps, s2a_acc * 100.0, color=PALETTE["orange"], alpha=0.18, linewidth=1.0)
    p5 = ax2_r.plot(
        s2a_asteps,
        ema(s2a_acc * 100.0, alpha=0.35),
        color=PALETTE["orange"],
        linewidth=1.8,
        linestyle="--",
        label="0% Replay — Token Acc",
    )[0]

    ax2_r.plot(s2b_asteps, s2b_acc * 100.0, color=PALETTE["blue"], alpha=0.18, linewidth=1.0)
    p6 = ax2_r.plot(
        s2b_asteps,
        ema(s2b_acc * 100.0, alpha=0.35),
        color=PALETTE["blue"],
        linewidth=1.8,
        linestyle="--",
        label="15% Replay — Token Acc",
    )[0]

    ax2.set_title("(b) SFT Stage 2: 0% vs 15% Tulu-3 Replay Buffer", pad=10)
    ax2.set_xlabel("Global Step")
    ax2.set_ylabel("Cross-Entropy Loss (solid / dotted)", color=PALETTE["slate"])
    ax2_r.set_ylabel("Train Token Accuracy % (dashed)", color=PALETTE["slate"])
    ax2.set_ylim(0.36, 0.68)
    ax2_r.set_ylim(79.5, 91.5)
    ax2.grid(True, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2_r.spines["top"].set_visible(False)

    handles2 = [p1, p2, p3, p4, p5, p6]
    labels2 = [h.get_label() for h in handles2]
    ax2.legend(handles2, labels2, loc="upper center", ncol=2, fontsize=8.0, columnspacing=1.0)

    fig.suptitle(
        "Multi-Stage SFT Training Dynamics (Weights & Biases Logs)",
        fontsize=13.5,
        fontweight="bold",
        color=PALETTE["slate"],
        y=0.98,
    )
    fig.text(
        0.5,
        0.012,
        "Faint traces show raw logged steps; bold lines show EMA smoothing. Stage 2 with 15% Tulu-3 replay has slightly higher loss due to broader general-instruction diversity.",
        ha="center",
        va="bottom",
        fontsize=8.6,
        color=PALETTE["muted"],
    )

    fig.tight_layout(rect=(0.0, 0.04, 1.0, 0.93))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def plot_grpo_dynamics(
    histories: dict[str, dict[str, Any]],
    output_path: Path,
) -> None:
    """Plot 2x2 GRPO RL training dynamics over 350 steps."""
    h = histories["grpo_350"]["history"]

    s_rew, total_rew = _extract_series(h, "train/global_step", "train/reward")
    s_acc, acc_rew = _extract_series(h, "train/global_step", "train/rewards/accuracy_reward/mean")
    s_fmt, fmt_rew = _extract_series(h, "train/global_step", "train/rewards/format_reward/mean")
    s_pen, pen_rew = _extract_series(
        h, "train/global_step", "train/rewards/length_repetition_penalty/mean"
    )
    s_kl, kl_vals = _extract_series(h, "train/global_step", "train/kl")

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.4), dpi=300)

    # --- (a) Total Reward ---
    ax = axes[0, 0]
    total_ema = ema(total_rew, alpha=0.22)
    ax.plot(s_rew, total_rew, color=PALETTE["blue"], alpha=0.28, linewidth=1.2, label="Raw (5-step log)")
    ax.plot(s_rew, total_ema, color=PALETTE["blue"], linewidth=2.3, label="EMA (α=0.22)")
    peak_idx = int(np.argmax(total_rew))
    ax.scatter([s_rew[peak_idx]], [total_rew[peak_idx]], color="#1D4ED8", s=36, zorder=5)
    ax.annotate(
        f"Peak: {total_rew[peak_idx]:.3f} (step {int(s_rew[peak_idx])})",
        xy=(s_rew[peak_idx], total_rew[peak_idx]),
        xytext=(s_rew[peak_idx] - 135, total_rew[peak_idx] + 0.055),
        fontsize=8.5,
        fontweight="bold",
        color="#1D4ED8",
        arrowprops={"arrowstyle": "->", "color": "#1D4ED8", "lw": 1.0},
    )
    ax.set_title("(a) Total Composite Reward", pad=9)
    ax.set_xlabel("GRPO Step")
    ax.set_ylabel("Mean Reward")
    ax.set_ylim(-0.02, 0.66)
    ax.grid(True)
    ax.legend(loc="lower right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # --- (b) Accuracy Reward ---
    ax = axes[0, 1]
    acc_ema = ema(acc_rew, alpha=0.22)
    ax.plot(s_acc, acc_rew, color=PALETTE["teal"], alpha=0.28, linewidth=1.2, label="Raw (5-step log)")
    ax.plot(s_acc, acc_ema, color=PALETTE["teal"], linewidth=2.3, label="EMA (α=0.22)")
    acc_peak_idx = int(np.argmax(acc_rew))
    ax.scatter([s_acc[acc_peak_idx]], [acc_rew[acc_peak_idx]], color="#0F766E", s=36, zorder=5)
    ax.annotate(
        f"Peak: {acc_rew[acc_peak_idx]:.3f} (step {int(s_acc[acc_peak_idx])})",
        xy=(s_acc[acc_peak_idx], acc_rew[acc_peak_idx]),
        xytext=(s_acc[acc_peak_idx] - 135, acc_rew[acc_peak_idx] + 0.055),
        fontsize=8.5,
        fontweight="bold",
        color="#0F766E",
        arrowprops={"arrowstyle": "->", "color": "#0F766E", "lw": 1.0},
    )
    ax.set_title("(b) Verifiable Accuracy Reward (Boxed Equivalence)", pad=9)
    ax.set_xlabel("GRPO Step")
    ax.set_ylabel("Accuracy Reward [0, 1]")
    ax.set_ylim(-0.02, 0.56)
    ax.grid(True)
    ax.legend(loc="lower right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # --- (c) Format Reward + Length/Repetition Penalty ---
    ax = axes[1, 0]
    ax.axhline(0.0, color=PALETTE["muted"], linestyle="-", linewidth=0.9, zorder=1)
    ax.plot(s_fmt, fmt_rew, color=PALETTE["green"], alpha=0.25, linewidth=1.1)
    ax.plot(
        s_fmt,
        ema(fmt_rew, alpha=0.25),
        color=PALETTE["green"],
        linewidth=2.2,
        label="Format Reward (max +0.20)",
    )
    ax.plot(s_pen, pen_rew, color=PALETTE["rose"], alpha=0.25, linewidth=1.1)
    ax.plot(
        s_pen,
        ema(pen_rew, alpha=0.25),
        color=PALETTE["rose"],
        linewidth=2.2,
        label="Length / Repetition Penalty",
    )
    ax.annotate(
        "Format locked at +0.20\n& loop penalty → 0.00",
        xy=(110, 0.20),
        xytext=(155, 0.05),
        fontsize=8.4,
        fontweight="bold",
        color=PALETTE["slate"],
        bbox={"boxstyle": "round,pad=0.3", "fc": "#F8FAFC", "ec": "#CBD5E1"},
        arrowprops={"arrowstyle": "->", "color": PALETTE["green"], "lw": 1.0},
    )
    ax.set_title("(c) Format Adherence & Anti-Loop Length Penalty", pad=9)
    ax.set_xlabel("GRPO Step")
    ax.set_ylabel("Reward / Penalty")
    ax.set_ylim(-0.22, 0.25)
    ax.grid(True)
    ax.legend(loc="lower right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # --- (d) KL Divergence ---
    ax = axes[1, 1]
    kl_ema = ema(kl_vals, alpha=0.22)
    ax.axvspan(0, 80, color="#FEF3C7", alpha=0.55, zorder=0, label="Format Reorganization (steps 1–80)")
    ax.axvspan(80, 350, color="#ECFDF5", alpha=0.45, zorder=0, label="KL Stabilization (steps 80–350)")
    ax.plot(s_kl, kl_vals, color=PALETTE["purple"], alpha=0.28, linewidth=1.2)
    ax.plot(s_kl, kl_ema, color=PALETTE["purple"], linewidth=2.3, label="KL Divergence (EMA)")

    kl_peak_idx = int(np.argmax(kl_vals))
    ax.scatter([s_kl[kl_peak_idx]], [kl_vals[kl_peak_idx]], color=PALETTE["orange"], s=40, zorder=5)
    ax.annotate(
        f"Format shift peak\nKL = {kl_vals[kl_peak_idx]:.3f} (step {int(s_kl[kl_peak_idx])})",
        xy=(s_kl[kl_peak_idx], kl_vals[kl_peak_idx]),
        xytext=(12, 0.365),
        fontsize=8.3,
        fontweight="bold",
        color="#B45309",
        bbox={"boxstyle": "round,pad=0.22", "fc": "#FFFBEB", "ec": "#F59E0B", "alpha": 0.92},
        arrowprops={"arrowstyle": "->", "color": PALETTE["orange"], "lw": 1.1},
    )
    ax.annotate(
        f"Stabilized: {kl_vals[-1]:.3f}",
        xy=(s_kl[-1], kl_vals[-1]),
        xytext=(245, 0.04),
        fontsize=8.5,
        fontweight="bold",
        color="#047857",
        arrowprops={"arrowstyle": "->", "color": "#047857", "lw": 1.0},
    )
    ax.set_title(r"(d) Policy KL Divergence ($\beta = 0.02$)", pad=9)
    ax.set_xlabel("GRPO Step")
    ax.set_ylabel("KL Divergence")
    ax.set_ylim(-0.01, 0.44)
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=8.0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.suptitle(
        "GRPO Reinforcement Learning Dynamics (350 Steps, G=4, β=0.02, 281 Filtered Prompts)",
        fontsize=13.5,
        fontweight="bold",
        color=PALETTE["slate"],
        y=0.98,
    )
    fig.text(
        0.5,
        0.012,
        "Run: qwen25-7b-grpo-math (W&B b3ruw5zg). Policy first reorganizes output format (steps 1–80), eliminates loops, then stabilizes KL while improving accuracy.",
        ha="center",
        va="bottom",
        fontsize=8.6,
        color=PALETTE["muted"],
    )

    fig.tight_layout(rect=(0.0, 0.035, 1.0, 0.94))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Generate portfolio plots from W&B logs and results/*.json.")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--output-dir", type=Path, default=Path("assets/plots"))
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Optional directory to read/write cached W&B run JSON files.",
    )
    return parser.parse_args(list(argv) if argv is not None else None)


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for generating all 3 report figures."""
    args = parse_args(argv)
    configure_matplotlib()

    evals, ragas = load_eval_results(args.results_dir)
    histories = fetch_wandb_histories(
        WANDB_RUNS,
        env_path=args.env_file,
        cache_dir=args.cache_dir,
    )

    plot_ablation_benchmarks(evals, ragas, args.output_dir / "ablation_benchmarks.png")
    plot_sft_training_curves(histories, args.output_dir / "sft_training_curves.png")
    plot_grpo_dynamics(histories, args.output_dir / "grpo_dynamics.png")
    print(f"Generated 3 figures in {args.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
