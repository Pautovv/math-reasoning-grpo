# Mathematical Reasoning Post-Training: Multi-Stage SFT, GRPO & Hybrid RAG on Qwen2.5-7B

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Base Model](https://img.shields.io/badge/Base%20Model-Qwen2.5--7B-6366F1)](https://huggingface.co/Qwen/Qwen2.5-7B)
[![Hugging Face Weights](https://img.shields.io/badge/🤗%20Hugging%20Face-GRPO%20LoRA%20Adapter-FFD21E)](https://huggingface.co/ptvnck/qwen2.5-7b-math-grpo-lora)
[![RLVR](https://img.shields.io/badge/Post--Training-SFT%20%2B%20GRPO%20%2B%20Hybrid%20RAG-0D9488)](#pipeline-architecture)
[![W&B](https://img.shields.io/badge/Tracked%20with-Weights%20%26%20Biases-FFBE00?logo=weightsandbiases&logoColor=black)](https://wandb.ai/ch3romanii-ch3romanii/math-reasoning-grpo)
[![Code Quality](https://img.shields.io/badge/Lint%20%26%20Tests-Ruff%20%2B%20Pytest-16A34A)](#local-development--reproducibility)

## Executive Summary

This project post-trains **`Qwen/Qwen2.5-7B` (Base)** into a verifiable mathematical reasoning model (`<think>...</think>` + `\boxed{...}`) using a complete end-to-end pipeline: **Data Engineering & Decontamination → Local vLLM Reasoning Distillation → Multi-Stage QLoRA SFT (with 15% Replay Buffer Ablation) → Pass-Rate Filtered GRPO → Hybrid LaTeX RAG → Unified vLLM & RAGAS Evaluation**.

The final GRPO LoRA adapter weights (`r=32, α=64`) are published on Hugging Face Hub: **[`ptvnck/qwen2.5-7b-math-grpo-lora`](https://huggingface.co/ptvnck/qwen2.5-7b-math-grpo-lora)**.

Across full held-out benchmarks (`MATH-500` n=500, `GSM8K` n=1,319, `IFEval Strict` n=541), 350 steps of GRPO on top of Multi-Stage SFT deliver:
- **MATH-500 (Pass@1)**: `11.4%` → **`62.8%`** (**`+51.4 pp`**)
- **GSM8K (Pass@1)**: `6.4%` → **`87.8%`** (**`+81.3 pp`**; peaking at **`88.8%`** after Stage 2 SFT with 15% replay)
- **IFEval (Strict Prompt-Level)**: `20.0%` → **`22.0%`** (**`+2.0 pp`** above the base model, fully reversing SFT instruction-following degradation)
- **Average Math Pass@1**: `8.9%` → **`75.3%`** (**`+66.4 pp`**)

In addition to positive gains, this report documents a controlled **negative result** on inference-time Hybrid RAG (`grpo_rag`: `-5.8 pp` on `MATH-500`, RAGAS Context Recall `0.000`, Faithfulness `0.094`) and diagnoses its root causes—distribution shift and corpus mismatch—along with concrete architectural remedies.

---

## Pipeline Architecture

```mermaid
flowchart TD
    D1["Stage 1a: Data Engineering<br/>OpenR1-Math-220k · NuminaMath-CoT · LIMO · Tulu-3 · DAPO-Math-17k<br/>Symbolic Verifier + MinHash LSH (0.85) + 13-gram Decontamination"]
    D2["Stage 1b: Local vLLM Distillation<br/>DeepSeek-R1-Distill-Qwen-7B<br/>2,500 Verified RAG Traces (Relevant + Distractor)"]

    S1["Stage 2a: SFT Stage 1 (Shared Init)<br/>Qwen2.5-7B Base · QLoRA r=32, α=64<br/>0% Replay · 938 steps (L4)"]

    S2A["Stage 2b (Run A): SFT Stage 2<br/>0% Replay · RAG Adaptation<br/>188 steps · Cosine LR 1e-5"]
    S2B["Stage 2b (Run B): SFT Stage 2<br/>15% Tulu-3 Replay · RAG Adaptation<br/>221 steps · Cosine LR 1e-5"]

    PF["Stage 3a: Prompt Difficulty Filter<br/>20,000 vLLM Rollouts (k=8)<br/>281 Prompts in Pass-Rate [0.2, 0.8]"]
    GRPO["Stage 3b: GRPO Post-Training<br/>Unsloth + Colocated vLLM · G=4, β=0.02, 350 steps<br/>Accuracy + Strict Format + Anti-Loop Length Penalty"]

    RAG["Stage 4: Hybrid RAG Index<br/>LaTeX Chunker + BGE-M3 FAISS + Math BM25<br/>RRF (k=60) + BGE-Reranker-v2-m3"]
    EVAL["Stage 5: Unified vLLM Evaluation & RAGAS<br/>MATH-500 · GSM8K · IFEval Strict · RAGAS (n=50)"]

    D1 --> S1
    D1 --> D2
    S1 --> S2A
    S1 --> S2B
    D2 --> S2A
    D2 --> S2B
    S2B --> PF
    PF --> GRPO
    S2A --> EVAL
    S2B --> EVAL
    GRPO --> EVAL
    RAG --> EVAL
```

---

## Ablation Study Results

All 5 stages were evaluated with identical deterministic vLLM decoding (`temperature=0.0`) and symbolic algebraic verification (`math-verify` + `sympy` fallback). Auto-updated via `python -m src.eval.summarize_results --results_dir results --update_readme README.md`:

<!-- ABLATION_TABLE_START -->
| Run / Stage | Mode | MATH-500 (Pass@1) | GSM8K (Pass@1) | IFEval (Strict) | Avg Math |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `base_4shot` | `base_4shot` | 11.4% | 6.4% | 20.0% | 8.9% |
| `sft_stage2_no_replay` | `reasoning` | 61.0% (+49.6) | 88.5% (+82.0) | 18.7% (-1.3) | 74.7% |
| `sft_stage2` | `reasoning` | 60.8% (+49.4) | 88.8% (+82.3) | 19.0% (-0.9) | 74.8% |
| `grpo` | `reasoning` | 62.8% (+51.4) | 87.8% (+81.3) | 22.0% (+2.0) | 75.3% |
| `grpo_rag` | `reasoning_rag` | 57.0% (+45.6) | 84.7% (+78.2) | 22.4% (+2.4) | 70.8% |
<!-- ABLATION_TABLE_END -->

![Ablation Benchmarks](assets/plots/ablation_benchmarks.png)

### Hybrid RAG Grounding Evaluation (RAGAS)

Evaluated on `n=50` `MATH-500` predictions from `grpo_rag` (`results/ragas/ragas_report.json`):

| Metric | Judge LLM + Dense Embeddings | Score | Diagnostic Interpretation |
| :--- | :--- | :---: | :--- |
| **Context Recall** | `gemini-3.5-flash-lite` + `BAAI/bge-m3` | `0.0000` | Retrieved theorem snippets rarely contained the derivation steps needed for ground-truth solutions |
| **Faithfulness** | `gemini-3.5-flash-lite` + `BAAI/bge-m3` | `0.0943` | Model mostly ignored retrieved context or suffered from distractor interference |

---

## Training Dynamics

All training runs were logged to Weights & Biases and exported directly via `wandb.Api()` using [`scripts/plot_report.py`](scripts/plot_report.py).

### 1. Multi-Stage SFT Curves (Stage 1 Cold-Start & Stage 2 Replay Ablation)

![SFT Training Curves](assets/plots/sft_training_curves.png)

- **Stage 1 Cold-Start (`938 steps`, L4)**: Completion-only cross-entropy loss drops smoothly from `0.693` to `0.455` (`eval_loss = 0.437`), while mean token accuracy climbs from `82.0%` to `86.29%` on validation with zero overfitting.
- **Stage 2 Replay Ablation (`0%` vs `15%` Tulu-3 Replay)**: Both runs initialize from the same Stage 1 checkpoint. Run B (`15% replay`, `221 steps`) exhibits slightly higher cross-entropy loss (`eval_loss = 0.486` vs `0.476`) because of broader general-instruction diversity, which directly translates into better `IFEval` (`19.0%` vs `18.7%`) and `GSM8K` (`88.8%` vs `88.5%`) preservation.

### 2. GRPO Reinforcement Learning Dynamics (`350 steps`, `G=4`, `β=0.02`)

![GRPO Training Dynamics](assets/plots/grpo_dynamics.png)

- **Phase 1 — Format Reorganization (Steps 1–80)**: The policy rapidly adapts to the strict `<think>...</think>` + `\boxed{...}` reward (`format_reward` surges from `0.01` to the ceiling `+0.20`), eliminating degenerate repetition loops (`length_repetition_penalty` collapses from `-0.18` to `0.00`). This structural shift produces a controlled KL peak of `0.332` at step 80.
- **Phase 2 — KL Stabilization & Accuracy Recovery (Steps 80–350)**: Once output formatting is locked in, `β=0.02` KL regularization smoothly pulls policy divergence down to `0.096` at step 350 while reasoning length recovers and verifiable accuracy climbs (peaking at `0.450` batch accuracy / `0.529` composite reward at step 340), lifting held-out `MATH-500` to `62.8%`.

### Weights & Biases Run Registry

| Stage | Run Name | Hardware / Steps | Key Final Metrics | W&B Link |
| :--- | :--- | :--- | :--- | :--- |
| **SFT Stage 1** | `qwen25-7b-sft-stage1-no-replay` | L4 · 938 steps | `eval_loss=0.437`, `eval_tok_acc=86.29%` | [`p2lfglov`](https://wandb.ai/ch3romanii-ch3romanii/math-reasoning-grpo/runs/p2lfglov) |
| **SFT Stage 2 (Run A, 0% Replay)** | `qwen25-7b-sft-stage2-rag-no-replay` | L4 · 188 steps | `eval_loss=0.476`, `eval_tok_acc=85.41%` | [`9twvq70c`](https://wandb.ai/ch3romanii-ch3romanii/math-reasoning-grpo/runs/9twvq70c) |
| **SFT Stage 2 (Run B, 15% Replay)** | `qwen25-7b-sft-stage2-rag` | A100 · 221 steps | `eval_loss=0.486`, `eval_tok_acc=85.18%` | [`ddfrzj1m`](https://wandb.ai/ch3romanii-ch3romanii/math-reasoning-grpo/runs/ddfrzj1m) |
| **GRPO (`G=4, β=0.02`)** | `qwen25-7b-grpo-math` | A100 · 350 steps | `kl=0.096`, `reward=0.331`, `acc_reward=0.30` | [`b3ruw5zg`](https://wandb.ai/ch3romanii-ch3romanii/math-reasoning-grpo/runs/b3ruw5zg) |

---

## Key Findings & Honest Error Analysis

### 1. Why `base_4shot` Scores Low (`11.4%` MATH-500 / `6.4%` GSM8K)
`Qwen/Qwen2.5-7B` is a **pretrained base checkpoint** without instruction tuning. Even with 4-shot exemplars demonstrating `\boxed{...}`, a base model frequently continues generating new synthetic problems, terminates early, or states answers in plain prose without `\boxed{...}`. Because the evaluator enforces strict symbolic extraction on `\boxed{...}` (with `####` fallback on GSM8K), the large jump after SFT reflects both **structured Chain-of-Thought elicitation** and **reliable output-format alignment**.

### 2. Impact of the `15% Tulu-3 Replay Buffer`
Pure domain SFT often degrades general instruction-following (`sft_stage2_no_replay` drops `-1.3 pp` on `IFEval Strict`, from `20.0%` to `18.7%`). Mixing `15%` general-purpose traces from `allenai/tulu-3-sft-mixture` into Stage 2 (`sft_stage2`) mitigates forgetting (`IFEval` recovers to `19.0%`) and pushes `GSM8K` to its highest mark (`88.8%`, `+0.3 pp` over no-replay) with virtually no cost on `MATH-500` (`60.8%` vs `61.0%`).

### 3. Why Pass-Rate Filtered GRPO Works on Both Math and IFEval
Before RL, we ran `k=8` vLLM rollouts across candidate problems (`20,000` total rollouts) and retained only **`281` medium-difficulty prompts** whose SFT Stage 2 pass-rate fell inside `[0.2, 0.8]`. Removing always-correct (`>0.8`) and always-wrong (`<0.2`) prompts prevents zero-variance reward groups (`frac_reward_zero_std`) where GRPO advantages vanish. Over 350 steps:
- `MATH-500` improves `+2.0 pp` over Stage 2 SFT (`60.8%` → `62.8%`), while `GSM8K` trades `-1.0 pp` (`88.8%` → `87.8%`) for stronger hard-problem reasoning (`Avg Math` reaches `75.3%`).
- `IFEval Strict` rises to `22.0%` (`+3.0 pp` over SFT Stage 2 and `+2.0 pp` **above the base model**), showing that strict format-adherence and anti-loop RL rewards transfer positively to verifiable instruction constraints.

### 4. Honest Analysis of the Negative Result: `grpo_rag` (`-5.8 pp` MATH-500, RAGAS Recall `0.000`)
Attaching Hybrid RAG (`BGE-M3` + `Math BM25` + `RRF` + `BGE-Reranker-v2-m3`) at inference time **degraded** performance relative to pure `grpo`: `-5.8 pp` on `MATH-500` (`62.8%` → `57.0%`) and `-3.1 pp` on `GSM8K` (`87.8%` → `84.7%`), corroborated by `Context Recall = 0.000` and `Faithfulness = 0.094` on RAGAS (`n=50`). Two root causes explain this:

1. **Train–Test Distribution Shift**: Although Stage 2 SFT saw `<context>...</context>` traces, **GRPO was trained exclusively on standard context-free math prompts**. Injecting multi-paragraph `<context>` blocks at inference pushes the GRPO policy off-distribution, disrupting the reasoning cadence and format habits learned during RL.
2. **Corpus Mismatch**: General mathematical reference entries (e.g., ProofWiki-style abstract definitions and high-level theorems) rarely provide the concrete algebraic manipulations or worked computational lemmas required by competition-style `MATH-500` problems. With `Context Recall = 0.000`, retrieved snippets behave as noisy distractors rather than helpful grounding.

**Concrete Next Steps to Make Math RAG Net-Positive:**
- **RAG-Aware GRPO**: Mix `<context>` prompts (both relevant and distractor passages) directly into the GRPO rollout pool alongside the existing `rag_grounding` reward term so the RL policy explicitly learns to exploit useful lemmas and ignore noise.
- **Adaptive Retrieval Gating**: Only inject retrieved context when the `BGE-Reranker-v2-m3` cross-encoder score exceeds a calibrated confidence threshold; otherwise fall back to zero-context reasoning.
- **Computation-Oriented Index**: Replace abstract theorem definitions with an index of worked competition lemmas, identities, and solved sub-patterns aligned with Olympiad/MATH problem distributions.

---

## Engineering Highlights

- **ChatML `chat_template` Restoration for QLoRA GRPO (`src/training/train_grpo.py`)**: Loading Stage 2 LoRA adapters in Unsloth/TRL can drop `tokenizer.chat_template` when the adapter directory omits tokenizer config; `train_grpo.py` automatically detects a missing template and restores it from the base `Qwen/Qwen2.5-7B` tokenizer so GRPO rollouts render identical ChatML boundaries to SFT.
- **Sequential VRAM Unloading Before vLLM (`src/eval/evaluate.py`)**: During `reasoning_rag` evaluation, all `<context>` prompts are retrieved and formatted up front, after which `_dense_encoder` (`BAAI/bge-m3`) and `_cross_encoder` (`BAAI/bge-reranker-v2-m3`) are explicitly dereferenced with `gc.collect()` + `torch.cuda.empty_cache()` prior to vLLM initialization—preventing OOM on 24GB L4 / 40GB A100 GPUs.
- **Completion-Only Loss Masking (`src/training/train_sft.py`)**: Explicit ChatML `prompt` / `completion` separation guarantees SFT gradients are computed strictly on assistant `<think>` + answer tokens—never on system prompts, `<context>` blocks, or user queries.
- **CPU-Only Local Testability**: All heavy GPU imports (`unsloth`, `torch`, `trl`, `vllm`) are lazily deferred so the entire `pytest` suite and `--dry_run` checks execute cleanly on macOS CPU.

---

## Repository Layout

```text
├── configs/                  # YAML configs (data, sft_stage1, sft_stage2, grpo, rag, eval)
├── scripts/
│   └── plot_report.py        # W&B API + results/*.json -> 300 DPI publication-grade figures
├── assets/plots/             # Generated PNG figures embedded in this report
├── results/                  # Evaluation JSONs (5 stages) + results/ragas/ragas_report.json
├── src/
│   ├── data/                 # clean_and_decontaminate.py, distill_rag_vllm.py, verifier.py
│   ├── training/             # train_sft.py, filter_grpo_prompts.py, train_grpo.py, rewards.py
│   ├── rag/                  # chunker.py, build_index.py, retriever.py, eval_ragas.py
│   ├── eval/                 # evaluate.py, summarize_results.py
│   └── utils/                # config.py, prompts.py, llm_client.py
└── tests/                    # CPU-only pytest suite covering all pipeline stages
```

---

## Local Development & Reproducibility

### Pretrained GRPO LoRA Weights

The final GRPO LoRA adapter (`checkpoints/grpo/final`) is available on Hugging Face Hub at [`ptvnck/qwen2.5-7b-math-grpo-lora`](https://huggingface.co/ptvnck/qwen2.5-7b-math-grpo-lora) and can be loaded directly with `transformers` + `peft` on top of `Qwen/Qwen2.5-7B` (see the Model Card for a minimal inference snippet).

### Local macOS Setup (CPU-Only Testing & Plotting)

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r requirements-dev.txt
.venv/bin/ruff check src tests scripts
.venv/bin/pytest -v

# Regenerate all 3 figures from W&B logs (.env) + local results/*.json
.venv/bin/python scripts/plot_report.py
```

### End-to-End GPU Pipeline (Colab L4 / A100)

```bash
# 1. Data Engineering, Deduplication & 13-gram Decontamination
python -m src.data.clean_and_decontaminate --config configs/data.yaml

# 2. Local vLLM RAG Distillation (DeepSeek-R1-Distill-Qwen-7B, 2,500 verified traces)
python -m src.data.distill_rag_vllm --config configs/data.yaml --limit 2500

# 3. Multi-Stage SFT (Shared Stage 1 -> Stage 2 Run A [0% replay] & Run B [15% replay])
python -m src.training.train_sft --stage 1 --replay_ratio 0.0
python -m src.training.train_sft --stage 2 --replay_ratio 0.0
python -m src.training.train_sft --stage 2 --replay_ratio 0.15

# 4. Difficulty Filtering (k=8 rollouts -> pass-rate [0.2, 0.8]) & GRPO (350 steps, G=4, beta=0.02)
python -m src.training.filter_grpo_prompts --config configs/grpo.yaml --k 8
python -m src.training.train_grpo --config configs/grpo.yaml --loss_type grpo

# 5. Hybrid RAG Index & RAGAS Evaluation
python -m src.rag.build_index --config configs/rag.yaml
python -m src.rag.eval_ragas --input_path results/rag_eval_inputs.jsonl --output_path results/ragas/ragas_report.json

# 6. Unified vLLM Evaluation & README Table Sync
python -m src.eval.evaluate --run_name base_4shot --mode base_4shot
python -m src.eval.evaluate --run_name sft_stage2_no_replay --mode reasoning
python -m src.eval.evaluate --run_name sft_stage2 --mode reasoning
python -m src.eval.evaluate --run_name grpo --mode reasoning
python -m src.eval.evaluate --run_name grpo_rag --mode reasoning_rag
python -m src.eval.summarize_results --results_dir results --update_readme README.md
```
