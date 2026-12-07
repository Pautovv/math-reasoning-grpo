"""Configuration schemas and YAML/.env loaders for math-reasoning-grpo."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field, field_validator

DEFAULT_TARGET_MODULES: list[str] = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]

_ENV_VAR_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def find_repo_root(start: Path | None = None) -> Path:
    """Locate repository root by walking upward until configs/ or pyproject.toml is found."""
    current = (start or Path(__file__)).resolve()
    if current.is_file():
        current = current.parent
    for candidate in (current, *current.parents):
        if (candidate / "pyproject.toml").exists() or (candidate / "configs").is_dir():
            return candidate
    return Path.cwd().resolve()


class EnvSettings(BaseModel):
    """Runtime environment variables loaded from `.env` and process environment."""

    hf_token: str | None = None
    wandb_api_key: str | None = None
    gemini_api_key: str
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai/"
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_fallback_model: str = "gemini-3.1-flash-lite"
    gdrive_root: str = "/content/drive/MyDrive/math-reasoning-grpo"
    datasphere_project_id: str | None = None
    yc_oauth_token: str | None = None
    yc_iam_token: str | None = None

    @field_validator("gemini_api_key")
    @classmethod
    def _validate_gemini_api_key(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("GEMINI_API_KEY must be set and non-empty")
        return cleaned

    @field_validator("gemini_base_url")
    @classmethod
    def _normalize_base_url(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("GEMINI_BASE_URL must not be empty")
        return cleaned

    def to_env_map(self) -> dict[str, str]:
        """Return uppercase environment variable mapping for `${VAR}` interpolation."""
        mapping: dict[str, str] = {
            "GEMINI_API_KEY": self.gemini_api_key,
            "GEMINI_BASE_URL": self.gemini_base_url,
            "GEMINI_MODEL": self.gemini_model,
            "GEMINI_FALLBACK_MODEL": self.gemini_fallback_model,
            "GDRIVE_ROOT": self.gdrive_root,
        }
        if self.hf_token:
            mapping["HF_TOKEN"] = self.hf_token
        if self.wandb_api_key:
            mapping["WANDB_API_KEY"] = self.wandb_api_key
        if self.datasphere_project_id:
            mapping["DATASPHERE_PROJECT_ID"] = self.datasphere_project_id
        return mapping


def load_env(env_path: str | Path | None = None, *, override: bool = False) -> EnvSettings:
    """Load `.env` file (if present) and validate required environment settings."""
    if env_path is not None:
        resolved = Path(env_path)
        if not resolved.exists():
            raise FileNotFoundError(f".env file not found: {resolved}")
        load_dotenv(dotenv_path=resolved, override=override)
    else:
        default_env = find_repo_root() / ".env"
        if default_env.exists():
            load_dotenv(dotenv_path=default_env, override=override)

    return EnvSettings(
        hf_token=os.environ.get("HF_TOKEN") or None,
        wandb_api_key=os.environ.get("WANDB_API_KEY") or None,
        gemini_api_key=os.environ.get("GEMINI_API_KEY", ""),
        gemini_base_url=os.environ.get(
            "GEMINI_BASE_URL",
            "https://generativelanguage.googleapis.com/v1beta/openai/",
        ),
        gemini_model=os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite"),
        gemini_fallback_model=os.environ.get("GEMINI_FALLBACK_MODEL", "gemini-3.1-flash-lite"),
        gdrive_root=os.environ.get("GDRIVE_ROOT", "/content/drive/MyDrive/math-reasoning-grpo"),
        datasphere_project_id=os.environ.get("DATASPHERE_PROJECT_ID") or None,
        yc_oauth_token=os.environ.get("YC_OAUTH_TOKEN") or os.environ.get("YC_TOKEN") or None,
        yc_iam_token=os.environ.get("YC_IAM_TOKEN") or None,
    )


def interpolate_env_vars(obj: Any, env_map: Mapping[str, str]) -> Any:
    """Recursively expand `${VAR}` placeholders inside parsed YAML structures."""
    if isinstance(obj, str):
        def _replace(match: re.Match[str]) -> str:
            var_name = match.group(1)
            if var_name in env_map:
                return env_map[var_name]
            if var_name in os.environ:
                return os.environ[var_name]
            raise ValueError(f"Unresolved environment placeholder '${{{var_name}}}' in config")

        return _ENV_VAR_PATTERN.sub(_replace, obj)
    if isinstance(obj, list):
        return [interpolate_env_vars(item, env_map) for item in obj]
    if isinstance(obj, dict):
        return {key: interpolate_env_vars(val, env_map) for key, val in obj.items()}
    return obj


class LoraConfig(BaseModel):
    """LoRA adapter configuration shared across SFT and GRPO stages."""

    r: int = Field(default=32, ge=1)
    alpha: int = Field(default=64, ge=1)
    dropout: float = Field(default=0.0, ge=0.0, le=1.0)
    bias: Literal["none", "all", "lora_only"] = "none"
    target_modules: list[str] = Field(default_factory=lambda: list(DEFAULT_TARGET_MODULES))
    use_rslora: bool = False


class WandbConfig(BaseModel):
    """Weights & Biases tracking settings."""

    enabled: bool = True
    project: str = "math-reasoning-grpo"
    run_name: str
    tags: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Data pipeline config (`configs/data.yaml`)
# ---------------------------------------------------------------------------


class DataSourceSpec(BaseModel):
    """Specification for a HuggingFace or local dataset source."""

    name: str
    hf_dataset: str
    subset: str | None = None
    split: str = "train"
    stage: Literal["stage1", "stage2", "grpo", "rag_corpus", "replay"]
    max_samples: int | None = Field(default=None, ge=1)
    skip_samples: int = Field(default=0, ge=0)
    weight: float = Field(default=1.0, gt=0.0)


class DedupConfig(BaseModel):
    """MinHash deduplication and benchmark decontamination settings."""

    minhash_num_perm: int = Field(default=128, ge=16)
    jaccard_threshold: float = Field(default=0.85, gt=0.0, le=1.0)
    ngram_size: int = Field(default=5, ge=2)
    decontamination_ngram_size: int = Field(default=13, ge=3)
    decontamination_embedding_threshold: float | None = Field(default=0.90, gt=0.0, le=1.0)
    eval_contamination_benchmarks: list[str] = Field(
        default_factory=lambda: ["gsm8k", "math500", "aime24"]
    )


class FilteringConfig(BaseModel):
    """Quality and mathematical answer verification filters."""

    min_question_chars: int = Field(default=20, ge=1)
    max_question_chars: int = Field(default=4096, ge=64)
    min_solution_chars: int = Field(default=32, ge=1)
    max_solution_chars: int = Field(default=16384, ge=128)
    min_think_chars: int = Field(default=20, ge=1)
    repetition_ngram_size: int = Field(default=8, ge=3)
    repetition_max_repeats: int = Field(default=4, ge=2)
    repetition_max_ratio: float = Field(default=0.35, gt=0.0, le=1.0)
    require_sympy_verifiable: bool = True
    drop_unboxed_answers: bool = True


class RAGDistillationConfig(BaseModel):
    """Gemini teacher distillation settings for RAG reasoning traces."""

    enabled: bool = True
    num_examples: int = Field(default=2500, ge=1)
    distractor_ratio: float = Field(default=0.4, ge=0.0, le=1.0)
    max_context_docs: int = Field(default=5, ge=1)
    max_concurrency: int = Field(default=3, ge=1)
    rpm_limit: int = Field(default=15, ge=1)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    output_file: str


class SplitsConfig(BaseModel):
    """Train/validation split, stage caps, and replay buffer settings."""

    val_ratio: float = Field(default=0.05, gt=0.0, lt=0.5)
    stratify_by_source: bool = True
    stage1_target_samples: int = Field(default=15000, ge=1)
    stage2_target_samples: int = Field(default=3000, ge=1)
    replay_ratio: float = Field(default=0.15, ge=0.0, lt=0.5)
    output_formats: list[Literal["jsonl", "parquet"]] = Field(
        default_factory=lambda: ["jsonl", "parquet"]
    )
    report_file: str = "${GDRIVE_ROOT}/data/processed/data_pipeline_report.json"


class DataConfig(BaseModel):
    """Top-level data preparation configuration."""

    seed: int = 42
    gdrive_data_dir: str
    raw_dir: str
    processed_dir: str
    rag_corpus_dir: str
    sources: list[DataSourceSpec] = Field(min_length=1)
    dedup: DedupConfig
    filtering: FilteringConfig
    rag_distillation: RAGDistillationConfig
    splits: SplitsConfig


# ---------------------------------------------------------------------------
# SFT config (`configs/sft_stage1.yaml`, `configs/sft_stage2.yaml`)
# ---------------------------------------------------------------------------


class SFTTrainingConfig(BaseModel):
    """Trainer hyperparameters for Unsloth/TRL SFT."""

    num_train_epochs: float = Field(default=1.0, gt=0.0)
    max_steps: int = -1
    per_device_train_batch_size: int = Field(default=4, ge=1)
    per_device_eval_batch_size: int = Field(default=4, ge=1)
    gradient_accumulation_steps: int = Field(default=4, ge=1)
    learning_rate: float = Field(default=2.0e-4, gt=0.0)
    lr_scheduler_type: str = "cosine"
    warmup_ratio: float = Field(default=0.05, ge=0.0, le=0.5)
    weight_decay: float = Field(default=0.01, ge=0.0)
    max_grad_norm: float = Field(default=1.0, gt=0.0)
    optim: str = "adamw_8bit"
    gradient_checkpointing: str | bool = "unsloth"
    logging_steps: int = Field(default=10, ge=1)
    eval_steps: int = Field(default=100, ge=1)
    save_steps: int = Field(default=100, ge=1)
    save_total_limit: int = Field(default=3, ge=1)
    seed: int = 42


class SFTConfig(BaseModel):
    """Configuration for Multi-Stage SFT (Stage 1 foundation or Stage 2 RAG + long CoT)."""

    stage: Literal["stage1", "stage2"]
    model_name: str = "Qwen/Qwen2.5-7B"
    init_adapter_path: str | None = None
    load_in_4bit: bool = False
    bf16: bool = False
    fp16: bool = True
    attn_implementation: Literal["sdpa", "eager", "flash_attention_2"] = "sdpa"
    max_seq_length: int = Field(default=4096, ge=512)
    lora: LoraConfig = Field(default_factory=LoraConfig)
    dataset_path: str
    val_dataset_path: str | None = None
    rag_dataset_path: str | None = None
    packing: bool = False
    completion_only_loss: bool = True
    training: SFTTrainingConfig
    output_dir: str
    wandb: WandbConfig


# ---------------------------------------------------------------------------
# GRPO config (`configs/grpo.yaml`)
# ---------------------------------------------------------------------------


class GRPOVLLMConfig(BaseModel):
    """Colocated vLLM rollout engine settings for GRPO."""

    enabled: bool = True
    gpu_memory_utilization: float = Field(default=0.5, gt=0.1, le=0.95)
    max_lora_rank: int = Field(default=32, ge=1)
    dtype: str = "bfloat16"
    attention_backend: str = ""
    use_v1: bool = False


class GRPORewardWeights(BaseModel):
    """Weights and thresholds for verifiable math + formatting + anti-loop rewards."""

    accuracy: float = Field(default=1.0, ge=0.0)
    format_strict: float = Field(default=0.2, ge=0.0)
    format_soft: float = Field(default=0.1, ge=0.0)
    rag_grounding: float = Field(default=0.2, ge=0.0)
    length_penalty: float = Field(default=0.3, ge=0.0)
    soft_token_limit: int = Field(default=1536, ge=128)
    hard_token_limit: int = Field(default=2048, ge=128)


class GRPOPromptFilterConfig(BaseModel):
    """vLLM pass-rate filtering settings for removing zero-variance GRPO prompts."""

    num_samples: int = Field(default=8, ge=2)
    min_pass_rate: float = Field(default=0.2, ge=0.0, le=1.0)
    max_pass_rate: float = Field(default=0.8, ge=0.0, le=1.0)
    temperature: float = Field(default=0.8, gt=0.0)
    top_p: float = Field(default=0.95, gt=0.0, le=1.0)
    max_tokens: int = Field(default=2048, ge=64)
    output_path: str = "${GDRIVE_ROOT}/data/processed/grpo_filtered_train.jsonl"


class GRPOTrainingConfig(BaseModel):
    """TRL GRPOTrainer hyperparameters tuned for A100 40GB."""

    num_train_epochs: float = Field(default=1.0, gt=0.0)
    max_steps: int = 350
    num_generations: int = Field(default=6, ge=2)
    max_prompt_length: int = Field(default=1024, ge=128)
    max_completion_length: int = Field(default=2048, ge=128)
    per_device_train_batch_size: int = Field(default=1, ge=1)
    gradient_accumulation_steps: int = Field(default=8, ge=1)
    learning_rate: float = Field(default=5.0e-6, gt=0.0)
    lr_scheduler_type: str = "cosine"
    warmup_ratio: float = Field(default=0.05, ge=0.0, le=0.5)
    weight_decay: float = Field(default=0.01, ge=0.0)
    max_grad_norm: float = Field(default=0.5, gt=0.0)
    beta: float = Field(default=0.02, ge=0.0)
    loss_type: Literal["grpo", "dr_grpo"] = "grpo"
    scale_rewards: bool = True
    temperature: float = Field(default=0.8, gt=0.0)
    top_p: float = Field(default=0.95, gt=0.0, le=1.0)
    optim: str = "adamw_8bit"
    logging_steps: int = Field(default=5, ge=1)
    save_steps: int = Field(default=50, ge=1)
    save_total_limit: int = Field(default=5, ge=1)
    seed: int = 42


class GRPOConfig(BaseModel):
    """Top-level GRPO RL post-training configuration."""

    model_name: str = "Qwen/Qwen2.5-7B"
    init_adapter_path: str | None = None
    load_in_4bit: bool = False
    bf16: bool = False
    fp16: bool = True
    attn_implementation: Literal["sdpa", "eager", "flash_attention_2"] = "sdpa"
    lora: LoraConfig = Field(default_factory=LoraConfig)
    vllm: GRPOVLLMConfig = Field(default_factory=GRPOVLLMConfig)
    prompt_filter: GRPOPromptFilterConfig = Field(default_factory=GRPOPromptFilterConfig)
    dataset_path: str
    val_dataset_path: str | None = None
    rewards: GRPORewardWeights = Field(default_factory=GRPORewardWeights)
    training: GRPOTrainingConfig = Field(default_factory=GRPOTrainingConfig)
    output_dir: str
    wandb: WandbConfig


# ---------------------------------------------------------------------------
# Hybrid RAG config (`configs/rag.yaml`)
# ---------------------------------------------------------------------------


class ChunkingConfig(BaseModel):
    """Chunking settings for theorem/lemma knowledge base."""

    chunk_size_chars: int = Field(default=900, ge=100)
    chunk_overlap_chars: int = Field(default=150, ge=0)
    preserve_latex_blocks: bool = True


class DenseRetrieverConfig(BaseModel):
    """Dense embedding and FAISS vector index settings."""

    model_name: str = "BAAI/bge-m3"
    device: str = "cuda"
    batch_size: int = Field(default=64, ge=1)
    normalize_embeddings: bool = True
    faiss_index_type: Literal["FlatIP", "IVFFlat", "HNSW"] = "FlatIP"
    top_k: int = Field(default=20, ge=1)


class SparseRetrieverConfig(BaseModel):
    """BM25 lexical retrieval settings."""

    tokenizer: Literal["math_aware", "whitespace"] = "math_aware"
    k1: float = Field(default=1.5, gt=0.0)
    b: float = Field(default=0.75, ge=0.0, le=1.0)
    top_k: int = Field(default=20, ge=1)


class FusionConfig(BaseModel):
    """Reciprocal Rank Fusion (RRF) settings."""

    method: Literal["rrf", "weighted"] = "rrf"
    rrf_k: int = Field(default=60, ge=1)
    dense_weight: float = Field(default=0.6, ge=0.0)
    sparse_weight: float = Field(default=0.4, ge=0.0)
    candidate_k: int = Field(default=20, ge=1)


class RerankerConfig(BaseModel):
    """Cross-encoder reranker settings."""

    enabled: bool = True
    model_name: str = "BAAI/bge-reranker-v2-m3"
    device: str = "cuda"
    batch_size: int = Field(default=16, ge=1)
    top_k: int = Field(default=5, ge=1)
    min_score: float | None = None


class RAGConfig(BaseModel):
    """Top-level Hybrid RAG configuration."""

    corpus_path: str
    index_dir: str
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    dense: DenseRetrieverConfig = Field(default_factory=DenseRetrieverConfig)
    sparse: SparseRetrieverConfig = Field(default_factory=SparseRetrieverConfig)
    fusion: FusionConfig = Field(default_factory=FusionConfig)
    reranker: RerankerConfig = Field(default_factory=RerankerConfig)
    max_context_chars: int = Field(default=4000, ge=256)


# ---------------------------------------------------------------------------
# Evaluation config (`configs/eval.yaml`)
# ---------------------------------------------------------------------------


class EvalVLLMConfig(BaseModel):
    """vLLM inference engine settings for evaluation."""

    gpu_memory_utilization: float = Field(default=0.85, gt=0.1, le=0.98)
    max_model_len: int = Field(default=8192, ge=1024)
    tensor_parallel_size: int = Field(default=1, ge=1)
    enable_lora: bool = True
    max_lora_rank: int = Field(default=32, ge=1)
    dtype: str = "bfloat16"
    attention_backend: str = ""
    use_v1: bool = False


class GenerationConfig(BaseModel):
    """Decoding parameters for pass@1 / majority voting evaluation."""

    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    max_tokens: int = Field(default=2048, ge=64)
    n_samples: int = Field(default=1, ge=1)


class BenchmarkSpec(BaseModel):
    """Benchmark dataset evaluation specification."""

    name: str
    dataset: str
    split: str = "test"
    subset: str | None = None
    use_rag: bool = False
    max_samples: int | None = Field(default=None, ge=1)


class RAGASConfig(BaseModel):
    """RAGAS judge configuration using Google AI Studio OpenAI-compatible API."""

    enabled: bool = True
    metrics: list[str] = Field(
        default_factory=lambda: [
            "faithfulness",
            "answer_relevancy",
            "context_precision",
            "context_recall",
        ]
    )
    max_samples: int = Field(default=200, ge=1)
    batch_size: int = Field(default=8, ge=1)
    use_env_gemini_endpoint: bool = True


class EvalConfig(BaseModel):
    """Top-level evaluation configuration."""

    model_name: str = "Qwen/Qwen2.5-7B"
    adapter_path: str | None = None
    bf16: bool = False
    fp16: bool = True
    output_dir: str
    vllm: EvalVLLMConfig = Field(default_factory=EvalVLLMConfig)
    generation: GenerationConfig = Field(default_factory=GenerationConfig)
    benchmarks: list[BenchmarkSpec] = Field(min_length=1)
    ragas: RAGASConfig = Field(default_factory=RAGASConfig)


class ProjectConfigs(BaseModel):
    """Aggregated bundle of all project YAML configurations."""

    data: DataConfig
    sft_stage1: SFTConfig
    sft_stage2: SFTConfig
    grpo: GRPOConfig
    rag: RAGConfig
    eval: EvalConfig


def load_yaml_config[TConfig: BaseModel](
    path: str | Path,
    model_cls: type[TConfig],
    *,
    env: EnvSettings | None = None,
) -> TConfig:
    """Load a YAML config file, expand `${VAR}` placeholders, and validate with Pydantic."""
    resolved_path = Path(path)
    if not resolved_path.exists():
        raise FileNotFoundError(f"Config file not found: {resolved_path}")

    raw_text = resolved_path.read_text(encoding="utf-8")
    parsed = yaml.safe_load(raw_text)
    if not isinstance(parsed, dict):
        raise ValueError(f"Expected YAML mapping at root of {resolved_path}")

    active_env = env or load_env()
    expanded = interpolate_env_vars(parsed, active_env.to_env_map())
    return model_cls.model_validate(expanded)


def load_data_config(path: str | Path = "configs/data.yaml", env: EnvSettings | None = None) -> DataConfig:
    return load_yaml_config(path, DataConfig, env=env)


def load_sft_config(path: str | Path = "configs/sft_stage1.yaml", env: EnvSettings | None = None) -> SFTConfig:
    return load_yaml_config(path, SFTConfig, env=env)


def load_grpo_config(path: str | Path = "configs/grpo.yaml", env: EnvSettings | None = None) -> GRPOConfig:
    return load_yaml_config(path, GRPOConfig, env=env)


def load_rag_config(path: str | Path = "configs/rag.yaml", env: EnvSettings | None = None) -> RAGConfig:
    return load_yaml_config(path, RAGConfig, env=env)


def load_eval_config(path: str | Path = "configs/eval.yaml", env: EnvSettings | None = None) -> EvalConfig:
    return load_yaml_config(path, EvalConfig, env=env)


def load_all_configs(
    config_dir: str | Path = "configs",
    *,
    env: EnvSettings | None = None,
) -> ProjectConfigs:
    """Load and validate all 6 YAML configurations from `config_dir`."""
    base = Path(config_dir)
    active_env = env or load_env()
    return ProjectConfigs(
        data=load_data_config(base / "data.yaml", env=active_env),
        sft_stage1=load_sft_config(base / "sft_stage1.yaml", env=active_env),
        sft_stage2=load_sft_config(base / "sft_stage2.yaml", env=active_env),
        grpo=load_grpo_config(base / "grpo.yaml", env=active_env),
        rag=load_rag_config(base / "rag.yaml", env=active_env),
        eval=load_eval_config(base / "eval.yaml", env=active_env),
    )
