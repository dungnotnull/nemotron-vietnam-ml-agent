"""Typed configuration loader.

Loads ``config/agent_config.yaml`` once, layers environment variable
overrides on top, and exposes a single :class:`AgentConfig` object
used by the orchestrator and CLI.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from agent.exceptions import ConfigurationError
from agent.logging import get_logger

log = get_logger(__name__)

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "agent_config.yaml"


@dataclass
class ServerConfig:
    host: str = "0.0.0.0"
    port: int = 8006
    workers: int = 1
    log_level: str = "info"


@dataclass
class DatasetConfig:
    name: str = "nvidia/Nemotron-Personas-Vietnam"
    max_records: int = 5000
    cache_dir: str = "data/dataset_cache"
    split_ratios: tuple[float, float, float] = (0.8, 0.1, 0.1)
    seed: int = 42


@dataclass
class LLMProviderConfig:
    model: str = ""
    max_tokens_default: int = 512
    timeout_seconds: int = 60


@dataclass
class LLMConfig:
    provider_priority: list[str] = field(default_factory=lambda: ["claude", "openai", "ollama"])
    claude: LLMProviderConfig = field(default_factory=LLMProviderConfig)
    openai: LLMProviderConfig = field(default_factory=LLMProviderConfig)
    ollama: LLMProviderConfig = field(default_factory=LLMProviderConfig)
    cost_gate_per_experiment_usd: float = 0.50


@dataclass
class QualityGates:
    dataset_min_records: int = 1000
    dialogue_min_similarity: float = 0.60
    bias_audit_min_probes: int = 50
    bias_audit_min_dimensions: int = 4
    style_bert_score_threshold: float = 0.75
    style_accuracy_threshold: float = 3.5
    sentiment_confidence_threshold: float = 0.60
    authenticity_auc_threshold: float = 0.75


@dataclass
class AgentConfig:
    name: str = "nemotron-vietnam-ml"
    version: str = "1.0.0"
    server: ServerConfig = field(default_factory=ServerConfig)
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    memory_db_path: str = "data/nemotron_agent.db"
    models_dir: str = "models"
    quality_gates: QualityGates = field(default_factory=QualityGates)
    raw: dict[str, Any] = field(default_factory=dict)


def _coerce_split_ratios(values: Any) -> tuple[float, float, float]:
    if not isinstance(values, (list, tuple)) or len(values) != 3:
        raise ConfigurationError(f"dataset.split_ratios must have 3 values, got: {values!r}")
    ratios = tuple(float(v) for v in values)
    if abs(sum(ratios) - 1.0) > 0.001:
        raise ConfigurationError(f"dataset.split_ratios must sum to 1.0, got {sum(ratios)}")
    return ratios  # type: ignore[return-value]


def _apply_env_overrides(cfg: AgentConfig) -> None:
    """Layer environment variable overrides on top of file values."""
    if val := os.getenv("HOST"):
        cfg.server.host = val
    if val := os.getenv("PORT"):
        try:
            cfg.server.port = int(val)
        except ValueError as exc:
            raise ConfigurationError(f"PORT must be an integer, got {val!r}") from exc
    if val := os.getenv("LOG_LEVEL"):
        cfg.server.log_level = val
    if val := os.getenv("MAX_PERSONA_RECORDS"):
        try:
            cfg.dataset.max_records = int(val)
        except ValueError as exc:
            raise ConfigurationError(
                f"MAX_PERSONA_RECORDS must be an integer, got {val!r}"
            ) from exc
    if val := os.getenv("DATA_DIR"):
        cfg.memory_db_path = f"{val}/nemotron_agent.db"
        cfg.dataset.cache_dir = f"{val}/dataset_cache"
    if val := os.getenv("MODELS_DIR"):
        cfg.models_dir = val
    if val := os.getenv("CLAUDE_MODEL"):
        cfg.llm.claude.model = val
    if val := os.getenv("OPENAI_MODEL"):
        cfg.llm.openai.model = val
    if val := os.getenv("OLLAMA_MODEL"):
        cfg.llm.ollama.model = val
    if val := os.getenv("COST_GATE_USD"):
        try:
            cfg.llm.cost_gate_per_experiment_usd = float(val)
        except ValueError as exc:
            raise ConfigurationError(f"COST_GATE_USD must be a float, got {val!r}") from exc


def load_config(path: str | Path | None = None) -> AgentConfig:
    """Load and validate configuration from YAML plus environment.

    Parameters
    ----------
    path:
        Optional explicit path to a YAML config file. Defaults to
        ``config/agent_config.yaml`` next to the project root.
    """
    config_path = Path(path) if path else DEFAULT_CONFIG_PATH
    if not config_path.exists():
        log.warning("Config file %s not found; using defaults", config_path)
        raw: dict[str, Any] = {}
    else:
        try:
            with config_path.open(encoding="utf-8") as fh:
                raw = yaml.safe_load(fh) or {}
        except yaml.YAMLError as exc:
            raise ConfigurationError(f"Invalid YAML in {config_path}: {exc}") from exc

    cfg = AgentConfig()
    cfg.raw = raw

    agent_section = raw.get("agent", {}) or {}
    cfg.name = agent_section.get("name", cfg.name)
    cfg.version = agent_section.get("version", cfg.version)

    server_section = raw.get("server", {}) or {}
    cfg.server = ServerConfig(
        host=server_section.get("host", cfg.server.host),
        port=int(server_section.get("port", cfg.server.port)),
        workers=int(server_section.get("workers", cfg.server.workers)),
        log_level=server_section.get("log_level", cfg.server.log_level),
    )

    dataset_section = raw.get("dataset", {}) or {}
    cfg.dataset = DatasetConfig(
        name=dataset_section.get("name", cfg.dataset.name),
        max_records=int(dataset_section.get("max_records", cfg.dataset.max_records)),
        cache_dir=dataset_section.get("cache_dir", cfg.dataset.cache_dir),
        split_ratios=_coerce_split_ratios(
            dataset_section.get("split_ratios", cfg.dataset.split_ratios)
        ),
        seed=int(dataset_section.get("seed", cfg.dataset.seed)),
    )

    llm_section = raw.get("llm", {}) or {}
    cfg.llm = LLMConfig(
        provider_priority=list(llm_section.get("provider_priority", cfg.llm.provider_priority)),
        claude=LLMProviderConfig(
            model=llm_section.get("claude", {}).get("model", "claude-sonnet-4-6"),
            max_tokens_default=int(llm_section.get("claude", {}).get("max_tokens_default", 512)),
            timeout_seconds=int(llm_section.get("claude", {}).get("timeout_seconds", 60)),
        ),
        openai=LLMProviderConfig(
            model=llm_section.get("openai", {}).get("model", "gpt-4o-mini"),
            max_tokens_default=int(llm_section.get("openai", {}).get("max_tokens_default", 512)),
            timeout_seconds=int(llm_section.get("openai", {}).get("timeout_seconds", 60)),
        ),
        ollama=LLMProviderConfig(
            model=llm_section.get("ollama", {}).get("model", "llama3"),
            max_tokens_default=int(llm_section.get("ollama", {}).get("max_tokens_default", 512)),
            timeout_seconds=int(llm_section.get("ollama", {}).get("timeout_seconds", 120)),
        ),
        cost_gate_per_experiment_usd=float(llm_section.get("cost_gate_per_experiment_usd", 0.50)),
    )

    memory_section = raw.get("memory", {}) or {}
    cfg.memory_db_path = memory_section.get("db_path", cfg.memory_db_path)

    hf_section = raw.get("hf_models", {}) or {}
    cfg.models_dir = hf_section.get("cache_dir", cfg.models_dir)

    gates_section = raw.get("quality_gates", {}) or {}
    cfg.quality_gates = QualityGates(
        dataset_min_records=int(
            gates_section.get("dataset_min_records", cfg.quality_gates.dataset_min_records)
        ),
        dialogue_min_similarity=float(
            gates_section.get("dialogue_min_similarity", cfg.quality_gates.dialogue_min_similarity)
        ),
        bias_audit_min_probes=int(
            gates_section.get("bias_audit_min_probes", cfg.quality_gates.bias_audit_min_probes)
        ),
        bias_audit_min_dimensions=int(
            gates_section.get(
                "bias_audit_min_dimensions", cfg.quality_gates.bias_audit_min_dimensions
            )
        ),
        style_bert_score_threshold=float(
            gates_section.get(
                "style_bert_score_threshold", cfg.quality_gates.style_bert_score_threshold
            )
        ),
        style_accuracy_threshold=float(
            gates_section.get(
                "style_accuracy_threshold", cfg.quality_gates.style_accuracy_threshold
            )
        ),
        sentiment_confidence_threshold=float(
            gates_section.get(
                "sentiment_confidence_threshold", cfg.quality_gates.sentiment_confidence_threshold
            )
        ),
        authenticity_auc_threshold=float(
            gates_section.get(
                "authenticity_auc_threshold", cfg.quality_gates.authenticity_auc_threshold
            )
        ),
    )

    _apply_env_overrides(cfg)
    log.debug("Configuration loaded from %s", config_path)
    return cfg


_cached_config: AgentConfig | None = None


def get_config(reload: bool = False) -> AgentConfig:
    """Return a process-wide cached config (unless ``reload=True``)."""
    global _cached_config
    if _cached_config is None or reload:
        _cached_config = load_config()
    return _cached_config
