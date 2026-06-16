# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2025-06-16

### Added
- Initial public release of the Nemotron Vietnam ML Research Agent.
- Five sub-project modules built on `nvidia/Nemotron-Personas-Vietnam`:
  1. Persona-adaptive dialogue (PhoBERT + FAISS + Claude).
  2. Cultural bias detector with cloze-probe generation and audit reports.
  3. Vietnamese style transfer via VietAI/vit5-large with BERTScore gating.
  4. Culturally-aware six-dimension sentiment analyzer.
  5. Authenticity evaluator with PhoBERT discriminator and heuristic fallback.
- Unified LLM client (Claude / OpenAI / Ollama) with exponential-backoff
  retry, streaming, and persistent cost ledger.
- HuggingFace model manager with CUDA auto-detect, 600 s idle unload,
  and TF-IDF fallback when models cannot be loaded.
- SQLite (WAL) memory manager with seven tracking tables and an
  idempotent migration register.
- APScheduler-driven weekly ArXiv + Semantic Scholar knowledge crawler
  writing into `SECOND-KNOWLEDGE-BRAIN.md`.
- FastAPI REST API with nine endpoints, Prometheus metrics, and
  `/health` + `/ready` probes.
- Click CLI mirroring the REST surface plus `train-auth`, `metrics`,
  `update-knowledge`, and `cost-report`.
- Typed configuration loader (`agent.config`) layered over
  `config/agent_config.yaml` and environment variables.
- Structured JSON logging (`agent.logging`) and a dedicated
  `agent.exceptions` hierarchy.
- Dockerfile (non-root), docker-compose with CPU/GPU/Ollama profiles.
- GitHub Actions CI/CD pipeline (lint, test, security, docker build,
  documentation publish).
- `pyproject.toml` PEP 517/518 packaging with console script
  `nemotron-vietnam-ml`.
- Comprehensive README, contributing guide, code of conduct, security
  policy, citation file, issue/PR templates, and seven runnable
  example scripts.

### Security
- Privacy mode (`PRIVACY_MODE=true`) forces all LLM calls through local
  Ollama to keep persona data on the host.
- Cost-gate enforcement raises `CostGateExceededError` when an
  experiment exceeds the configured per-run cap.

## [Unreleased]

Tracked on the `main` branch under the "next" milestone.
