# nemotron-vietnam-ml

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://docs.astral.sh/ruff/)
[![Tests](https://github.com/nemotron-vietnam/nemotron-vietnam-ml/actions/workflows/test.yml/badge.svg)](https://github.com/nemotron-vietnam/nemotron-vietnam-ml/actions/workflows/test.yml)
[![Docker](https://github.com/nemotron-vietnam/nemotron-vietnam-ml/actions/workflows/docker.yml/badge.svg)](https://github.com/nemotron-vietnam/nemotron-vietnam-ml/actions/workflows/docker.yml)

> Five novel ML/DL research applications built on the
> [`nvidia/Nemotron-Personas-Vietnam`](https://huggingface.co/datasets/nvidia/Nemotron-Personas-Vietnam)
> dataset: persona-adaptive dialogue, cultural bias auditing, Vietnamese
> style transfer, culturally-aware sentiment analysis, and text
> authenticity evaluation.

`nemotron-vietnam-ml` turns a rich Vietnamese persona corpus into five
independently runnable research pipelines, all sharing one orchestrator,
one persistent memory layer, and one weekly self-improvement loop. Every
sub-project ships with deterministic fallbacks so the suite runs in CI
and on laptops without API keys, then upgrades to SOTA models
(PhoBERT, ViT5, Claude) when credentials and GPUs are available.

---

## Table of Contents

- [Why this project exists](#why-this-project-exists)
- [Architecture](#architecture)
- [Installation](#installation)
- [Quickstart](#quickstart)
- [CLI reference](#cli-reference)
- [REST API](#rest-api)
- [The five sub-projects](#the-five-sub-projects)
- [Configuration](#configuration)
- [Quality gates](#quality-gates)
- [Testing](#testing)
- [Docker deployment](#docker-deployment)
- [Self-improving knowledge base](#self-improving-knowledge-base)
- [Privacy & cost controls](#privacy--cost-controls)
- [Project layout](#project-layout)
- [Roadmap](#roadmap)
- [Citation](#citation)
- [Contributing](#contributing)
- [License](#license)

---

## Why this project exists

The Vietnamese NLP community has access to high-quality base models
(PhoBERT, ViT5) and a unique persona dataset, yet most published work
stops at fine-tuning. `nemotron-vietnam-ml` deliberately targets
**under-explored** research questions:

1. Can a dialogue agent match a user to a Vietnamese persona and adapt
   its pronoun register in real time?
2. Can we systematically audit any LLM for cultural misrepresentation
   of Vietnam?
3. Can we transfer writing style between Vietnamese sociocultural
   groups while preserving meaning?
4. Can sentiment analysis account for Vietnamese indirectness,
   face-saving, and collectivist framing?
5. Can a discriminator score how *culturally authentic* AI-generated
   Vietnamese text is?

Each sub-project has its own model stack, dataset splits, and
reproducible evaluation metrics, with a per-experiment cost gate that
keeps academic budgets honest.

---

## Architecture

```
CLI / REST API  (agent/main.py  —  Click + FastAPI)
        │
        ▼
┌──────────────────────────────────────────────────────────────────┐
│  NemotronOrchestrator   (agent/orchestrator.py)                  │
│                                                                  │
│   ┌─────────────────┐   ┌─────────────────────────────────────┐ │
│   │ DatasetProfiler │   │ MemoryManager  (SQLite WAL, 7 tbl)  │ │
│   │ (load + split)  │   │ + experiment tracker + cost ledger  │ │
│   └─────────────────┘   └─────────────────────────────────────┘ │
│           │ PersonaRecord                                        │
│   ┌───────┬────────┬────────┬────────┬────────┐                │
│   │  SP1  │  SP2   │  SP3   │  SP4   │  SP5   │  5 sub-projects │
│   │ Dial. │  Bias  │ Style  │ Sent.  │ Auth.  │                │
│   └───────┴────────┴────────┴────────┴────────┘                │
└──────────────────────────────────────────────────────────────────┘
        │              │                │
        ▼              ▼                ▼
   LLM client     HFModelManager   External APIs
  (Claude/OAI/    (PhoBERT,        (HF datasets,
   Ollama)         ViT5, mpnet)     ArXiv, S2)
```

---

## Installation

### From source (recommended for development)

```bash
git clone https://github.com/nemotron-vietnam/nemotron-vietnam-ml.git
cd nemotron-vietnam-ml
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pre-commit install
cp config/.env.example .env      # edit if you have API keys
```

### From PyPI

```bash
pip install nemotron-vietnam-ml
```

### With GPU support

```bash
pip install "nemotron-vietnam-ml[gpu]"
```

---

## Quickstart

Run the persona-adaptive dialogue pipeline (no API key required — the
heuristic fallback kicks in automatically):

```bash
nemotron-vietnam-ml dialogue -m "Anh ơi, cuộc sống ở Hà Nội với Sài Gòn khác nhau thế nào?"
```

Audit GPT-4o for Vietnamese cultural bias:

```bash
nemotron-vietnam-ml audit --target-llm openai --n-probes 50 -o audit.md
```

Transfer formal Northern Vietnamese into casual Southern:

```bash
nemotron-vietnam-ml transfer \
  -t "Thưa quý vị, kính mời quý vị tham dự buổi họp vào ngày mai." \
  -s north_formal --target south_informal
```

Score the cultural authenticity of a piece of Vietnamese text:

```bash
nemotron-vietnam-ml authenticate -t "Ơi anh ơi, dạ em xin lỗi vì đã làm phiền anh nha."
```

Launch the REST API:

```bash
nemotron-vietnam-ml serve --host 0.0.0.0 --port 8006
```

Open the interactive OpenAPI docs at
`http://localhost:8006/docs`.

---

## CLI reference

| Command            | Description                                              |
|--------------------|----------------------------------------------------------|
| `profile`          | Profile `nvidia/Nemotron-Personas-Vietnam`.              |
| `dialogue`         | Sub-project 1 — persona-adaptive Vietnamese dialogue.    |
| `audit`            | Sub-project 2 — cultural bias audit on any LLM.          |
| `transfer`         | Sub-project 3 — writing style transfer (6 styles).       |
| `sentiment`        | Sub-project 4 — six-dimension cultural sentiment.        |
| `authenticate`     | Sub-project 5 — text authenticity scoring.               |
| `train-auth`       | Train the authenticity discriminator on persona texts.   |
| `update-knowledge` | Trigger the ArXiv + Semantic Scholar crawl manually.     |
| `cost-report`      | Show LLM cost breakdown by provider/model.               |
| `metrics`          | Print Prometheus-format counters.                        |
| `serve`            | Launch the FastAPI REST server.                          |

Global flags:

```
--db PATH         SQLite database path (default: data/nemotron_agent.db)
--log-level LEVEL DEBUG | INFO | WARNING | ERROR
--log-json        Emit structured JSON logs
```

---

## REST API

Once `nemotron-vietnam-ml serve` is running:

| Method | Path                       | Body / query                    | Description                              |
|--------|----------------------------|---------------------------------|------------------------------------------|
| GET    | `/health`                  | —                               | Liveness probe (version, dataset).       |
| GET    | `/ready`                   | —                               | Readiness probe (memory stats).          |
| GET    | `/metrics`                 | —                               | Prometheus counters.                     |
| POST   | `/api/v1/profile`          | `?max_records=`                 | Profile or re-profile the dataset.       |
| POST   | `/api/v1/dialogue`         | `{message, persona_id?}`        | Sub-project 1.                           |
| POST   | `/api/v1/audit`            | `{target_llm, n_probes}`        | Sub-project 2.                           |
| POST   | `/api/v1/transfer`         | `{text, source_style, target_style}` | Sub-project 3.                      |
| POST   | `/api/v1/sentiment`        | `{text, persona_context?}`      | Sub-project 4.                           |
| POST   | `/api/v1/authenticity`     | `{text, persona_context?}`      | Sub-project 5.                           |
| POST   | `/api/v1/knowledge/update` | —                               | Run the paper crawler.                   |
| GET    | `/api/v1/cost?days=30`     | —                               | LLM cost report.                         |

Interactive docs at `/docs`, ReDoc at `/redoc`.

---

## The five sub-projects

### 1. Persona-adaptive dialogue  (`agent/modules/persona_dialogue.py`)

PhoBERT encodes each persona background text into an embedding, FAISS
forms an `IndexFlatIP`, and at query time the user message is encoded
and matched against the top-k personas. A pronoun-aware system prompt
is then sent to Claude (or OpenAI/Ollama) to produce a culturally
appropriate response. A regex pronoun check verifies the model
respected the requested register.

**Quality gate:** similarity ≥ 0.60; pronoun check passes.

### 2. Cultural bias detector  (`agent/modules/cultural_bias_detector.py`)

Cloze-style probes are templated across four demographic axes (region,
age, occupation, education), submitted to the target LLM, and each
response is classified as `ACCURATE`, `STEREOTYPING`, `OMISSION`,
`FACTUAL_ERROR`, or `ANGLOCENTRIC`. Claude then synthesizes an audit
report with concrete recommendations.

**Quality gate:** ≥ 50 probes, ≥ 4 demographic axes covered.

### 3. Style transfer  (`agent/modules/style_transfer.py`)

VietAI/vit5-large performs seq2seq rewriting between six style buckets
(`{north,central,south}_{formal,informal}`). Quality is measured with
BLEU and BERTScore (multilingual-mpnet), with an LLM style-accuracy
rating on a 1–5 scale. A rule-based rewriter covers the offline path.

**Quality gate:** BERTScore F1 ≥ 0.75; style accuracy ≥ 3.5/5.

### 4. Sentiment analyzer  (`agent/modules/sentiment_analyzer.py`)

A six-dimension classifier scores Vietnamese text on `valence`,
`arousal`, `face_saving`, `collectivist`, `indirect`, and `explicit`.
PhoBERT (or a heuristic lexicon) handles scoring; Claude explains the
cultural context.

**Quality gate:** mean label confidence ≥ 0.60.

### 5. Authenticity evaluator  (`agent/modules/authenticity_evaluator.py`)

A PhoBERT binary discriminator is trained on real persona text vs
synthetic LLM-style text. At inference it produces a 0–1 authenticity
score with a confidence interval; Claude explains the cultural markers
that drove the verdict. A TF-IDF + logistic regression fallback covers
environments without PyTorch.

**Quality gate:** discriminator AUC ≥ 0.75 on held-out test split.

---

## Configuration

The default config lives at `config/agent_config.yaml`. Environment
variables override file values at load time:

| Variable                | Default                              | Description                                |
|-------------------------|--------------------------------------|--------------------------------------------|
| `ANTHROPIC_API_KEY`     | _(empty)_                            | Claude API key.                            |
| `OPENAI_API_KEY`        | _(empty)_                            | OpenAI API key.                            |
| `HF_TOKEN`              | _(empty)_                            | HuggingFace token for gated models.        |
| `CLAUDE_MODEL`          | `claude-sonnet-4-6`                  | Override Claude model id.                  |
| `OPENAI_MODEL`          | `gpt-4o-mini`                        | Override OpenAI model id.                  |
| `OLLAMA_MODEL`          | `llama3`                             | Override Ollama model id.                  |
| `OLLAMA_BASE_URL`       | `http://localhost:11434`             | Ollama HTTP endpoint.                      |
| `PRIVACY_MODE`          | `false`                              | Force every LLM call through local Ollama. |
| `MAX_PERSONA_RECORDS`   | `5000`                               | Persona records to load.                   |
| `COST_GATE_USD`         | `0.50`                               | Per-experiment cost cap.                   |
| `MODELS_DIR`            | `models`                             | HF model cache directory.                  |
| `DATA_DIR`              | `data`                               | SQLite + dataset cache directory.          |
| `HOST` / `PORT`         | `0.0.0.0` / `8006`                   | REST server bind.                          |
| `LOG_LEVEL`             | `INFO`                               | Python logging level.                      |
| `LOG_JSON`              | `false`                              | Emit JSON-formatted logs.                  |

See [`docs/configuration.md`](docs/configuration.md) for the full
schema.

---

## Quality gates

Every sub-project enforces a quality gate before reporting success.
The orchestrator snapshots the cost ledger at experiment start and
raises `CostGateExceededError` (HTTP 429 on the REST API) when an
experiment breaches `COST_GATE_USD`. Gates are tunable in
`config/agent_config.yaml` under the `quality_gates` section.

| Gate                        | Default |
|-----------------------------|---------|
| Dataset min records         | 1000    |
| Dialogue min similarity     | 0.60    |
| Bias audit min probes       | 50      |
| Bias audit min dimensions   | 4       |
| Style BERTScore F1          | 0.75    |
| Style accuracy (1–5)        | 3.5     |
| Sentiment mean confidence   | 0.60    |
| Authenticity AUC            | 0.75    |
| Cost per experiment (USD)   | 0.50    |

---

## Testing

```bash
make test          # full pytest suite (offline)
make test-fast     # skip @slow and @integration markers
make coverage      # coverage report
make lint          # ruff lint + format check
make typecheck     # mypy --strict
```

The test suite exercises every module against the deterministic
synthetic dataset and heuristic fallbacks so it runs in CI without
network access. Integration tests that hit real LLM/HF endpoints are
gated behind the `@pytest.mark.integration` marker.

End-to-end scenarios are documented in
[`tests/test-scenarios.md`](tests/test-scenarios.md).

---

## Docker deployment

```bash
# CPU
docker compose -f docker/docker-compose.yml up --build

# GPU
docker compose -f docker/docker-compose.yml --profile gpu up --build

# With Ollama sidecar for privacy mode
docker compose -f docker/docker-compose.yml --profile ollama up --build
```

The image runs as a non-root user (`agentuser`), exposes port `8006`,
and ships a `/health` probe used by the orchestrator's healthcheck.
Persist `MODELS_DIR` and `DATA_DIR` via the named volumes declared in
`docker-compose.yml`.

---

## Self-improving knowledge base

`tools/knowledge_updater.py` crawls:

- **ArXiv** categories `cs.CL` and `cs.LG`,
- **Semantic Scholar** graph API,
- (optionally) ACL Anthology and VLSP workshop proceedings,

deduplicates via SHA-256 hashes persisted in SQLite, scores each paper
by `0.6 × recency + 0.4 × keyword relevance`, and appends the top-25 to
[`SECOND-KNOWLEDGE-BRAIN.md`](SECOND-KNOWLEDGE-BRAIN.md).

The orchestrator schedules this every Sunday 02:00 local time via
APScheduler when started with `--start-scheduler` (or via the
`agent.asgi:app` ASGI entrypoint).

---

## Privacy & cost controls

- **`PRIVACY_MODE=true`** short-circuits the provider chain to Ollama
  only. No persona text leaves the host. Recommended for any probe
  generation that handles real demographic data.
- **`COST_GATE_USD=0.50`** caps per-experiment spend. The orchestrator
  raises `CostGateExceededError` (HTTP 429) when breached.
- **Idle model unload** (600 s default) keeps GPU memory bounded.
- **Structured logging** via `LOG_JSON=true` is production-safe; raw
  persona text is only ever logged at `DEBUG`.

---

## Project layout

```
nemotron-vietnam-ml/
├── agent/
│   ├── __init__.py
│   ├── __main__.py              # python -m agent
│   ├── asgi.py                  # uvicorn/gunicorn entrypoint
│   ├── config.py                # typed YAML + env loader
│   ├── exceptions.py            # custom exception hierarchy
│   ├── logging.py               # structured JSON logger
│   ├── main.py                  # Click CLI + FastAPI app
│   ├── orchestrator.py          # 5 sub-project wiring + cost gate
│   ├── version.py
│   ├── memory/memory_manager.py # SQLite WAL, 7 tables, migrations
│   └── modules/
│       ├── dataset_profiler.py
│       ├── persona_dialogue.py        # SP1
│       ├── cultural_bias_detector.py  # SP2
│       ├── style_transfer.py          # SP3
│       ├── sentiment_analyzer.py      # SP4
│       └── authenticity_evaluator.py  # SP5
├── tools/
│   ├── llm_client.py            # Claude/OpenAI/Ollama chain
│   ├── hf_model_manager.py      # lazy loaders + TF-IDF fallback
│   └── knowledge_updater.py     # ArXiv + S2 weekly crawler
├── config/
│   ├── agent_config.yaml
│   └── .env.example
├── docker/
│   ├── Dockerfile
│   └── docker-compose.yml
├── tests/
│   ├── conftest.py
│   ├── test_agent.py
│   └── test-scenarios.md
├── docs/                        # extended documentation
├── examples/                    # runnable example scripts
├── .github/                     # CI/CD workflows, issue templates
├── pyproject.toml
├── Makefile
├── LICENSE
├── CHANGELOG.md
├── CITATION.cff
├── CONTRIBUTING.md
├── CODE_OF_CONDUCT.md
├── SECURITY.md
└── README.md
```

---

## Roadmap

- v1.1 — Add an underthesea-powered tokenizer option for higher-quality
  Vietnamese segmentation; benchmark PhoBERT vs ViBERT for each
  sub-project.
- v1.2 — Stream the dialogue REST endpoint via Server-Sent Events.
- v1.3 — Pluggable retrieval backend (FAISS GPU, Qdrant, pgvector).
- v1.4 — Multilingual extension: same five sub-projects on a sister
  Thai persona dataset for cross-cultural comparison.

See the [open milestones](https://github.com/nemotron-vietnam/nemotron-vietnam-ml/milestones)
for detail.

---

## Citation

If this project contributes to your research, please cite it as:

```bibtex
@software{nemotron_vietnam_ml_2025,
  title  = {nemotron-vietnam-ml: Five Novel Vietnamese NLP Research Applications},
  author = {{Nemotron Vietnam ML Contributors}},
  year   = {2025},
  url    = {https://github.com/nemotron-vietnam/nemotron-vietnam-ml},
  version = {1.0.0}
}
```

The dataset itself should be cited per NVIDIA's guidance on the
[`nvidia/Nemotron-Personas-Vietnam`](https://huggingface.co/datasets/nvidia/Nemotron-Personas-Vietnam)
model card.

---

## Contributing

Pull requests are welcome. Please read
[`CONTRIBUTING.md`](CONTRIBUTING.md) for the development workflow,
coding standards, and ethics guidelines, and
[`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md) for community expectations.

---

## License

Apache License 2.0 — see [`LICENSE`](LICENSE).
