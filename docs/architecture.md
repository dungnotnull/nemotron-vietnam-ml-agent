# Architecture overview

`nemotron-vietnam-ml` is built as a thin orchestration layer around
five independently usable sub-project modules. Each sub-project owns
its model stack, quality gate, and SQLite schema, and they share only
the LLM client, HF model manager, and persistent memory.

## Layer diagram

```
                         ┌──────────────────────┐
                         │   CLI  +  REST API   │  agent/main.py
                         └──────────┬───────────┘
                                    │
                         ┌──────────▼───────────┐
                         │  NemotronOrchestrator│  agent/orchestrator.py
                         └──┬─────────────────┬─┘
                            │                 │
              ┌─────────────▼─────┐  ┌────────▼─────────┐
              │  DatasetProfiler  │  │  MemoryManager   │
              └─────────────┬─────┘  │  (SQLite WAL)    │
                            │        └────────▲─────────┘
        ┌───────┬───────────┼────────┬────────┴───┐
        ▼       ▼           ▼        ▼            ▼
      SP1     SP2         SP3      SP4          SP5
   Persona   Bias      Style    Sentiment   Authenticity
   Dialogue  Detector  Transfer Analyzer    Evaluator
        │       │           │        │            │
        └───────┴───────────┴────────┴────────────┘
                            │
        ┌───────────────────┼───────────────────┐
        ▼                   ▼                   ▼
   LLMClient         HFModelManager      KnowledgeUpdater
  (Claude/OAI/        (PhoBERT, ViT5,    (ArXiv + S2
   Ollama)            mpnet, ...)        weekly)
```

## Key design choices

### 1. Lazy initialization

The orchestrator never constructs a sub-project until first use. This
keeps cold start cheap (the dialogue module is only built when a
request arrives), and means a missing CUDA runtime or unavailable
HuggingFace model cannot break the other four sub-projects.

### 2. Heuristic fallbacks everywhere

Each module has a deterministic offline path:

| Module             | Primary               | Fallback                       |
|--------------------|-----------------------|--------------------------------|
| DatasetProfiler    | HF datasets streaming | Synthetic persona generator    |
| PersonaDialogue    | PhoBERT + FAISS       | Hash-based 128-D embeddings    |
| CulturalBiasDetector | Claude classification | Lexical heuristic              |
| StyleTransfer      | ViT5-large            | Rule-based pronoun / particle rewrite |
| SentimentAnalyzer  | PhoBERT pipeline      | Lexicon counting               |
| AuthenticityEvaluator | PhoBERT discriminator | TF-IDF + logistic regression  |

This is what lets the test suite run in CI without network access and
lets the project boot on a fresh laptop before any models download.

### 3. Cost gate per experiment

Every `run_*` method snapshots the LLM cost ledger at entry
(`_begin_experiment`) and re-reads it before returning
(`_check_cost_gate`). If the delta exceeds
`llm.cost_gate_per_experiment_usd`, a
`CostGateExceededError` is raised and the REST API returns HTTP 429.

### 4. SQLite WAL as the single source of truth

Seven tables track experiments, persona embedding caches, bias
audits, style transfers, LLM cost ledger, knowledge hashes, and schema
migrations. Writes are guarded by a re-entrant `threading.RLock`;
reads are lock-free. WAL mode allows concurrent readers during a live
experiment.

### 5. Privacy mode short-circuit

When `PRIVACY_MODE=true`, `LLMClient._build_chain` returns `["ollama"]`
only. No persona-derived text is ever sent to a hosted LLM. The
sidecar Ollama in `docker-compose.yml` is the recommended deployment
for handling real demographic data.

## Sub-project pipelines

The end-to-end execution flow for each sub-project is documented in
[`PROJECT-detail.md`](https://github.com/nemotron-vietnam/nemotron-vietnam-ml/blob/main/PROJECT-detail.md#e2e-execution-flow).
