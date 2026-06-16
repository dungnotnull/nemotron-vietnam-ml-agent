# Configuration reference

`nemotron-vietnam-ml` reads configuration from two layered sources:

1. **`config/agent_config.yaml`** — the canonical, version-controlled
   defaults.
2. **Environment variables** — override file values at load time, and
   are the recommended way to inject secrets in containers.

The loader (`agent.config.load_config`) parses both, coerces types,
and validates critical invariants (for example, that
`dataset.split_ratios` sums to 1.0). It returns a single
`AgentConfig` dataclass that the orchestrator and CLI consume.

## File layout

```yaml
agent:
  name: nemotron-vietnam-ml
  version: 1.0.0

server:        { host, port, workers, log_level }
dataset:       { name, max_records, cache_dir, split_ratios, seed }
llm:           { provider_priority, claude, openai, ollama, cost_gate_per_experiment_usd }
hf_models:     { phobert, vit5, multilingual_mpnet, ..., cache_dir, idle_unload_seconds }
knowledge_updater: { schedule, cron, arxiv_categories, top_n_papers, ... }
memory:        { db_path, journal_mode }
quality_gates: { dataset_min_records, dialogue_min_similarity, ... }
```

The full annotated schema lives in
[`config/agent_config.yaml`](https://github.com/nemotron-vietnam/nemotron-vietnam-ml/blob/main/config/agent_config.yaml).

## Environment variable overrides

| Variable                | File key                                | Default                              |
|-------------------------|-----------------------------------------|--------------------------------------|
| `HOST`                  | `server.host`                           | `0.0.0.0`                            |
| `PORT`                  | `server.port`                           | `8006`                               |
| `LOG_LEVEL`             | `server.log_level`                      | `info`                               |
| `MAX_PERSONA_RECORDS`   | `dataset.max_records`                   | `5000`                               |
| `DATA_DIR`              | `memory.db_path` + `dataset.cache_dir`  | `data`                               |
| `MODELS_DIR`            | `hf_models.cache_dir`                   | `models`                             |
| `CLAUDE_MODEL`          | `llm.claude.model`                      | `claude-sonnet-4-6`                  |
| `OPENAI_MODEL`          | `llm.openai.model`                      | `gpt-4o-mini`                        |
| `OLLAMA_MODEL`          | `llm.ollama.model`                      | `llama3`                             |
| `OLLAMA_BASE_URL`       | `llm.ollama.base_url`                   | `http://localhost:11434`             |
| `COST_GATE_USD`         | `llm.cost_gate_per_experiment_usd`      | `0.50`                               |

## Secret variables

These never appear in `agent_config.yaml`. Read them from your
secrets manager:

| Variable              | Purpose                                           |
|-----------------------|---------------------------------------------------|
| `ANTHROPIC_API_KEY`   | Calls `client.messages.create(...)` via Claude.   |
| `OPENAI_API_KEY`      | Calls `client.chat.completions.create(...)` via OpenAI. |
| `HF_TOKEN`            | Gated HuggingFace models (PhoBERT, ViT5).         |
| `PRIVACY_MODE`        | When truthy, the LLM chain collapses to Ollama.   |

## Runtime introspection

The FastAPI `/health` and `/ready` endpoints surface the resolved
configuration:

```bash
curl -s http://localhost:8006/health | jq
```

```json
{
  "status": "ok",
  "version": "1.0.0",
  "dataset": "nvidia/Nemotron-Personas-Vietnam",
  "max_records": 5000
}
```

## Overriding from Python

For library embedding or test fixtures:

```python
from agent.config import load_config

cfg = load_config()
cfg.llm.cost_gate_per_experiment_usd = 0.10
orc = NemotronOrchestrator(config=cfg, enable_scheduler=False)
```

`AgentConfig` is a frozen-ish dataclass; mutate it before passing it
to the orchestrator. The orchestrator never reloads it at runtime.
