# Privacy & cost controls

## Privacy mode

Set `PRIVACY_MODE=true` (any truthy value: `1`, `true`, `yes`) to
force every LLM call through local Ollama. The provider chain
collapses to `["ollama"]`, and Claude/OpenAI are never contacted even
if their API keys are present in the environment.

```bash
PRIVACY_MODE=true nemotron-vietnam-ml audit --target-llm ollama --n-probes 50
```

When is this necessary?

- Auditing a target LLM that will receive persona-derived probes
  containing real demographic attributes.
- Processing customer support transcripts that may include PII.
- Running inside air-gapped or compliance-constrained environments.

The Ollama sidecar in `docker/docker-compose.yml` (profile `ollama`)
is the recommended production deployment.

## Cost gate

`COST_GATE_USD` (default `0.50`) caps the per-experiment LLM spend.
The orchestrator snapshots the cost ledger at the start of every
`run_*` call and re-reads it before returning. If the delta exceeds
the cap, `CostGateExceededError` is raised.

```bash
COST_GATE_USD=0.10 nemotron-vietnam-ml audit --target-llm openai --n-probes 100
```

On the REST API this surfaces as HTTP 429 with the spent-vs-cap
detail in the response body.

## Inspecting the ledger

```bash
nemotron-vietnam-ml cost-report --days 7
```

```json
{
  "period_days": 7,
  "by_model": [
    {
      "provider": "claude",
      "model": "claude-sonnet-4-6",
      "total_in": 18234,
      "total_out": 9011,
      "total_cost": 0.1981,
      "calls": 47
    }
  ]
}
```

## Per-task cost budgets

The bias audit is the most expensive path: a 50-probe run on Claude
Sonnet typically costs $0.15–0.30. To stay under the default $0.50
cap, the recommendation is:

- Use Claude Sonnet (not Opus) for `bias_classification` and
  `audit_synthesis`.
- Use Claude Haiku or Ollama for the target LLM being audited.
- Cap `n_probes` at 50 unless you have raised `COST_GATE_USD`.

## Idle GPU unload

`HFModelManager` unloads any model that has been idle for 600 s
(`hf_models.idle_unload_seconds`). Override via
`config/agent_config.yaml` if you want longer residency on a
dedicated inference host.
