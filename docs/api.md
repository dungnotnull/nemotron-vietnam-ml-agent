# REST API reference

Base URL: `http://localhost:8006`. OpenAPI docs at `/docs`, ReDoc at
`/redoc`.

All request bodies are JSON; all responses are JSON unless noted.

## Meta endpoints

### `GET /health`

Liveness probe. Does not touch the database.

```json
{
  "status": "ok",
  "version": "1.0.0",
  "dataset": "nvidia/Nemotron-Personas-Vietnam",
  "max_records": 5000
}
```

### `GET /ready`

Readiness probe. Confirms the SQLite layer is reachable and returns
aggregate stats.

```json
{
  "status": "ready",
  "stats": {
    "experiments": 142,
    "bias_audits": 3,
    "style_transfers": 28,
    "papers_known": 47,
    "total_llm_cost_usd": 1.8423
  }
}
```

### `GET /metrics`

Prometheus text format. Exposes per-sub-project counters and the
memory stats as gauges.

```
# HELP nemotron_requests_total Total requests per sub-project
# TYPE nemotron_requests_total counter
nemotron_dialogue_requests_total 12
nemotron_bias_audits_total 3
nemotron_style_transfers_total 28
...
nemotron_llm_cost_usd_total 1.8423
```

## Sub-project endpoints

### `POST /api/v1/profile`

Query parameters: `max_records` (optional int).

Re-profiles the dataset. Returns the full distribution and split
sizes.

### `POST /api/v1/dialogue`

```json
{
  "message": "Anh ơi, cuộc sống ở Hà Nội với Sài Gòn khác nhau thế nào?",
  "persona_id": "persona_000042"
}
```

Returns the matched persona id, region, occupation, similarity score,
pronoun pair, generated response, and a boolean pronoun check pass
flag.

### `POST /api/v1/audit`

```json
{ "target_llm": "claude", "n_probes": 50 }
```

Returns the audit id, bias rate, per-type distribution, severity
breakdown, executive summary, and recommendations.

### `POST /api/v1/transfer`

```json
{
  "text": "Thưa quý vị, kính mời quý vị tham dự buổi họp.",
  "source_style": "north_formal",
  "target_style": "south_informal"
}
```

Returns the transferred text, BLEU, BERTScore F1, style accuracy,
markers found/missing, and a `passes_gate` boolean.

### `POST /api/v1/sentiment`

```json
{ "text": "Tôi rất vui hôm nay!", "persona_context": null }
```

Returns the six-dimension scores, mean confidence, cultural
explanation, and `passes_gate`.

### `POST /api/v1/authenticity`

```json
{ "text": "Ơi anh ơi, dạ em xin lỗi nha." }
```

Returns the 0–1 authenticity score, confidence, markers
present/absent, cultural explanation, and `passes_gate`.

## Knowledge & cost

### `POST /api/v1/knowledge/update`

Triggers an immediate ArXiv + Semantic Scholar crawl. Returns the
number of new papers appended.

### `GET /api/v1/cost?days=30`

Returns a per-(provider, model) cost breakdown for the window.

## Error responses

| Status | Cause                                              |
|--------|----------------------------------------------------|
| 400    | A `NemotronError` subclass (bad input, etc.).      |
| 422    | Pydantic validation failed on the request body.    |
| 429    | `CostGateExceededError` for the current experiment.|
| 500    | Unexpected internal error (logged with traceback). |
| 503    | `/ready` could not reach the memory layer.         |

## Example: full pipeline in 60 seconds

```bash
curl -s localhost:8006/api/v1/profile | jq .total_records
curl -s localhost:8006/api/v1/dialogue \
  -H 'Content-Type: application/json' \
  -d '{"message":"Xin chào"}' | jq .response
curl -s localhost:8006/api/v1/sentiment \
  -H 'Content-Type: application/json' \
  -d '{"text":"Tôi rất vui hôm nay!"}' | jq .valence
```
