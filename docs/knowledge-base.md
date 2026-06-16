# Self-improving knowledge base

`tools/knowledge_updater.py` is a small ArXiv + Semantic Scholar
crawler that keeps [`SECOND-KNOWLEDGE-BRAIN.md`](../SECOND-KNOWLEDGE-BRAIN.md)
fresh with relevant Vietnamese-NLP, persona-modeling, and cultural-AI
literature.

## Schedule

The orchestrator runs the crawler every **Sunday 02:00 local time**
via APScheduler when started with `--start-scheduler` or via the
`agent.asgi:app` ASGI entrypoint. To run it manually:

```bash
nemotron-vietnam-ml update-knowledge
```

## Sources

| Source             | Endpoint                                | Default queries                                |
|--------------------|-----------------------------------------|------------------------------------------------|
| ArXiv              | `http://export.arxiv.org/api/query`     | Vietnamese NLP, persona LM, cultural bias LLMs |
| Semantic Scholar   | `https://api.semanticscholar.org/graph/v1/paper/search` | Style transfer, sentiment, authenticity |

Categories default to `cs.CL` + `cs.LG`. Tune in
`config/agent_config.yaml` under `knowledge_updater`.

## Scoring

Each new paper is scored as:

```
score = 0.6 × recency + 0.4 × relevance
```

- **recency**: 1.0 within the last 90 days, decaying linearly to 0
  over a year.
- **relevance**: 0.12 per domain keyword hit (Vietnamese, persona,
  cultural bias, PhoBERT, etc.), capped at 1.0.

The top-25 are appended to the markdown knowledge brain.

## Deduplication

URLs are SHA-256 hashed and stored in the `knowledge_hashes` SQLite
table. Re-running the crawler never duplicates a paper, even across
weeks.

## Inspecting the brain

```bash
grep "| 2025-" SECOND-KNOWLEDGE-BRAIN.md | head -20
```

Or query the SQLite table directly:

```sql
SELECT title, added_at
FROM knowledge_hashes
ORDER BY added_at DESC
LIMIT 10;
```

## Extending the sources

To add ACL Anthology or VLSP workshop proceedings:

1. Implement `_fetch_<source>(self, query, max_results) -> list[PaperEntry]`.
2. Add it to `KnowledgeUpdater.run_update`.
3. Add a unit test in `tests/test_agent.py` using a fixture XML/JSON
   response.
