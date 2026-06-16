# Development workflow

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pre-commit install
```

## Day-to-day loop

```bash
make lint         # ruff lint + format check
make format       # auto-fix
make typecheck    # mypy --strict
make test         # full pytest suite, offline
make test-fast    # skip @slow and @integration
```

Pre-commit runs ruff + mypy + offline pytest on every push.

## Branching

Branch from `main`:

```
feat/<topic>      new sub-project, new endpoint, new model
fix/<topic>       bug fix
docs/<topic>      documentation only
chore/<topic>     dependency bumps, refactors, CI
```

Use [Conventional Commits](https://www.conventionalcommits.org/):

```
feat(bias): add religious-axis probe template
fix(orchestrator): cap cost gate at config value
docs(readme): document PRIVACY_MODE
```

## Adding a new module

See [`CONTRIBUTING.md`](../CONTRIBUTING.md) §"Adding a New Sub-project
Module" for the checklist.

## Debugging

- `LOG_LEVEL=DEBUG` to surface every LLM call, model load, and
  embedding cache hit.
- `LOG_JSON=true` for structured logs that ship cleanly to ELK or
  Loki.
- SQLite database is plain WAL — inspect with the `sqlite3` CLI:

  ```bash
  sqlite3 data/nemotron_agent.db \
    "SELECT sub_project, COUNT(*) FROM experiments GROUP BY 1;"
  ```

## Performance

The dialogue module is the hot path. On CPU:

- 5 000 personas indexed in FAISS in <2 s.
- Per-query PhoBERT encode + FAISS search: <50 ms on a modern laptop.
- Claude round-trip: 600–1200 ms.

On GPU (A10), end-to-end dialogue latency drops to <300 ms including
the Claude call.

## Release workflow

Maintainer-only. See [`docs/release.md`](release.md).
