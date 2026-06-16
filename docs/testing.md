# Testing strategy

The test suite is designed to run **fully offline** in CI. Every
module has a deterministic fallback (heuristic lexicons, synthetic
data, rule-based rewriters) so tests do not require API keys, network
access, or GPU.

## Layout

```
tests/
├── conftest.py        # shared fixtures, sys.path setup, env isolation
├── test_agent.py      # unit + integration tests (8 test classes)
└── test-scenarios.md  # 8 human-readable end-to-end scenarios
```

## Test categories

| Class                          | What it covers                                |
|--------------------------------|-----------------------------------------------|
| `TestDatasetProfiler`          | Load, profile, split, cache roundtrip.        |
| `TestPersonaDialogue`          | Persona matching, pronoun check, LLM mocking. |
| `TestCulturalBiasDetector`     | Probe generation, classification, audit report.|
| `TestStyleTransfer`            | Style validation, BLEU/BERTScore, gate.       |
| `TestSentimentAnalyzer`        | Six-dimension scoring, lexicon markers.       |
| `TestAuthenticityEvaluator`    | Discriminator scoring, marker detection.      |
| `TestMemoryManager`            | SQLite schema, dedup, cost ledger.            |
| `TestLLMClient` / `TestHFModelManager` | Provider chain, TF-IDF fallback.      |
| `TestIntegration`              | End-to-end orchestrator paths, offline.       |
| `TestCLISmoke`                 | CLI registration + FastAPI factory.           |

## Markers

- `@pytest.mark.integration` — exercises real LLM/HF endpoints. Skipped
  in CI by default. Run with `make test-integration`.
- `@pytest.mark.slow` — takes >5 s. Skipped by `make test-fast`.

## Fixtures

`conftest.py` provides:

- `tmp_db` — a per-test SQLite path.
- `tmp_cache` — a per-test dataset cache directory.
- `_isolate_env` (autouse) — wipes API keys and sets a bogus
  Ollama URL so no test accidentally hits the network.

## End-to-end scenarios

`tests/test-scenarios.md` enumerates eight scenarios that mirror
real user flows:

1. Persona dialogue golden path.
2. Cultural bias audit on GPT-4o.
3. Style transfer formal-North to informal-South.
4. Cultural sentiment multi-label analysis.
5. Authenticity evaluation: real vs LLM-generated text.
6. Knowledge crawler dedup across two runs.
7. Graceful degradation with every LLM unavailable.
8. REST API integration via HTTP.

Use them as a manual smoke checklist before tagging a release.

## Coverage

```bash
make coverage
open htmlcov/index.html
```

Target: ≥ 85 % line coverage on `agent/` and `tools/`.
