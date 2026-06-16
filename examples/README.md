# Runnable examples

Each script in this directory is self-contained and runnable with
`python examples/<NN>_<name>.py`. They all work fully offline via
the heuristic fallbacks, unless they hit a live REST API (example 07).

| # | Script                    | What it demonstrates                                |
|---|---------------------------|-----------------------------------------------------|
| 1 | `01_dataset_profiling.py` | Load and profile the persona dataset.               |
| 2 | `02_persona_dialogue.py`  | Sub-project 1: persona-adaptive dialogue.           |
| 3 | `03_bias_audit.py`        | Sub-project 2: cultural bias audit.                 |
| 4 | `04_style_transfer.py`    | Sub-project 3: writing style transfer.              |
| 5 | `05_sentiment.py`         | Sub-project 4: six-dimension sentiment.             |
| 6 | `06_authenticity.py`      | Sub-project 5: train + score authenticity.          |
| 7 | `07_rest_api_client.py`   | HTTP client for the live REST API.                  |

## Running

```bash
python examples/01_dataset_profiling.py
```

For example 7 you need the server running in another shell:

```bash
nemotron-vietnam-ml serve --port 8006
# in another shell
python examples/07_rest_api_client.py
```

## Notes

- Output is plain text so the examples are easy to copy from a
  terminal.
- None of the examples require API keys; the heuristic fallbacks
  produce a useful result. Set `ANTHROPIC_API_KEY` /
  `OPENAI_API_KEY` / `HF_TOKEN` to upgrade to the SOTA model paths.
- Examples 2–6 each persist their result to the SQLite database at
  `data/nemotron_agent.db` (or `$DATA_DIR/nemotron_agent.db`).
