# Security Policy

## Supported Versions

The latest released minor version receives security fixes. Older
versions are supported on a best-effort basis.

| Version | Supported          |
|---------|--------------------|
| 1.0.x   | Yes                |
| < 1.0   | No                 |

## Reporting a Vulnerability

Please **do not** open a public GitHub issue for security problems.

Instead, email **security@nemotron-vietnam.example** with:

1. A description of the issue and its potential impact.
2. A minimal reproduction (steps, payload, or code).
3. Affected version (output of `nemotron-vietnam-ml --version`).

You should receive an acknowledgement within 72 hours. We will
coordinate a fix and disclosure timeline with you. Reports that
are confirmed will be credited in the release notes unless you
prefer to remain anonymous.

## Hardening Notes for Operators

- The service runs as a non-root user inside the official Docker image.
- All long-lived secrets (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`,
  `HF_TOKEN`) must be supplied via environment variables or a
  secrets manager, never committed to source control.
- Set `PRIVACY_MODE=true` to force every LLM call through local
  Ollama. This prevents persona text from leaving the host and is
  the recommended mode for processing sensitive demographic data.
- The cost gate (`COST_GATE_USD`) caps per-experiment LLM spend.
  Tune it to your budget.
- SQLite database and model cache live under `DATA_DIR` and
  `MODELS_DIR`. Mount them as named volumes or persistent volumes
  in production to avoid data loss.
- The `/metrics` Prometheus endpoint is unauthenticated; put it
  behind your reverse proxy or restrict network access.
