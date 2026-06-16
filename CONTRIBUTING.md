# Contributing to nemotron-vietnam-ml

Thanks for your interest in improving this project. This guide covers
the practical steps for a typical contribution.

## Quickstart

1. **Fork & clone** the repository.
2. Create a virtualenv and install with the dev extras:

   ```bash
   python -m venv .venv
   source .venv/bin/activate  # Windows: .venv\Scripts\activate
   pip install -e ".[dev]"
   pre-commit install
   ```

3. Copy `config/.env.example` to `.env` and fill in any API keys you
   plan to exercise. **Tests run fully offline** via the heuristic
   fallbacks, so no keys are required for `pytest` to pass.

4. Run the test suite and lint:

   ```bash
   make test
   make lint
   ```

## Branching & Commit Messages

- Branch from `main` and name branches like `feat/<topic>`,
  `fix/<topic>`, `docs/<topic>`, or `chore/<topic>`.
- Use [Conventional Commits](https://www.conventionalcommits.org/):
  - `feat(bias): add religious-axis probe template`
  - `fix(orchestrator): cap cost gate at config value`
  - `docs(readme): document PRIVACY_MODE`
  - `test(style): add marker-overlap regression`

## Pull Request Checklist

- [ ] Branch is up to date with `main`.
- [ ] `make test` passes locally.
- [ ] `make lint` reports zero violations.
- [ ] Public functions have type annotations and short docstrings.
- [ ] No new dependencies unless discussed in the PR description.
- [ ] Sensitive values are read from environment variables, never
      hard-coded.
- [ ] CHANGELOG.md updated under `[Unreleased]` for user-facing changes.
- [ ] New module is re-exported from the relevant `__init__.py`.

## Code Style

- Python 3.10+ (the project uses `from __future__ import annotations`).
- Line length 100 characters.
- `ruff` for lint + format, `mypy --strict` for type checks
  (`make typecheck`).
- Prefer `pathlib.Path` over `os.path`.
- Use timezone-aware datetimes: `datetime.now(timezone.utc)`,
  never `datetime.utcnow()` (deprecated).
- Log via `agent.logging.get_logger(__name__)`; do **not** use `print`.
- Catch only the specific exceptions you can recover from; let
  unexpected errors propagate to the orchestrator's structured handler.

## Adding a New Sub-project Module

1. Drop the module into `agent/modules/<your_module>.py`.
2. Expose typed dataclasses for input/output and a single entry
   method.
3. Wire it into `agent/orchestrator.py` with a lazy initializer and
   an `async def run_<name>(...)` method that calls
   `self._begin_experiment()` / `self._check_cost_gate("<name>")`.
4. Add a CLI command in `agent/main.py` and a REST endpoint.
5. Add tests in `tests/test_agent.py` covering the happy path,
   graceful degradation (no LLM / no HF), and any quality gates.
6. Update `config/agent_config.yaml` with new options and document
   them in `docs/configuration.md`.

## Dataset & Ethics

This project depends on `nvidia/Nemotron-Personas-Vietnam`, which
contains persona data spanning real demographic groups. When you add
features:

- Never log raw persona text at `INFO` level. Use `DEBUG` and
  truncate.
- Prefer `PRIVACY_MODE=true` for any new probe-generation path that
  submits persona-derived content to an external LLM.
- Document any new cultural marker lists and explain their sourcing
  (linguistic literature, native-speaker review, etc.).

## Reporting Issues

- Bugs: open an issue using the **Bug report** template; include the
  output of `nemotron-vietnam-ml --version`, OS, Python version, and
  the smallest reproduction you can manage.
- Feature requests: use the **Feature request** template and outline
  the user story, success criteria, and any relevant prior art.
- Security issues: see [SECURITY.md](SECURITY.md).

## Release Process (maintainers)

1. Update `agent/version.py` and `CHANGELOG.md`.
2. Tag `vX.Y.Z`; CI publishes the Docker image and (on release) the
   PyPI package.
3. Run the smoke tests in `tests/test-scenarios.md` against the new
   release image.

Thank you for contributing.
