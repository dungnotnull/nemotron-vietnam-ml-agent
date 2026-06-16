## Summary

<!-- 1-3 bullet points describing what this PR changes and why. -->

## Type of change

- [ ] Bug fix (non-breaking change that fixes an issue)
- [ ] New feature (non-breaking change that adds functionality)
- [ ] Breaking change (fix or feature that would cause existing
      functionality to not work as expected)
- [ ] Documentation update
- [ ] Refactor / chore (no user-facing change)
- [ ] Security-related change

## Checklist

- [ ] Branch is up to date with `main`.
- [ ] `make lint` passes (`ruff check` + `ruff format --check`).
- [ ] `make typecheck` passes (`mypy --strict`).
- [ ] `make test` passes (`pytest tests/`, offline).
- [ ] Public functions have type annotations + short docstrings.
- [ ] Sensitive values are read from environment variables, never
      hard-coded.
- [ ] `CHANGELOG.md` updated under `[Unreleased]` for user-facing
      changes.
- [ ] Tests added for any new behavior (happy path + offline
      fallback).
- [ ] If a new module was added, it is re-exported from the
      relevant `__init__.py`.
- [ ] Documentation updated (README / docs/) where relevant.

## Privacy / cost impact

- [ ] This change does **not** log raw persona text at INFO level.
- [ ] If new LLM calls are introduced, they are covered by
      `COST_GATE_USD` and respect `PRIVACY_MODE`.

## Related issues

<!-- "Closes #123", "Refs #456", etc. -->

## Notes for reviewers

<!-- Anything reviewers should pay special attention to. -->
