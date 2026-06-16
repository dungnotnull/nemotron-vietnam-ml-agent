"""Shared pytest fixtures.

Importing this file ensures the project root is on ``sys.path`` so
``import agent...`` works whether tests are run from the repo root
or from inside ``tests/``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


@pytest.fixture(autouse=True)
def _isolate_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Force the agent into offline/heuristic mode for deterministic tests.

    Sets HF_HUB_OFFLINE / TRANSFORMERS_OFFLINE so no model or dataset is
    ever fetched from the HuggingFace Hub during the test run. Combined
    with the DatasetProfiler's synthetic fallback this makes the suite
    fully hermetic (no network).
    """
    monkeypatch.setenv("PRIVACY_MODE", "false")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:63999")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    monkeypatch.setenv("HF_DATASETS_OFFLINE", "1")


@pytest.fixture()
def tmp_db(tmp_path: Path) -> Path:
    """Return a path to a fresh per-test SQLite database file."""
    return tmp_path / "test_agent.db"


@pytest.fixture()
def tmp_cache(tmp_path: Path) -> Path:
    """Return a fresh per-test dataset cache directory."""
    return tmp_path / "dataset_cache"
