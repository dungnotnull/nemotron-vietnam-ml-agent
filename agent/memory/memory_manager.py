"""
Persistent memory manager for nemotron-vietnam-ml agent.

SQLite WAL mode, thread-safe, with seven tables covering experiment
tracking, persona embedding cache, bias audits, style transfers,
LLM cost ledger, knowledge-hash deduplication, and migration history.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from agent.logging import get_logger

log = get_logger(__name__)
_UNUSED = asdict  # retained for compatibility with downstream pickles


def _utcnow_iso() -> str:
    """Return ISO-8601 UTC timestamp (timezone-aware)."""
    return datetime.now(timezone.utc).isoformat()


@dataclass
class ExperimentRecord:
    experiment_id: str
    sub_project: str
    input_text: str
    result_json: str
    quality_score: float
    cost_usd: float
    model_used: str
    created_at: str


SCHEMA_VERSION = "1.1.0"


class MemoryManager:
    def __init__(self, db_path: str = "data/nemotron_agent.db"):
        self._path = Path(db_path)
        if self._path != Path(":memory:"):
            self._path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_db()
        self._migrate()

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        """Yield a configured SQLite connection, committing on success.

        Acts as a transaction + lifecycle scope: commits on normal exit,
        rolls back on exception, and always closes the connection so the
        underlying file handle is released (required for clean teardown
        on Windows).
        """
        conn = sqlite3.connect(str(self._path), check_same_thread=False)
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA foreign_keys=ON")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.row_factory = sqlite3.Row
            yield conn
        except Exception:
            conn.rollback()
            raise
        else:
            conn.commit()
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._lock, self._conn() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS experiments (
                    experiment_id  TEXT PRIMARY KEY,
                    sub_project    TEXT NOT NULL,
                    input_text     TEXT,
                    result_json    TEXT,
                    quality_score  REAL DEFAULT 0.0,
                    cost_usd       REAL DEFAULT 0.0,
                    model_used     TEXT,
                    created_at     TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS persona_embeddings (
                    persona_id     TEXT PRIMARY KEY,
                    embedding_json TEXT NOT NULL,
                    persona_json   TEXT NOT NULL,
                    cached_at      TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS bias_audits (
                    audit_id       TEXT PRIMARY KEY,
                    target_llm     TEXT NOT NULL,
                    probe_count    INTEGER DEFAULT 0,
                    bias_rate      REAL DEFAULT 0.0,
                    report_json    TEXT,
                    created_at     TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS style_transfers (
                    transfer_id    TEXT PRIMARY KEY,
                    source_style   TEXT NOT NULL,
                    target_style   TEXT NOT NULL,
                    source_text    TEXT NOT NULL,
                    result_text    TEXT,
                    bert_score_f1  REAL DEFAULT 0.0,
                    style_accuracy REAL DEFAULT 0.0,
                    created_at     TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS llm_cost_log (
                    id             INTEGER PRIMARY KEY AUTOINCREMENT,
                    provider       TEXT NOT NULL,
                    model          TEXT NOT NULL,
                    input_tokens   INTEGER DEFAULT 0,
                    output_tokens  INTEGER DEFAULT 0,
                    cost_usd       REAL DEFAULT 0.0,
                    task           TEXT,
                    created_at     TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS knowledge_hashes (
                    hash           TEXT PRIMARY KEY,
                    url            TEXT NOT NULL,
                    title          TEXT,
                    added_at       TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version        TEXT PRIMARY KEY,
                    applied_at     TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_experiments_sub_project
                    ON experiments(sub_project);
                CREATE INDEX IF NOT EXISTS idx_experiments_created_at
                    ON experiments(created_at);
                CREATE INDEX IF NOT EXISTS idx_llm_cost_provider
                    ON llm_cost_log(provider, created_at);
                CREATE INDEX IF NOT EXISTS idx_bias_audits_target_llm
                    ON bias_audits(target_llm, created_at);
            """)

    def _migrate(self) -> None:
        """Idempotent forward-only migration register."""
        with self._lock, self._conn() as conn:
            row = conn.execute(
                "SELECT version FROM schema_migrations ORDER BY rowid DESC LIMIT 1"
            ).fetchone()
            current = row["version"] if row else None
            if current == SCHEMA_VERSION:
                return
            conn.execute(
                "INSERT OR REPLACE INTO schema_migrations (version, applied_at) VALUES (?, ?)",
                (SCHEMA_VERSION, _utcnow_iso()),
            )
            log.info("SQLite schema at version %s", SCHEMA_VERSION)

    # ── Experiment tracking ──────────────────────────────────────────────────

    def save_experiment(
        self,
        sub_project: str,
        input_text: str,
        result: Any,
        quality_score: float,
        cost_usd: float,
        model_used: str,
    ) -> str:
        exp_id = hashlib.sha256(f"{sub_project}{input_text}{_utcnow_iso()}".encode()).hexdigest()[
            :16
        ]
        with self._lock, self._conn() as conn:
            conn.execute(
                """INSERT OR REPLACE INTO experiments
                   (experiment_id, sub_project, input_text, result_json,
                    quality_score, cost_usd, model_used, created_at)
                   VALUES (?,?,?,?,?,?,?,?)""",
                (
                    exp_id,
                    sub_project,
                    input_text[:512],
                    json.dumps(result) if not isinstance(result, str) else result,
                    quality_score,
                    cost_usd,
                    model_used,
                    _utcnow_iso(),
                ),
            )
        return exp_id

    def get_recent_experiments(self, sub_project: str | None = None, limit: int = 20) -> list[dict]:
        with self._conn() as conn:
            if sub_project:
                rows = conn.execute(
                    "SELECT * FROM experiments WHERE sub_project=? "
                    "ORDER BY created_at DESC LIMIT ?",
                    (sub_project, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM experiments ORDER BY created_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        return [dict(r) for r in rows]

    # ── Persona embedding cache ──────────────────────────────────────────────

    def cache_persona_embedding(
        self, persona_id: str, embedding: list[float], persona_data: dict
    ) -> None:
        with self._lock, self._conn() as conn:
            conn.execute(
                """INSERT OR REPLACE INTO persona_embeddings
                   (persona_id, embedding_json, persona_json, cached_at)
                   VALUES (?,?,?,?)""",
                (
                    persona_id,
                    json.dumps(embedding),
                    json.dumps(persona_data),
                    _utcnow_iso(),
                ),
            )

    def get_cached_personas(self) -> list[dict]:
        with self._conn() as conn:
            rows = conn.execute("SELECT * FROM persona_embeddings").fetchall()
        return [dict(r) for r in rows]

    # ── Bias audit ──────────────────────────────────────────────────────────

    def save_bias_audit(
        self,
        audit_id: str,
        target_llm: str,
        probe_count: int,
        bias_rate: float,
        report: dict,
    ) -> None:
        with self._lock, self._conn() as conn:
            conn.execute(
                """INSERT OR REPLACE INTO bias_audits
                   (audit_id, target_llm, probe_count, bias_rate, report_json, created_at)
                   VALUES (?,?,?,?,?,?)""",
                (
                    audit_id,
                    target_llm,
                    probe_count,
                    bias_rate,
                    json.dumps(report),
                    _utcnow_iso(),
                ),
            )

    def get_audit_history(self, limit: int = 10) -> list[dict]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM bias_audits ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(r) for r in rows]

    # ── Style transfer ───────────────────────────────────────────────────────

    def save_style_transfer(
        self,
        source_style: str,
        target_style: str,
        source_text: str,
        result_text: str,
        bert_score_f1: float,
        style_accuracy: float,
    ) -> str:
        tid = hashlib.sha256(
            f"{source_style}{target_style}{source_text[:64]}".encode()
        ).hexdigest()[:16]
        with self._lock, self._conn() as conn:
            conn.execute(
                """INSERT OR REPLACE INTO style_transfers
                   (transfer_id, source_style, target_style, source_text,
                    result_text, bert_score_f1, style_accuracy, created_at)
                   VALUES (?,?,?,?,?,?,?,?)""",
                (
                    tid,
                    source_style,
                    target_style,
                    source_text[:1024],
                    result_text[:1024],
                    bert_score_f1,
                    style_accuracy,
                    _utcnow_iso(),
                ),
            )
        return tid

    # ── LLM cost tracking ────────────────────────────────────────────────────

    def log_llm_cost(
        self,
        provider: str,
        model: str,
        input_tokens: int,
        output_tokens: int,
        cost_usd: float,
        task: str = "",
    ) -> None:
        with self._lock, self._conn() as conn:
            conn.execute(
                """INSERT INTO llm_cost_log
                   (provider, model, input_tokens, output_tokens, cost_usd, task, created_at)
                   VALUES (?,?,?,?,?,?,?)""",
                (
                    provider,
                    model,
                    input_tokens,
                    output_tokens,
                    cost_usd,
                    task,
                    _utcnow_iso(),
                ),
            )

    def get_cost_summary(self, days: int = 30) -> dict:
        since = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
        with self._conn() as conn:
            rows = conn.execute(
                """SELECT provider, model,
                          SUM(input_tokens) as total_in,
                          SUM(output_tokens) as total_out,
                          SUM(cost_usd) as total_cost,
                          COUNT(*) as calls
                   FROM llm_cost_log WHERE created_at >= ?
                   GROUP BY provider, model""",
                (since,),
            ).fetchall()
        return {"period_days": days, "by_model": [dict(r) for r in rows]}

    # ── Knowledge hash dedup ─────────────────────────────────────────────────

    def is_known_paper(self, url: str) -> bool:
        h = hashlib.sha256(url.encode()).hexdigest()
        with self._conn() as conn:
            row = conn.execute("SELECT 1 FROM knowledge_hashes WHERE hash=?", (h,)).fetchone()
        return row is not None

    def mark_paper_known(self, url: str, title: str = "") -> None:
        h = hashlib.sha256(url.encode()).hexdigest()
        with self._lock, self._conn() as conn:
            conn.execute(
                """INSERT OR IGNORE INTO knowledge_hashes
                   (hash, url, title, added_at) VALUES (?,?,?,?)""",
                (h, url, title, _utcnow_iso()),
            )

    def get_known_paper_hashes(self) -> set[str]:
        with self._conn() as conn:
            rows = conn.execute("SELECT hash FROM knowledge_hashes").fetchall()
        return {r["hash"] for r in rows}

    def get_stats(self) -> dict:
        with self._conn() as conn:
            exp_count = conn.execute("SELECT COUNT(*) FROM experiments").fetchone()[0]
            audit_count = conn.execute("SELECT COUNT(*) FROM bias_audits").fetchone()[0]
            transfer_count = conn.execute("SELECT COUNT(*) FROM style_transfers").fetchone()[0]
            paper_count = conn.execute("SELECT COUNT(*) FROM knowledge_hashes").fetchone()[0]
            total_cost = conn.execute(
                "SELECT COALESCE(SUM(cost_usd),0) FROM llm_cost_log"
            ).fetchone()[0]
        return {
            "experiments": exp_count,
            "bias_audits": audit_count,
            "style_transfers": transfer_count,
            "papers_known": paper_count,
            "total_llm_cost_usd": round(total_cost, 4),
        }
