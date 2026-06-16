"""Structured logging configuration for nemotron-vietnam-ml.

Provides a single :func:`get_logger` entry point that returns a
configured :class:`logging.Logger` with a JSON formatter when
``LOG_JSON=true`` and a human-readable formatter otherwise. Avoids
the deprecated ``datetime.utcnow`` and is safe to import from any
module, including at package import time.
"""

from __future__ import annotations

import json
import logging
import os
import sys
from datetime import datetime, timezone

_CONFIGURED = False
_DEFAULT_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"


class JsonFormatter(logging.Formatter):
    """Emit one JSON object per log record for machine consumption."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            payload["exc_info"] = self.formatException(record.exc_info)
        for key, value in record.__dict__.items():
            if key in payload or key.startswith("_"):
                continue
            if key in {
                "args",
                "msg",
                "name",
                "levelname",
                "levelno",
                "pathname",
                "filename",
                "module",
                "exc_info",
                "exc_text",
                "stack_info",
                "lineno",
                "funcName",
                "created",
                "msecs",
                "relativeCreated",
                "thread",
                "threadName",
                "processName",
                "process",
                "taskName",
            }:
                continue
            payload[key] = value
        return json.dumps(payload, ensure_ascii=False, default=str)


def configure_logging(
    level: str | None = None,
    json_output: bool | None = None,
) -> None:
    """Install the root handler exactly once.

    Parameters
    ----------
    level:
        Logging level name (``DEBUG``, ``INFO``...). Falls back to the
        ``LOG_LEVEL`` environment variable, then ``INFO``.
    json_output:
        Force JSON output. Falls back to the truthy ``LOG_JSON`` env var.
    """
    global _CONFIGURED
    if _CONFIGURED:
        return

    resolved_level = (level or os.getenv("LOG_LEVEL", "INFO")).upper()
    use_json = (
        json_output
        if json_output is not None
        else (os.getenv("LOG_JSON", "").lower() in ("1", "true", "yes"))
    )

    handler = logging.StreamHandler(stream=sys.stdout)
    if use_json:
        handler.setFormatter(JsonFormatter())
    else:
        handler.setFormatter(logging.Formatter(_DEFAULT_FORMAT))

    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(resolved_level)
    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    """Return a configured logger; configures root on first call."""
    if not _CONFIGURED:
        configure_logging()
    return logging.getLogger(name)
