"""ASGI application for production deployment (uvicorn/gunicorn/daphne).

Use with:

    uvicorn agent.asgi:app --host 0.0.0.0 --port 8006
    gunicorn -k uvicorn.workers.UvicornWorker -w 4 agent.asgi:app
"""

from __future__ import annotations

from agent.logging import configure_logging
from agent.main import create_app

configure_logging()
app = create_app(start_scheduler=True)
