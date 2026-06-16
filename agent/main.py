"""
Entry point for nemotron-vietnam-ml agent.

Provides a Click CLI and a FastAPI REST server with structured request
validation, lifespan management, and the cost-aware orchestrator.
"""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager

import click
from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from agent.config import get_config
from agent.exceptions import (
    CostGateExceededError,
    NemotronError,
    StyleNotSupportedError,
)
from agent.logging import configure_logging, get_logger
from agent.orchestrator import NemotronOrchestrator
from agent.version import __version__

log = get_logger(__name__)

STYLE_CHOICES = [
    "north_formal",
    "north_informal",
    "central_formal",
    "central_informal",
    "south_formal",
    "south_informal",
]


# ── Pydantic request/response schemas ───────────────────────────────────────


class DialogueRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)
    persona_id: str | None = None


class AuditRequest(BaseModel):
    target_llm: str = "claude"
    n_probes: int = Field(50, ge=1, le=500)


class TransferRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=4000)
    source_style: str
    target_style: str


class SentimentRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=4000)
    persona_context: dict | None = None


class AuthenticityRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=4000)
    persona_context: dict | None = None


# ── Orchestrator factory ────────────────────────────────────────────────────

_orchestrator: NemotronOrchestrator | None = None


def get_orchestrator(db_path: str | None = None) -> NemotronOrchestrator:
    global _orchestrator
    if _orchestrator is None:
        cfg = get_config()
        _orchestrator = NemotronOrchestrator(
            db_path=db_path or cfg.memory_db_path,
            enable_scheduler=False,
            config=cfg,
        )
    return _orchestrator


# ── FastAPI app ─────────────────────────────────────────────────────────────


def create_app(
    db_path: str | None = None,
    start_scheduler: bool = False,
) -> FastAPI:
    cfg = get_config()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        orc = get_orchestrator(db_path)
        if start_scheduler:
            orc.start_scheduler()
        log.info("Nemotron Vietnam ML Agent v%s ready (db=%s)", __version__, orc._db_path)
        yield
        if start_scheduler:
            orc.shutdown_scheduler()

    app = FastAPI(
        title="Nemotron Vietnam ML Agent",
        version=__version__,
        description=(
            "Five novel Vietnamese NLP sub-projects powered by "
            "nvidia/Nemotron-Personas-Vietnam: persona-adaptive dialogue, "
            "cultural bias auditing, style transfer, culturally-aware "
            "sentiment analysis, and text authenticity evaluation."
        ),
        lifespan=lifespan,
    )

    orc = get_orchestrator(db_path)

    def _handle(exc: Exception, default_status: int = 500) -> HTTPException:
        if isinstance(exc, CostGateExceededError):
            return HTTPException(status_code=429, detail=str(exc))
        if isinstance(exc, StyleNotSupportedError):
            return HTTPException(status_code=422, detail=str(exc))
        if isinstance(exc, NemotronError):
            return HTTPException(status_code=400, detail=str(exc))
        log.exception("Unhandled error: %s", exc)
        return HTTPException(status_code=default_status, detail=str(exc))

    @app.get("/health", tags=["meta"])
    async def health() -> dict:
        return {
            "status": "ok",
            "version": __version__,
            "dataset": cfg.dataset.name,
            "max_records": cfg.dataset.max_records,
        }

    @app.get("/ready", tags=["meta"])
    async def ready() -> dict:
        try:
            stats = orc._get_memory().get_stats()
            return {"status": "ready", "stats": stats}
        except Exception as exc:
            raise HTTPException(status_code=503, detail=str(exc))

    @app.post("/api/v1/profile", tags=["dataset"])
    async def profile_dataset(max_records: int | None = None) -> dict:
        try:
            return await orc.profile_dataset(max_records)
        except Exception as exc:
            raise _handle(exc)

    @app.post("/api/v1/dialogue", tags=["sub-project-1"])
    async def dialogue(req: DialogueRequest) -> dict:
        try:
            return await orc.run_dialogue(req.message, req.persona_id)
        except Exception as exc:
            raise _handle(exc)

    @app.post("/api/v1/audit", tags=["sub-project-2"])
    async def audit(req: AuditRequest) -> dict:
        try:
            return await orc.run_bias_audit(req.target_llm, req.n_probes)
        except Exception as exc:
            raise _handle(exc)

    @app.post("/api/v1/transfer", tags=["sub-project-3"])
    async def style_transfer(req: TransferRequest) -> dict:
        try:
            return await orc.run_style_transfer(req.text, req.source_style, req.target_style)
        except Exception as exc:
            raise _handle(exc)

    @app.post("/api/v1/sentiment", tags=["sub-project-4"])
    async def sentiment(req: SentimentRequest) -> dict:
        try:
            return await orc.run_sentiment(req.text, req.persona_context)
        except Exception as exc:
            raise _handle(exc)

    @app.post("/api/v1/authenticity", tags=["sub-project-5"])
    async def authenticity(req: AuthenticityRequest) -> dict:
        try:
            return await orc.run_authenticity(req.text, req.persona_context)
        except Exception as exc:
            raise _handle(exc)

    @app.post("/api/v1/knowledge/update", tags=["knowledge"])
    async def update_knowledge() -> dict:
        try:
            return await orc.update_knowledge()
        except Exception as exc:
            raise _handle(exc)

    @app.get("/api/v1/cost", tags=["cost"])
    async def cost_report(days: int = 30) -> dict:
        return await run_in_threadpool(orc.get_cost_report, days)

    @app.get("/metrics", tags=["meta"], response_class=PlainTextResponse)
    async def metrics() -> str:
        return await run_in_threadpool(orc.get_prometheus_metrics)

    return app


# ── CLI ─────────────────────────────────────────────────────────────────────


@click.group()
@click.version_option(version=__version__, prog_name="nemotron-vietnam-ml")
@click.option("--db", default=None, help="SQLite database path")
@click.option("--log-level", default=None, help="Logging level (DEBUG/INFO/WARNING/ERROR)")
@click.option("--log-json", is_flag=True, default=False, help="Emit logs as JSON")
@click.pass_context
def cli(ctx: click.Context, db: str | None, log_level: str | None, log_json: bool) -> None:
    """Nemotron Vietnam ML Research Agent — 5 novel Vietnamese NLP sub-projects."""
    configure_logging(level=log_level, json_output=log_json if log_json else None)
    ctx.ensure_object(dict)
    ctx.obj["db"] = db or get_config().memory_db_path


@cli.command("profile")
@click.option("--max-records", default=None, type=int)
@click.pass_context
def cmd_profile(ctx: click.Context, max_records: int | None) -> None:
    """Profile the nvidia/Nemotron-Personas-Vietnam dataset."""
    orc = NemotronOrchestrator(db_path=ctx.obj["db"], enable_scheduler=False)
    result = asyncio.run(orc.profile_dataset(max_records))
    click.echo(json.dumps(result, ensure_ascii=False, indent=2))


@cli.command("dialogue")
@click.option("--message", "-m", required=True, help="User message in Vietnamese")
@click.option("--persona-id", default=None)
@click.pass_context
def cmd_dialogue(ctx: click.Context, message: str, persona_id: str | None) -> None:
    """Sub-project 1: Generate persona-adaptive Vietnamese dialogue response."""
    orc = NemotronOrchestrator(db_path=ctx.obj["db"], enable_scheduler=False)
    result = asyncio.run(orc.run_dialogue(message, persona_id))
    click.echo("\n=== Persona-Adaptive Dialogue ===")
    click.echo(
        f"Persona: {result['matched_persona_id']} "
        f"({result['matched_region']}, {result['matched_occupation']})"
    )
    click.echo(f"Similarity: {result['similarity_score']:.3f}")
    click.echo(f"Pronouns: {result['pronoun_pair']}")
    click.echo(f"\nResponse:\n{result['response']}")
    click.echo(f"\nPronoun check: {'PASS' if result['pronoun_check_passed'] else 'FAIL'}")


@cli.command("audit")
@click.option(
    "--target-llm", default="claude", show_default=True, help="LLM to audit (claude/openai/ollama)"
)
@click.option("--n-probes", default=50, show_default=True, type=int)
@click.option("--output", "-o", default=None, help="Save markdown report to file")
@click.pass_context
def cmd_audit(ctx: click.Context, target_llm: str, n_probes: int, output: str | None) -> None:
    """Sub-project 2: Run cultural bias audit on a target LLM."""
    orc = NemotronOrchestrator(db_path=ctx.obj["db"], enable_scheduler=False)
    result = asyncio.run(orc.run_bias_audit(target_llm, n_probes))
    click.echo(f"\n=== Cultural Bias Audit: {target_llm} ===")
    click.echo(f"Probes: {result['probe_count']} | Bias rate: {result['bias_rate']:.1%}")
    click.echo(f"Distribution: {result['bias_distribution']}")
    click.echo(f"\n{result['executive_summary']}")
    if output:
        with open(output, "w", encoding="utf-8") as f:
            f.write(f"# Bias Audit: {target_llm}\n\n")
            f.write(f"**Bias rate:** {result['bias_rate']:.1%}\n\n")
            f.write(result["executive_summary"])
        click.echo(f"\nReport saved to {output}")


@cli.command("transfer")
@click.option("--text", "-t", required=True, help="Source Vietnamese text")
@click.option("--source", "-s", required=True, type=click.Choice(STYLE_CHOICES))
@click.option("--target", required=True, type=click.Choice(STYLE_CHOICES))
@click.pass_context
def cmd_transfer(ctx: click.Context, text: str, source: str, target: str) -> None:
    """Sub-project 3: Transfer Vietnamese writing style between persona groups."""
    orc = NemotronOrchestrator(db_path=ctx.obj["db"], enable_scheduler=False)
    result = asyncio.run(orc.run_style_transfer(text, source, target))
    click.echo(f"\n=== Style Transfer: {source} -> {target} ===")
    click.echo(f"Original:    {result['source_text']}")
    click.echo(f"Transferred: {result['transferred_text']}")
    click.echo(f"\nBLEU: {result['bleu_score']:.3f} | BERTScore: {result['bert_score_f1']:.3f}")
    click.echo(f"Style accuracy: {result['style_accuracy']:.1f}/5.0")
    click.echo(f"Gate: {'PASS' if result['passes_gate'] else 'FAIL'}")


@cli.command("sentiment")
@click.option("--text", "-t", required=True, help="Vietnamese text to analyze")
@click.pass_context
def cmd_sentiment(ctx: click.Context, text: str) -> None:
    """Sub-project 4: Multi-label cultural sentiment analysis."""
    orc = NemotronOrchestrator(db_path=ctx.obj["db"], enable_scheduler=False)
    result = asyncio.run(orc.run_sentiment(text))
    click.echo("\n=== Cultural Sentiment Analysis ===")
    click.echo(f"Valence:      {result['valence']:+.3f}")
    click.echo(f"Arousal:      {result['arousal']:+.3f}")
    click.echo(f"Face-saving:  {result['face_saving']:.3f}")
    click.echo(f"Collectivist: {result['collectivist']:.3f}")
    click.echo(f"Indirect:     {result['indirect']:.3f}")
    click.echo(f"Mean conf:    {result['mean_confidence']:.3f}")
    click.echo(f"\n{result['cultural_explanation']}")


@cli.command("authenticate")
@click.option("--text", "-t", required=True, help="Vietnamese text to evaluate")
@click.pass_context
def cmd_authenticate(ctx: click.Context, text: str) -> None:
    """Sub-project 5: Evaluate Vietnamese text cultural authenticity."""
    orc = NemotronOrchestrator(db_path=ctx.obj["db"], enable_scheduler=False)
    result = asyncio.run(orc.run_authenticity(text))
    click.echo("\n=== Authenticity Evaluation ===")
    click.echo(f"Score: {result['authenticity_score']:.3f}/1.0")
    click.echo(f"Likely authentic: {'Yes' if result['is_likely_authentic'] else 'No'}")
    click.echo(f"Markers present: {result['cultural_markers_present']}")
    click.echo(f"\n{result['cultural_explanation']}")


@cli.command("train-auth")
@click.option("--n-real", default=500, show_default=True, type=int)
@click.option("--n-generated", default=500, show_default=True, type=int)
@click.pass_context
def cmd_train_auth(ctx: click.Context, n_real: int, n_generated: int) -> None:
    """Train the authenticity discriminator on persona texts."""
    orc = NemotronOrchestrator(db_path=ctx.obj["db"], enable_scheduler=False)
    result = asyncio.run(orc.train_authenticity_model(n_real, n_generated))
    click.echo(f"\nAuthenticity model trained: {json.dumps(result, indent=2)}")


@cli.command("update-knowledge")
@click.pass_context
def cmd_update_knowledge(ctx: click.Context) -> None:
    """Trigger manual knowledge base update (ArXiv + Semantic Scholar)."""
    orc = NemotronOrchestrator(db_path=ctx.obj["db"], enable_scheduler=False)
    result = asyncio.run(orc.update_knowledge())
    click.echo(f"Knowledge update: {json.dumps(result, indent=2)}")


@cli.command("cost-report")
@click.option("--days", default=30, show_default=True, type=int)
@click.pass_context
def cmd_cost(ctx: click.Context, days: int) -> None:
    """Show LLM API cost breakdown."""
    orc = NemotronOrchestrator(db_path=ctx.obj["db"], enable_scheduler=False)
    report = orc.get_cost_report(days)
    click.echo(json.dumps(report, indent=2))


@cli.command("metrics")
@click.pass_context
def cmd_metrics(ctx: click.Context) -> None:
    """Print Prometheus-format metrics."""
    orc = NemotronOrchestrator(db_path=ctx.obj["db"], enable_scheduler=False)
    click.echo(orc.get_prometheus_metrics())


@cli.command("serve")
@click.option("--host", default=None, help="Bind host")
@click.option("--port", default=None, type=int, help="Bind port")
@click.option("--start-scheduler", is_flag=True, default=False)
@click.option("--workers", default=1, show_default=True, type=int)
@click.pass_context
def cmd_serve(
    ctx: click.Context,
    host: str | None,
    port: int | None,
    start_scheduler: bool,
    workers: int,
) -> None:
    """Launch FastAPI REST server."""
    import uvicorn

    cfg = get_config()
    bind_host = host or cfg.server.host
    bind_port = port or cfg.server.port

    if workers > 1:
        uvicorn.run(
            "agent.asgi:app",
            host=bind_host,
            port=bind_port,
            workers=workers,
            log_level=cfg.server.log_level,
        )
    else:
        app = create_app(db_path=ctx.obj["db"], start_scheduler=start_scheduler)
        uvicorn.run(app, host=bind_host, port=bind_port, log_level=cfg.server.log_level)


def main() -> None:
    """Console-script entry point."""
    cli(obj={})


if __name__ == "__main__":
    main()
