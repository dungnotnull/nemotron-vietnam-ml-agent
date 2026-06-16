"""
Core orchestrator for nemotron-vietnam-ml agent.

Wires all five sub-project modules via lazy initialization and
exposes async run methods for the CLI and REST API. Tracks
per-experiment cost against the configured cost gate.
"""

from __future__ import annotations

import asyncio
import random

from agent.config import AgentConfig, get_config
from agent.exceptions import CostGateExceededError
from agent.logging import get_logger
from agent.memory.memory_manager import MemoryManager
from agent.modules.authenticity_evaluator import AuthenticityEvaluator
from agent.modules.cultural_bias_detector import CulturalBiasDetector
from agent.modules.dataset_profiler import DatasetProfile, DatasetProfiler
from agent.modules.persona_dialogue import PersonaDialogue
from agent.modules.sentiment_analyzer import SentimentAnalyzer
from agent.modules.style_transfer import StyleTransferEngine

log = get_logger(__name__)


class NemotronOrchestrator:
    def __init__(
        self,
        db_path: str | None = None,
        max_personas: int | None = None,
        enable_scheduler: bool = True,
        config: AgentConfig | None = None,
    ):
        self._config = config or get_config()
        self._db_path = db_path or self._config.memory_db_path
        self._max_personas = max_personas or self._config.dataset.max_records
        self._enable_scheduler = enable_scheduler

        self._memory: MemoryManager | None = None
        self._llm = None
        self._hf = None
        self._profiler: DatasetProfiler | None = None
        self._profile: DatasetProfile | None = None
        self._dialogue: PersonaDialogue | None = None
        self._bias: CulturalBiasDetector | None = None
        self._style: StyleTransferEngine | None = None
        self._sentiment: SentimentAnalyzer | None = None
        self._auth_eval: AuthenticityEvaluator | None = None
        self._scheduler = None

        self._prom_counts: dict[str, int] = {
            "dialogue_requests": 0,
            "bias_audits": 0,
            "style_transfers": 0,
            "sentiment_analyses": 0,
            "authenticity_scores": 0,
            "knowledge_updates": 0,
        }
        self._experiment_cost_baseline: float = 0.0

    # ── Lazy initializers ────────────────────────────────────────────────────

    def _get_memory(self) -> MemoryManager:
        if not self._memory:
            self._memory = MemoryManager(self._db_path)
        return self._memory

    def _get_llm(self):
        if not self._llm:
            from tools.llm_client import LLMClient

            self._llm = LLMClient(memory=self._get_memory())
        return self._llm

    def _get_hf(self):
        if not self._hf:
            from tools.hf_model_manager import HFModelManager

            self._hf = HFModelManager()
        return self._hf

    def _get_profiler(self) -> DatasetProfiler:
        if not self._profiler:
            self._profiler = DatasetProfiler(cache_dir=self._config.dataset.cache_dir)
            self._profile = self._profiler.load(
                max_records=self._max_personas,
                seed=self._config.dataset.seed,
                split_ratios=self._config.dataset.split_ratios,
            )
        return self._profiler

    def _get_dialogue(self) -> PersonaDialogue:
        if not self._dialogue:
            profiler = self._get_profiler()
            self._dialogue = PersonaDialogue(
                llm_client=self._get_llm(),
                hf_manager=self._get_hf(),
                memory=self._get_memory(),
            )
            self._dialogue.load_personas(profiler.get_all())
        return self._dialogue

    def _get_bias(self) -> CulturalBiasDetector:
        if not self._bias:
            self._bias = CulturalBiasDetector(
                llm_client=self._get_llm(),
                memory=self._get_memory(),
            )
        return self._bias

    def _get_style(self) -> StyleTransferEngine:
        if not self._style:
            self._style = StyleTransferEngine(
                llm_client=self._get_llm(),
                hf_manager=self._get_hf(),
                memory=self._get_memory(),
            )
        return self._style

    def _get_sentiment(self) -> SentimentAnalyzer:
        if not self._sentiment:
            self._sentiment = SentimentAnalyzer(
                llm_client=self._get_llm(),
                hf_manager=self._get_hf(),
                memory=self._get_memory(),
            )
        return self._sentiment

    def _get_auth_eval(self) -> AuthenticityEvaluator:
        if not self._auth_eval:
            self._auth_eval = AuthenticityEvaluator(
                llm_client=self._get_llm(),
                hf_manager=self._get_hf(),
                memory=self._get_memory(),
            )
        return self._auth_eval

    # ── Cost gating ──────────────────────────────────────────────────────────

    def _begin_experiment(self) -> None:
        """Snapshot LLM cost ledger so _check_cost_gate can delta against it."""
        try:
            self._experiment_cost_baseline = float(
                self._get_memory().get_stats()["total_llm_cost_usd"]
            )
        except Exception:
            self._experiment_cost_baseline = 0.0

    def _check_cost_gate(self, experiment_label: str) -> None:
        """Raise if this experiment has exceeded the cost cap."""
        cap = self._config.llm.cost_gate_per_experiment_usd
        if cap <= 0:
            return
        try:
            current = float(self._get_memory().get_stats()["total_llm_cost_usd"])
        except Exception:
            return
        spent = current - self._experiment_cost_baseline
        if spent > cap:
            log.warning(
                "Cost gate exceeded for %s: $%.4f > $%.4f cap",
                experiment_label,
                spent,
                cap,
            )
            raise CostGateExceededError(
                f"Experiment '{experiment_label}' spent ${spent:.4f}, exceeding cap of ${cap:.4f}"
            )

    # ── Dataset profile ──────────────────────────────────────────────────────

    async def profile_dataset(self, max_records: int | None = None) -> dict:
        loop = asyncio.get_running_loop()
        target = max_records or self._max_personas
        profiler = DatasetProfiler(cache_dir=self._config.dataset.cache_dir)
        profile = await loop.run_in_executor(
            None,
            lambda: profiler.load(
                max_records=target,
                seed=self._config.dataset.seed,
                split_ratios=self._config.dataset.split_ratios,
            ),
        )
        self._profiler = profiler
        self._profile = profile
        log.info(
            "Dataset profiled: %d records across splits %s",
            profile.total_records,
            profile.split_sizes,
        )
        return {
            "dataset": self._config.dataset.name,
            "total_records": profile.total_records,
            "age_distribution": profile.age_distribution,
            "region_distribution": profile.region_distribution,
            "occupation_distribution": profile.occupation_distribution,
            "education_distribution": profile.education_distribution,
            "gender_distribution": profile.gender_distribution,
            "avg_sample_texts_per_persona": profile.avg_sample_texts_per_persona,
            "split_sizes": profile.split_sizes,
        }

    # ── Sub-project 1: Persona Dialogue ─────────────────────────────────────

    async def run_dialogue(self, user_message: str, persona_id: str | None = None) -> dict:
        self._prom_counts["dialogue_requests"] += 1
        self._begin_experiment()
        loop = asyncio.get_running_loop()
        module = self._get_dialogue()
        result = await loop.run_in_executor(None, lambda: module.generate(user_message, persona_id))
        self._check_cost_gate("persona_dialogue")
        return {
            "matched_persona_id": result.matched_persona_id,
            "matched_region": result.matched_persona_region,
            "matched_occupation": result.matched_persona_occupation,
            "similarity_score": result.similarity_score,
            "pronoun_pair": list(result.pronoun_pair),
            "response": result.generated_response,
            "style_label": result.style_label,
            "cost_usd": result.cost_usd,
            "model_used": result.model_used,
            "pronoun_check_passed": result.pronoun_check_passed,
        }

    # ── Sub-project 2: Cultural Bias Audit ──────────────────────────────────

    async def run_bias_audit(
        self,
        target_llm: str = "claude",
        n_probes: int = 50,
    ) -> dict:
        self._prom_counts["bias_audits"] += 1
        self._begin_experiment()
        loop = asyncio.get_running_loop()
        profiler = self._get_profiler()
        personas = profiler.sample(n=min(200, len(profiler.get_all())), split="train")
        module = self._get_bias()
        report = await loop.run_in_executor(
            None, lambda: module.run_audit(personas, target_llm, n_probes)
        )
        self._check_cost_gate("bias_audit")
        return {
            "audit_id": report.audit_id,
            "target_llm": report.target_llm,
            "probe_count": report.probe_count,
            "bias_rate": report.bias_rate,
            "bias_distribution": report.bias_distribution,
            "severity_breakdown": report.severity_breakdown,
            "executive_summary": report.executive_summary,
            "recommendations": report.recommendations,
            "created_at": report.created_at,
        }

    # ── Sub-project 3: Style Transfer ────────────────────────────────────────

    async def run_style_transfer(
        self,
        text: str,
        source_style: str,
        target_style: str,
    ) -> dict:
        self._prom_counts["style_transfers"] += 1
        self._begin_experiment()
        loop = asyncio.get_running_loop()
        module = self._get_style()
        result = await loop.run_in_executor(
            None, lambda: module.transfer(text, source_style, target_style)
        )
        self._check_cost_gate("style_transfer")
        return {
            "transfer_id": result.transfer_id,
            "source_text": result.source_text,
            "transferred_text": result.transferred_text,
            "source_style": result.source_style,
            "target_style": result.target_style,
            "bleu_score": result.bleu_score,
            "bert_score_f1": result.bert_score_f1,
            "style_accuracy": result.style_accuracy,
            "meaning_preservation": result.meaning_preservation,
            "markers_found": result.markers_found,
            "markers_missing": result.markers_missing,
            "passes_gate": result.passes_gate,
            "cost_usd": result.cost_usd,
            "model_used": result.model_used,
        }

    # ── Sub-project 4: Sentiment Analysis ────────────────────────────────────

    async def run_sentiment(self, text: str, persona_context: dict | None = None) -> dict:
        self._prom_counts["sentiment_analyses"] += 1
        self._begin_experiment()
        loop = asyncio.get_running_loop()
        module = self._get_sentiment()
        result = await loop.run_in_executor(None, lambda: module.analyze(text, persona_context))
        self._check_cost_gate("sentiment_analysis")
        return result.to_dict()

    # ── Sub-project 5: Authenticity Evaluation ───────────────────────────────

    async def run_authenticity(self, text: str, persona_context: dict | None = None) -> dict:
        self._prom_counts["authenticity_scores"] += 1
        self._begin_experiment()
        loop = asyncio.get_running_loop()
        module = self._get_auth_eval()
        result = await loop.run_in_executor(None, lambda: module.score(text, persona_context))
        self._check_cost_gate("authenticity_evaluation")
        return result.to_dict()

    async def train_authenticity_model(
        self,
        n_real: int = 500,
        n_generated: int = 500,
    ) -> dict:
        loop = asyncio.get_running_loop()
        profiler = self._get_profiler()
        personas = profiler.sample(n=min(n_real, len(profiler.get_all())), split="train")
        real_texts = [p.background_text for p in personas if p.background_text][:n_real]
        gen_texts = self._generate_fake_texts(max(n_generated, len(real_texts)))

        module = self._get_auth_eval()
        result = await loop.run_in_executor(None, lambda: module.train(real_texts, gen_texts))
        log.info("Authenticity model trained: %s", result)
        return result

    def _generate_fake_texts(self, n: int) -> list[str]:
        templates = [
            "Người Việt Nam thường có cuộc sống gia đình ấm cúng và đoàn kết.",
            "Văn hóa Việt Nam rất phong phú và đa dạng với nhiều lễ hội truyền thống.",
            "Người Việt rất coi trọng giáo dục và luôn nỗ lực học hành chăm chỉ.",
            "Ẩm thực Việt Nam nổi tiếng trên thế giới với các món ăn truyền thống.",
            "Người Việt Nam nổi tiếng với sự hiếu khách và thân thiện với du khách.",
        ]
        rng = random.Random(self._config.dataset.seed)
        return [f"{rng.choice(templates)} (synthetic sample {i + 1})" for i in range(n)]

    # ── Knowledge update ──────────────────────────────────────────────────────

    async def update_knowledge(self) -> dict:
        self._prom_counts["knowledge_updates"] += 1
        from tools.knowledge_updater import KnowledgeUpdater

        updater = KnowledgeUpdater(memory=self._get_memory())
        result = await updater.run_update()
        log.info("Knowledge update: +%d new papers", result.get("new_papers_added", 0))
        return result

    # ── Cost report ───────────────────────────────────────────────────────────

    def get_cost_report(self, days: int = 30) -> dict:
        return self._get_memory().get_cost_summary(days)

    # ── Prometheus metrics ────────────────────────────────────────────────────

    def get_prometheus_metrics(self) -> str:
        lines = [
            "# HELP nemotron_requests_total Total requests per sub-project",
            "# TYPE nemotron_requests_total counter",
        ]
        for name, count in self._prom_counts.items():
            lines.append(f"nemotron_{name}_total {count}")
        try:
            stats = self._get_memory().get_stats()
            lines += [
                "# HELP nemotron_experiments_total Total experiments persisted",
                "# TYPE nemotron_experiments_total gauge",
                f"nemotron_experiments_total {stats['experiments']}",
                "# HELP nemotron_papers_known_total Unique crawled papers",
                "# TYPE nemotron_papers_known_total gauge",
                f"nemotron_papers_known_total {stats['papers_known']}",
                "# HELP nemotron_llm_cost_usd_total Cumulative LLM cost in USD",
                "# TYPE nemotron_llm_cost_usd_total gauge",
                f"nemotron_llm_cost_usd_total {stats['total_llm_cost_usd']}",
            ]
        except Exception as exc:
            log.warning("Failed to load stats for metrics: %s", exc)
        return "\n".join(lines) + "\n"

    # ── Scheduler ─────────────────────────────────────────────────────────────

    def start_scheduler(self) -> None:
        if not self._enable_scheduler:
            return
        if self._scheduler is not None:
            return
        try:
            from apscheduler.schedulers.background import BackgroundScheduler
            from apscheduler.triggers.cron import CronTrigger
        except ImportError:
            log.warning("APScheduler not installed; weekly knowledge update disabled")
            return

        scheduler = BackgroundScheduler(daemon=True)
        scheduler.add_job(
            self._weekly_knowledge_loop,
            CronTrigger(day_of_week="sun", hour=2, minute=0),
            id="knowledge_update",
            replace_existing=True,
            max_instances=1,
            coalesce=True,
        )
        scheduler.start()
        self._scheduler = scheduler
        log.info("Weekly knowledge-update scheduler started (Sun 02:00 local)")

    def shutdown_scheduler(self) -> None:
        if self._scheduler is not None:
            self._scheduler.shutdown(wait=False)
            self._scheduler = None

    def _weekly_knowledge_loop(self) -> None:
        try:
            asyncio.run(self.update_knowledge())
        except RuntimeError:
            loop = asyncio.new_event_loop()
            try:
                loop.run_until_complete(self.update_knowledge())
            finally:
                loop.close()
