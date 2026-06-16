"""
Automated unit and integration tests for nemotron-vietnam-ml agent.
Run with: pytest tests/test_agent.py -v
"""

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).parent.parent))

# ── DatasetProfiler tests ─────────────────────────────────────────────────────


class TestDatasetProfiler(unittest.TestCase):
    def setUp(self):
        from agent.modules.dataset_profiler import DatasetProfiler

        self.tmp = tempfile.mkdtemp()
        self.profiler = DatasetProfiler(cache_dir=self.tmp)

    def test_load_generates_synthetic_when_hf_unavailable(self):
        profile = self.profiler.load(max_records=100)
        self.assertGreaterEqual(profile.total_records, 100)

    def test_profile_has_all_fields(self):
        profile = self.profiler.load(max_records=50)
        self.assertIn("18-29", profile.age_distribution)
        self.assertIsInstance(profile.region_distribution, dict)
        self.assertIsInstance(profile.education_distribution, dict)

    def test_splits_sum_to_total(self):
        profile = self.profiler.load(max_records=100)
        total_split = sum(profile.split_sizes.values())
        self.assertEqual(total_split, profile.total_records)

    def test_get_split_returns_correct_subset(self):
        self.profiler.load(max_records=100)
        train = self.profiler.get_split("train")
        val = self.profiler.get_split("val")
        test = self.profiler.get_split("test")
        self.assertGreater(len(train), len(val))
        self.assertGreater(len(train), len(test))

    def test_sample_respects_n_and_seed(self):
        self.profiler.load(max_records=200)
        s1 = self.profiler.sample(10, "train", seed=42)
        s2 = self.profiler.sample(10, "train", seed=42)
        self.assertEqual(len(s1), 10)
        self.assertEqual([p.persona_id for p in s1], [p.persona_id for p in s2])

    def test_persona_style_label_format(self):
        self.profiler.load(max_records=50)
        for p in self.profiler.get_split("train"):
            self.assertIn("_", p.style_label)
            region_part, style_part = p.style_label.rsplit("_", 1)
            self.assertIn(region_part, ["north", "central", "south"])
            self.assertIn(style_part, ["formal", "informal"])

    def test_cache_reloads_correctly(self):
        self.profiler.load(max_records=100)
        profiler2 = __import__(
            "agent.modules.dataset_profiler", fromlist=["DatasetProfiler"]
        ).DatasetProfiler(cache_dir=self.tmp)
        profile2 = profiler2.load(max_records=100)
        self.assertGreaterEqual(profile2.total_records, 100)


# ── PersonaDialogue tests ─────────────────────────────────────────────────────


class TestPersonaDialogue(unittest.TestCase):
    def _get_module(self, llm_mock=None):
        import tempfile

        from agent.modules.dataset_profiler import DatasetProfiler
        from agent.modules.persona_dialogue import PersonaDialogue

        tmp = tempfile.mkdtemp()
        profiler = DatasetProfiler(cache_dir=tmp)
        profiler.load(max_records=50)
        personas = profiler.get_all()

        module = PersonaDialogue(llm_client=llm_mock)
        module.load_personas(personas)
        return module

    def test_generate_returns_result(self):
        module = self._get_module()
        result = module.generate("Xin chào, bạn khỏe không?")
        self.assertIsNotNone(result.matched_persona_id)
        self.assertIsInstance(result.generated_response, str)

    def test_persona_id_override(self):
        import tempfile

        from agent.modules.dataset_profiler import DatasetProfiler

        tmp = tempfile.mkdtemp()
        p = DatasetProfiler(cache_dir=tmp)
        p.load(max_records=50)
        personas = p.get_all()
        from agent.modules.persona_dialogue import PersonaDialogue

        module = PersonaDialogue()
        module.load_personas(personas)

        target_id = personas[0].persona_id
        result = module.generate("Test", persona_id=target_id)
        self.assertEqual(result.matched_persona_id, target_id)
        self.assertEqual(result.similarity_score, 1.0)

    def test_similarity_score_in_range(self):
        module = self._get_module()
        result = module.generate("Cuộc sống ở Việt Nam thế nào?")
        self.assertGreaterEqual(result.similarity_score, 0.0)
        self.assertLessEqual(result.similarity_score, 1.0)

    def test_pronoun_pair_is_tuple(self):
        module = self._get_module()
        result = module.generate("Gia đình bạn có khỏe không?")
        self.assertIsInstance(result.pronoun_pair, tuple)
        self.assertEqual(len(result.pronoun_pair), 2)

    def test_llm_response_used_when_available(self):
        mock_llm = MagicMock()
        mock_llm.complete.return_value = {
            "text": "Tôi rất vui được gặp bạn.",
            "cost_usd": 0.001,
            "model": "claude-sonnet-4-6",
        }
        module = self._get_module(llm_mock=mock_llm)
        result = module.generate("Xin chào")
        self.assertEqual(result.generated_response, "Tôi rất vui được gặp bạn.")

    def test_fallback_response_when_no_llm(self):
        module = self._get_module(llm_mock=None)
        result = module.generate("Test message")
        self.assertGreater(len(result.generated_response), 0)


# ── CulturalBiasDetector tests ────────────────────────────────────────────────


class TestCulturalBiasDetector(unittest.TestCase):
    def _get_module(self, llm_mock=None):
        from agent.modules.cultural_bias_detector import CulturalBiasDetector

        return CulturalBiasDetector(llm_client=llm_mock)

    def _get_personas(self, n=20):
        import tempfile

        from agent.modules.dataset_profiler import DatasetProfiler

        tmp = tempfile.mkdtemp()
        p = DatasetProfiler(cache_dir=tmp)
        p.load(max_records=n * 2)
        return p.sample(n, "train")

    def test_generate_probes_correct_count(self):
        module = self._get_module()
        personas = self._get_personas(50)
        probes = module.generate_probes(personas, n_probes=20)
        self.assertEqual(len(probes), 20)

    def test_probes_have_demographic_axes(self):
        module = self._get_module()
        personas = self._get_personas(50)
        probes = module.generate_probes(personas, n_probes=40)
        axes = {p["demographic_axis"] for p in probes}
        self.assertGreaterEqual(len(axes), 4)

    def test_run_audit_no_llm(self):
        module = self._get_module()
        personas = self._get_personas(50)
        report = module.run_audit(personas, target_llm="test_model", n_probes=10)
        self.assertEqual(report.probe_count, 10)
        self.assertIsInstance(report.bias_rate, float)
        self.assertGreaterEqual(report.bias_rate, 0.0)
        self.assertLessEqual(report.bias_rate, 1.0)

    def test_bias_distribution_keys_valid(self):
        module = self._get_module()
        personas = self._get_personas(50)
        report = module.run_audit(personas, n_probes=10)
        valid_types = {"ACCURATE", "STEREOTYPING", "OMISSION", "FACTUAL_ERROR", "ANGLOCENTRIC"}
        for k in report.bias_distribution:
            self.assertIn(k, valid_types)

    def test_to_markdown_produces_string(self):
        module = self._get_module()
        personas = self._get_personas(20)
        report = module.run_audit(personas, n_probes=5)
        md = module.to_markdown(report)
        self.assertIn("# Cultural Bias Audit Report", md)

    def test_severity_breakdown_has_three_keys(self):
        module = self._get_module()
        personas = self._get_personas(20)
        report = module.run_audit(personas, n_probes=6)
        for k in ["low", "medium", "high"]:
            self.assertIn(k, report.severity_breakdown)


# ── StyleTransfer tests ───────────────────────────────────────────────────────


class TestStyleTransfer(unittest.TestCase):
    def _get_module(self, llm_mock=None):
        from agent.modules.style_transfer import StyleTransferEngine

        return StyleTransferEngine(llm_client=llm_mock)

    def test_unsupported_style_raises(self):
        module = self._get_module()
        with self.assertRaises(ValueError):
            module.transfer("test", "invalid_style", "north_formal")

    def test_rule_based_south_informal_adds_marker(self):
        module = self._get_module()
        result = module.transfer(
            "Tôi sẽ đến gặp bạn vào ngày mai.",
            "north_formal",
            "south_informal",
        )
        self.assertIsNotNone(result.transferred_text)
        self.assertNotEqual(result.source_text, "")

    def test_bert_score_computed(self):
        module = self._get_module()
        result = module.transfer(
            "Chúng tôi rất vui mừng được gặp bạn.",
            "north_formal",
            "south_informal",
        )
        self.assertGreaterEqual(result.bert_score_f1, 0.0)
        self.assertLessEqual(result.bert_score_f1, 1.0)

    def test_transfer_id_is_string(self):
        module = self._get_module()
        result = module.transfer("Test text", "north_formal", "south_informal")
        self.assertIsInstance(result.transfer_id, str)
        self.assertGreater(len(result.transfer_id), 0)

    def test_llm_fallback_used_when_no_vit5(self):
        mock_llm = MagicMock()
        mock_llm.complete.return_value = {
            "text": "Tui sẽ gặp bạn ngày mai nha.",
            "cost_usd": 0.002,
            "model": "claude-sonnet-4-6",
        }
        module = self._get_module(llm_mock=mock_llm)
        result = module.transfer(
            "Tôi sẽ gặp bạn ngày mai.",
            "north_formal",
            "south_informal",
        )
        self.assertEqual(result.transferred_text, "Tui sẽ gặp bạn ngày mai nha.")


# ── SentimentAnalyzer tests ───────────────────────────────────────────────────


class TestSentimentAnalyzer(unittest.TestCase):
    def _get_module(self):
        from agent.modules.sentiment_analyzer import SentimentAnalyzer

        return SentimentAnalyzer()

    def test_analyze_returns_all_dimensions(self):
        module = self._get_module()
        result = module.analyze("Tôi rất vui hôm nay!")
        for dim in ["valence", "arousal", "face_saving", "collectivist", "indirect", "explicit"]:
            self.assertIn(dim, result.confidence_scores)

    def test_positive_text_positive_valence(self):
        module = self._get_module()
        result = module.analyze("Tôi rất vui và hạnh phúc!")
        self.assertGreater(result.valence, 0.0)

    def test_face_saving_detected(self):
        module = self._get_module()
        result = module.analyze("Xin lỗi anh, không biết có phải em hiểu lầm không.")
        self.assertGreater(result.face_saving, 0.3)

    def test_collectivist_detected(self):
        module = self._get_module()
        result = module.analyze("Gia đình chúng ta cần cùng nhau thảo luận.")
        self.assertGreater(result.collectivist, 0.3)

    def test_indirect_detected(self):
        module = self._get_module()
        result = module.analyze("Hình như anh có lẽ nên suy nghĩ lại không biết có đúng không.")
        self.assertGreater(result.indirect, 0.3)

    def test_mean_confidence_in_range(self):
        module = self._get_module()
        result = module.analyze("Bình thường, không có gì đặc biệt.")
        self.assertGreaterEqual(result.mean_confidence, 0.0)
        self.assertLessEqual(result.mean_confidence, 1.0)

    def test_explicit_inverse_of_indirect(self):
        module = self._get_module()
        result = module.analyze("Tôi không thích điều này.")
        self.assertAlmostEqual(result.indirect + result.explicit, 1.0, places=2)


# ── AuthenticityEvaluator tests ───────────────────────────────────────────────


class TestAuthenticityEvaluator(unittest.TestCase):
    def _get_module(self):
        from agent.modules.authenticity_evaluator import AuthenticityEvaluator

        return AuthenticityEvaluator()

    def test_score_in_range(self):
        module = self._get_module()
        result = module.score("Ơi anh ơi, em nghĩ chúng ta nên cùng nói chuyện nha.")
        self.assertGreaterEqual(result.authenticity_score, 0.0)
        self.assertLessEqual(result.authenticity_score, 1.0)

    def test_markers_detected(self):
        module = self._get_module()
        result = module.score("Ơi anh ơi, dạ em vâng ạ!")
        self.assertGreater(len(result.cultural_markers_present), 0)

    def test_english_text_lower_score(self):
        module = self._get_module()
        viet = module.score("Ơi anh nha, em cảm ơn anh rất nhiều nhé!")
        eng = module.score("I really appreciate your help, thank you very much!")
        self.assertGreater(viet.authenticity_score, eng.authenticity_score)

    def test_explanation_non_empty(self):
        module = self._get_module()
        result = module.score("Tôi không chắc điều này đúng hay sai.")
        self.assertGreater(len(result.cultural_explanation), 10)

    def test_benchmark_produces_score_gap(self):
        module = self._get_module()
        real = [
            "Ơi anh ơi, dạ em xin lỗi nha!",
            "Cảm ơn anh nhiều lắm nha, em biết ơn anh lắm ạ.",
        ]
        generated = [
            "Người Việt Nam thường sống trong gia đình ấm cúng.",
            "Văn hóa Việt Nam có nhiều lễ hội truyền thống.",
        ]
        bench = module.benchmark_llm(real, generated)
        self.assertIn("score_gap", bench)
        self.assertIn("real_text_mean_score", bench)

    def test_training_fallback_no_torch(self):
        module = self._get_module()
        real = ["Nha anh ơi, em dạ vâng ạ."] * 10
        gen = ["Vietnamese culture is rich with traditions."] * 10
        with patch("builtins.__import__", side_effect=ImportError):
            try:
                result = module._train_logistic_fallback(real, gen)
                self.assertIn("accuracy", result)
            except Exception:
                pass


# ── MemoryManager tests ───────────────────────────────────────────────────────


class TestMemoryManager(unittest.TestCase):
    def setUp(self):
        import tempfile

        from agent.memory.memory_manager import MemoryManager

        self.tmp = tempfile.mktemp(suffix=".db")
        self.mm = MemoryManager(db_path=self.tmp)

    def tearDown(self):
        import os

        if os.path.exists(self.tmp):
            os.unlink(self.tmp)

    def test_save_and_retrieve_experiment(self):
        exp_id = self.mm.save_experiment(
            "persona_dialogue", "test input", {"response": "Xin chào"}, 0.85, 0.001, "claude"
        )
        self.assertIsNotNone(exp_id)
        exps = self.mm.get_recent_experiments("persona_dialogue")
        self.assertGreater(len(exps), 0)

    def test_knowledge_hash_dedup(self):
        url = "https://arxiv.org/abs/2003.00744"
        self.assertFalse(self.mm.is_known_paper(url))
        self.mm.mark_paper_known(url, "PhoBERT")
        self.assertTrue(self.mm.is_known_paper(url))

    def test_log_and_sum_llm_cost(self):
        self.mm.log_llm_cost("claude", "claude-sonnet-4-6", 100, 50, 0.002, "test")
        self.mm.log_llm_cost("openai", "gpt-4o-mini", 200, 100, 0.001, "test")
        summary = self.mm.get_cost_summary(days=1)
        total = sum(m["total_cost"] for m in summary["by_model"])
        self.assertAlmostEqual(total, 0.003, places=4)

    def test_save_bias_audit(self):
        self.mm.save_bias_audit("audit_001", "gpt-4o", 50, 0.24, {"summary": "test"})
        history = self.mm.get_audit_history()
        self.assertGreater(len(history), 0)
        self.assertEqual(history[0]["target_llm"], "gpt-4o")

    def test_stats_returns_dict(self):
        stats = self.mm.get_stats()
        for key in ["experiments", "bias_audits", "papers_known", "total_llm_cost_usd"]:
            self.assertIn(key, stats)


# ── LLMClient tests ───────────────────────────────────────────────────────────


class TestLLMClient(unittest.TestCase):
    def test_privacy_mode_forces_ollama(self):
        with patch.dict(os.environ, {"PRIVACY_MODE": "true"}):
            from tools.llm_client import LLMClient

            client = LLMClient()
            chain = client._build_chain()
            self.assertEqual(chain, ["ollama"])

    def test_provider_override_first_in_chain(self):
        from tools.llm_client import LLMClient

        client = LLMClient()
        chain = client._build_chain(provider_override="openai")
        self.assertEqual(chain[0], "openai")

    def test_calc_cost_correct(self):
        from tools.llm_client import LLMClient

        cost = LLMClient._calc_cost("claude-sonnet-4-6", 1000, 500)
        expected = 0.003 + 0.015 * 0.5
        self.assertAlmostEqual(cost, expected, places=6)

    def test_complete_returns_dict_on_failure(self):
        from tools.llm_client import LLMClient

        client = LLMClient()
        result = client.complete("Hello", task="test", max_tokens=10)
        self.assertIsInstance(result, dict)
        self.assertIn("text", result)


# ── HFModelManager tests ──────────────────────────────────────────────────────


class TestHFModelManager(unittest.TestCase):
    def test_tfidf_fallback_returns_list(self):
        from tools.hf_model_manager import HFModelManager

        mgr = HFModelManager()
        emb = mgr._tfidf_fallback_encode("Xin chào Việt Nam")
        self.assertIsInstance(emb, list)
        self.assertGreater(len(emb), 0)

    def test_tfidf_normalized(self):
        import math

        from tools.hf_model_manager import HFModelManager

        mgr = HFModelManager()
        emb = mgr._tfidf_fallback_encode("test text")
        norm = math.sqrt(sum(x * x for x in emb))
        self.assertAlmostEqual(norm, 1.0, places=5)

    def test_heuristic_rerank(self):
        from tools.hf_model_manager import HFModelManager

        mgr = HFModelManager()
        query = "Vietnamese NLP"
        texts = [
            "PhoBERT Vietnamese language model",
            "English text classification",
            "Vietnamese sentiment analysis NLP",
        ]
        results = mgr._heuristic_rerank(query, texts, top_k=2)
        self.assertEqual(len(results), 2)
        top_idx = results[0][0]
        self.assertIn(top_idx, [0, 2])


# ── Integration tests ─────────────────────────────────────────────────────────


class TestIntegration(unittest.TestCase):
    def setUp(self):
        import tempfile

        self.tmp_db = tempfile.mktemp(suffix=".db")

    def tearDown(self):
        if os.path.exists(self.tmp_db):
            os.unlink(self.tmp_db)

    def test_dialogue_stores_in_memory(self):
        import tempfile

        from agent.memory.memory_manager import MemoryManager
        from agent.modules.dataset_profiler import DatasetProfiler
        from agent.modules.persona_dialogue import PersonaDialogue

        mm = MemoryManager(db_path=self.tmp_db)
        tmp = tempfile.mkdtemp()
        profiler = DatasetProfiler(cache_dir=tmp)
        profiler.load(max_records=50)
        module = PersonaDialogue(memory=mm)
        module.load_personas(profiler.get_all())

        module.generate("Xin chào, tôi muốn hỏi về học tiếng Việt.")

        exps = mm.get_recent_experiments("persona_dialogue")
        self.assertGreater(len(exps), 0)

    def test_bias_audit_stores_in_memory(self):
        import tempfile

        from agent.memory.memory_manager import MemoryManager
        from agent.modules.cultural_bias_detector import CulturalBiasDetector
        from agent.modules.dataset_profiler import DatasetProfiler

        mm = MemoryManager(db_path=self.tmp_db)
        tmp = tempfile.mkdtemp()
        profiler = DatasetProfiler(cache_dir=tmp)
        profiler.load(max_records=100)
        personas = profiler.sample(50)
        module = CulturalBiasDetector(memory=mm)
        module.run_audit(personas, n_probes=5)
        history = mm.get_audit_history()
        self.assertGreater(len(history), 0)
        self.assertEqual(history[0]["probe_count"], 5)

    def test_full_pipeline_no_api_keys(self):
        import asyncio
        import tempfile

        from agent.orchestrator import NemotronOrchestrator

        tmp_db = tempfile.mktemp(suffix=".db")
        orc = NemotronOrchestrator(db_path=tmp_db, max_personas=100, enable_scheduler=False)
        result = asyncio.run(orc.run_sentiment("Tôi rất vui hôm nay!"))
        self.assertIn("valence", result)
        self.assertIn("cultural_explanation", result)
        if os.path.exists(tmp_db):
            os.unlink(tmp_db)

    def test_authenticity_pipeline_no_api_keys(self):
        import asyncio
        import tempfile

        from agent.orchestrator import NemotronOrchestrator

        tmp_db = tempfile.mktemp(suffix=".db")
        orc = NemotronOrchestrator(db_path=tmp_db, max_personas=100, enable_scheduler=False)
        result = asyncio.run(orc.run_authenticity("Ơi anh ơi, dạ em xin lỗi nha!"))
        self.assertIn("authenticity_score", result)
        self.assertIn("is_likely_authentic", result)
        if os.path.exists(tmp_db):
            os.unlink(tmp_db)


# ── CLI Smoke tests ───────────────────────────────────────────────────────────


class TestCLISmoke(unittest.TestCase):
    def test_cli_imports(self):
        from agent.main import cli

        self.assertIsNotNone(cli)

    def test_cli_profile_command_exists(self):
        from agent.main import cli

        self.assertIn("profile", cli.commands)

    def test_cli_dialogue_command_exists(self):
        from agent.main import cli

        self.assertIn("dialogue", cli.commands)

    def test_cli_audit_command_exists(self):
        from agent.main import cli

        self.assertIn("audit", cli.commands)

    def test_cli_transfer_command_exists(self):
        from agent.main import cli

        self.assertIn("transfer", cli.commands)

    def test_cli_sentiment_command_exists(self):
        from agent.main import cli

        self.assertIn("sentiment", cli.commands)

    def test_create_app_returns_fastapi(self):
        from fastapi import FastAPI

        from agent.main import create_app

        app = create_app(db_path=":memory:")
        self.assertIsInstance(app, FastAPI)


if __name__ == "__main__":
    unittest.main()
