"""
HuggingFace model manager for nemotron-vietnam-ml.
Lazy loading, CUDA auto-detect, 600s idle unload, TF-IDF fallback.
"""

from __future__ import annotations

import hashlib
import math
import os
import threading
from typing import Any

MODELS_DIR = os.getenv("MODELS_DIR", "models")

MODEL_REGISTRY = {
    "phobert": "vinai/phobert-base",
    "vit5": "VietAI/vit5-large",
    "multilingual_mpnet": "sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
    "minilm": "sentence-transformers/all-MiniLM-L6-v2",
    "bge_large": "BAAI/bge-large-en-v1.5",
    "bge_reranker": "BAAI/bge-reranker-large",
    "sentiment_fallback": "cardiffnlp/twitter-roberta-base-sentiment-latest",
}

IDLE_UNLOAD_SECONDS = 600


class HFModelManager:
    _instance: HFModelManager | None = None

    def __new__(cls) -> HFModelManager:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self) -> None:
        if self._initialized:
            return
        self._initialized = True
        self._models: dict[str, Any] = {}
        self._timers: dict[str, threading.Timer] = {}
        self._lock = threading.Lock()
        self._device = self._detect_device()
        os.makedirs(MODELS_DIR, exist_ok=True)

    def _detect_device(self) -> str:
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"

    # ── Generic helpers ──────────────────────────────────────────────────────

    def _reset_idle_timer(self, key: str) -> None:
        if key in self._timers:
            self._timers[key].cancel()
        timer = threading.Timer(IDLE_UNLOAD_SECONDS, self._unload, args=[key])
        timer.daemon = True
        timer.start()
        self._timers[key] = timer

    def _unload(self, key: str) -> None:
        with self._lock:
            if key in self._models:
                del self._models[key]

    # ── PhoBERT ─────────────────────────────────────────────────────────────

    def get_phobert_sentiment(self):
        key = "phobert_sentiment"
        with self._lock:
            if key not in self._models:
                try:
                    from transformers import pipeline as hf_pipeline

                    pipe = hf_pipeline(
                        "text-classification",
                        model=MODEL_REGISTRY["phobert"],
                        device=0 if self._device == "cuda" else -1,
                        cache_dir=MODELS_DIR,
                    )
                    self._models[key] = pipe
                except Exception:
                    self._models[key] = None
        self._reset_idle_timer(key)
        return self._models[key]

    # ── ViT5 ────────────────────────────────────────────────────────────────

    def get_vit5(self):
        key = "vit5"
        with self._lock:
            if key not in self._models:
                try:
                    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

                    tokenizer = AutoTokenizer.from_pretrained(
                        MODEL_REGISTRY["vit5"], cache_dir=MODELS_DIR
                    )
                    model = AutoModelForSeq2SeqLM.from_pretrained(
                        MODEL_REGISTRY["vit5"], cache_dir=MODELS_DIR
                    )
                    if self._device == "cuda":
                        model = model.to("cuda")
                    self._models[key] = (tokenizer, model)
                except Exception:
                    self._models[key] = None
        self._reset_idle_timer(key)
        return self._models[key]

    # ── Sentence Transformer (multilingual-mpnet) ───────────────────────────

    def _get_st_model(self, model_key: str):
        with self._lock:
            if model_key not in self._models:
                try:
                    from sentence_transformers import SentenceTransformer

                    model_id = MODEL_REGISTRY[model_key]
                    self._models[model_key] = SentenceTransformer(
                        model_id, cache_folder=MODELS_DIR, device=self._device
                    )
                except Exception:
                    self._models[model_key] = None
        self._reset_idle_timer(model_key)
        return self._models[model_key]

    def encode(self, text: str, model_key: str = "multilingual_mpnet") -> list[float]:
        model = self._get_st_model(model_key)
        if model is not None:
            try:
                return model.encode(text, normalize_embeddings=True).tolist()
            except Exception:
                pass
        return self._tfidf_fallback_encode(text)

    def encode_batch(
        self, texts: list[str], batch_size: int = 32, model_key: str = "multilingual_mpnet"
    ) -> list[list[float]]:
        model = self._get_st_model(model_key)
        if model is not None:
            try:
                embs = model.encode(
                    texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False
                )
                return embs.tolist()
            except Exception:
                pass
        return [self._tfidf_fallback_encode(t) for t in texts]

    def rerank(self, query: str, texts: list[str], top_k: int = 5) -> list[tuple[int, float]]:
        key = "bge_reranker"
        with self._lock:
            if key not in self._models:
                try:
                    from sentence_transformers import CrossEncoder

                    self._models[key] = CrossEncoder(
                        MODEL_REGISTRY[key], device=self._device, max_length=512
                    )
                except Exception:
                    self._models[key] = None
        self._reset_idle_timer(key)
        model = self._models[key]

        if model is not None:
            try:
                pairs = [(query, t) for t in texts]
                scores = model.predict(pairs)
                indexed = sorted(enumerate(scores), key=lambda x: -x[1])
                return [(i, float(s)) for i, s in indexed[:top_k]]
            except Exception:
                pass

        return self._heuristic_rerank(query, texts, top_k)

    def _heuristic_rerank(
        self, query: str, texts: list[str], top_k: int
    ) -> list[tuple[int, float]]:
        q_words = set(query.lower().split())
        scored = []
        for i, t in enumerate(texts):
            t_words = set(t.lower().split())
            overlap = len(q_words & t_words) / max(len(q_words), 1)
            scored.append((i, overlap))
        return sorted(scored, key=lambda x: -x[1])[:top_k]

    # ── Sentiment fallback ───────────────────────────────────────────────────

    def get_sentiment_fallback(self):
        key = "sentiment_fallback"
        with self._lock:
            if key not in self._models:
                try:
                    from transformers import pipeline as hf_pipeline

                    self._models[key] = hf_pipeline(
                        "sentiment-analysis",
                        model=MODEL_REGISTRY[key],
                        device=0 if self._device == "cuda" else -1,
                        cache_dir=MODELS_DIR,
                    )
                except Exception:
                    self._models[key] = None
        self._reset_idle_timer(key)
        return self._models[key]

    # ── TF-IDF fallback ──────────────────────────────────────────────────────

    @staticmethod
    def _tfidf_fallback_encode(text: str, dim: int = 768) -> list[float]:
        words = text.lower().split()[:128]
        vec = [0.0] * dim
        for w in words:
            h = int(hashlib.md5(w.encode()).hexdigest(), 16) % dim
            vec[h] += 1.0
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        return [x / norm for x in vec]
