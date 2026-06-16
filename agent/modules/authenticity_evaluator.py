"""
Sub-project 5: Vietnamese Text Authenticity Evaluator.
Trains a PhoBERT discriminator on real persona texts vs LLM-generated text.
Scores 0-1 authenticity and explains cultural markers via LLM.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    pass

AUTHENTICITY_PROMPT = """\
You are a cultural linguistics expert specializing in Vietnamese text authenticity.

The following text received an authenticity score of {score:.2f}/1.0
(1.0 = fully authentic Vietnamese cultural expression by a native speaker).

TEXT: {text}

PERSONA CONTEXT: {persona_context}

Explain in 2-3 sentences:
1. What cultural/linguistic markers are present that support authenticity
2. What markers are absent or feel artificial (if score < 0.7)
3. One specific suggestion for improvement (if score < 0.7)

Focus on concrete Vietnamese linguistic features (pronouns, particles, cultural references), not general writing quality.
"""

CULTURAL_MARKERS_POSITIVE = [
    "à",
    "ơi",
    "nhé",
    "nha",
    "hen",
    "nè",
    "chứ",
    "thôi",
    "ạ",
    "dạ",
    "vâng",
    "thưa",
    "gia đình",
    "bà con",
    "anh em",
    "tôi",
    "mình",
    "em",
    "anh",
    "chị",
    "cô",
    "chú",
    "mà",
    "thật ra",
    "thực ra",
]

CULTURAL_MARKERS_NEGATIVE = [
    "I ",
    " me ",
    " my ",
    " we ",
    " you ",
    "thank you",
    "please",
    "sorry",
]

GENERIC_PATTERNS = [
    "như một người Việt Nam",
    "là người Việt",
    "theo văn hóa Việt Nam",
    "truyền thống Việt Nam",
]


@dataclass
class AuthenticityResult:
    text: str
    authenticity_score: float
    confidence: float
    cultural_markers_present: list[str]
    cultural_markers_absent: list[str]
    cultural_explanation: str
    is_likely_authentic: bool
    model_used: str
    cost_usd: float
    passes_gate: bool

    def to_dict(self) -> dict:
        return {
            "authenticity_score": round(self.authenticity_score, 4),
            "confidence": round(self.confidence, 4),
            "is_likely_authentic": self.is_likely_authentic,
            "cultural_markers_present": self.cultural_markers_present,
            "cultural_explanation": self.cultural_explanation,
            "passes_gate": self.passes_gate,
        }


class AuthenticityEvaluator:
    AUC_THRESHOLD = 0.75
    SCORE_THRESHOLD = 0.60

    def __init__(self, llm_client=None, hf_manager=None, memory=None):
        self._llm = llm_client
        self._hf = hf_manager
        self._memory = memory
        self._discriminator = None
        self._tokenizer = None
        self._trained = False
        self._train_history: list[dict] = []

    def train(
        self,
        real_texts: list[str],
        generated_texts: list[str],
        epochs: int = 3,
    ) -> dict:
        try:
            return self._train_phobert_discriminator(real_texts, generated_texts, epochs)
        except Exception:
            return self._train_logistic_fallback(real_texts, generated_texts)

    def _train_phobert_discriminator(
        self, real_texts: list[str], gen_texts: list[str], epochs: int
    ) -> dict:
        import torch
        from torch.utils.data import DataLoader, TensorDataset
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        model_name = "vinai/phobert-base"
        self._tokenizer = AutoTokenizer.from_pretrained(model_name)
        self._discriminator = AutoModelForSequenceClassification.from_pretrained(
            model_name, num_labels=2
        )

        all_texts = real_texts + gen_texts
        labels = [1] * len(real_texts) + [0] * len(gen_texts)

        enc = self._tokenizer(
            all_texts, padding=True, truncation=True, max_length=256, return_tensors="pt"
        )
        label_tensor = torch.tensor(labels)
        dataset = TensorDataset(enc["input_ids"], enc["attention_mask"], label_tensor)
        loader = DataLoader(dataset, batch_size=8, shuffle=True)

        optimizer = torch.optim.AdamW(self._discriminator.parameters(), lr=2e-5)
        self._discriminator.train()

        for _ in range(epochs):
            total_loss = 0.0
            correct = 0
            for batch in loader:
                input_ids, attn_mask, batch_labels = batch
                outputs = self._discriminator(
                    input_ids=input_ids,
                    attention_mask=attn_mask,
                    labels=batch_labels,
                )
                loss = outputs.loss
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
                preds = outputs.logits.argmax(-1)
                correct += (preds == batch_labels).sum().item()

        self._trained = True
        acc = correct / max(len(all_texts), 1)
        return {"model": "phobert-discriminator", "accuracy": round(acc, 4), "epochs": epochs}

    def _train_logistic_fallback(self, real_texts: list[str], gen_texts: list[str]) -> dict:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression

        all_texts = real_texts + gen_texts
        labels = [1] * len(real_texts) + [0] * len(gen_texts)

        vectorizer = TfidfVectorizer(max_features=1000, analyzer="char_wb", ngram_range=(2, 4))
        X = vectorizer.fit_transform(all_texts)
        clf = LogisticRegression(max_iter=200, C=1.0)
        clf.fit(X, labels)

        self._discriminator = (vectorizer, clf)
        self._trained = True
        acc = clf.score(X, labels)
        return {"model": "tfidf-logistic", "accuracy": round(acc, 4)}

    def score(
        self,
        text: str,
        persona_context: dict | None = None,
    ) -> AuthenticityResult:
        score, confidence = self._compute_score(text)
        markers_present, markers_absent = self._detect_markers(text)
        explanation = self._explain(text, score, persona_context, markers_present, markers_absent)
        cost_usd = 0.0
        model_used = "discriminator+heuristic"

        passes = confidence >= 0.60 and len(markers_present) >= 1

        if self._memory:
            self._memory.save_experiment(
                sub_project="authenticity_evaluation",
                input_text=text,
                result={"score": score, "markers_present": markers_present},
                quality_score=score,
                cost_usd=cost_usd,
                model_used=model_used,
            )

        return AuthenticityResult(
            text=text,
            authenticity_score=round(score, 4),
            confidence=round(confidence, 4),
            cultural_markers_present=markers_present,
            cultural_markers_absent=markers_absent,
            cultural_explanation=explanation,
            is_likely_authentic=score >= self.SCORE_THRESHOLD,
            model_used=model_used,
            cost_usd=cost_usd,
            passes_gate=passes,
        )

    def _compute_score(self, text: str) -> tuple[float, float]:
        if self._trained and self._discriminator is not None:
            try:
                return self._discriminator_score(text)
            except Exception:
                pass
        return self._heuristic_score(text)

    def _discriminator_score(self, text: str) -> tuple[float, float]:
        import torch

        if isinstance(self._discriminator, tuple):
            vectorizer, clf = self._discriminator
            X = vectorizer.transform([text])
            proba = clf.predict_proba(X)[0]
            return float(proba[1]), float(max(proba))

        self._discriminator.eval()
        with torch.no_grad():
            enc = self._tokenizer(
                [text], padding=True, truncation=True, max_length=256, return_tensors="pt"
            )
            logits = self._discriminator(**enc).logits
            proba = torch.softmax(logits, dim=-1)[0]
            return float(proba[1]), float(proba.max())

    def _heuristic_score(self, text: str) -> tuple[float, float]:
        lower = text.lower()
        present = sum(1 for m in CULTURAL_MARKERS_POSITIVE if m in lower)
        negative = sum(1 for m in CULTURAL_MARKERS_NEGATIVE if m in lower)
        generic = sum(1 for m in GENERIC_PATTERNS if m in lower)

        score = min(1.0, 0.3 + present * 0.12 - negative * 0.15 - generic * 0.10)
        score = max(0.0, score)
        confidence = min(0.85, 0.50 + 0.05 * (present + negative))
        return round(score, 4), round(confidence, 4)

    def _detect_markers(self, text: str) -> tuple[list[str], list[str]]:
        lower = text.lower()
        present = [m for m in CULTURAL_MARKERS_POSITIVE if m in lower]
        absent = [m for m in CULTURAL_MARKERS_POSITIVE[:8] if m not in lower]
        return present[:8], absent[:4]

    def _explain(
        self,
        text: str,
        score: float,
        persona_context: dict | None,
        markers_present: list[str],
        markers_absent: list[str],
    ) -> str:
        context_str = json.dumps(persona_context, ensure_ascii=False) if persona_context else "N/A"

        if self._llm:
            try:
                prompt = AUTHENTICITY_PROMPT.format(
                    score=score,
                    text=text[:300],
                    persona_context=context_str[:200],
                )
                res = self._llm.complete(prompt, task="authenticity_explanation", max_tokens=250)
                text_out = res.get("text", "")
                if text_out:
                    return text_out
            except Exception:
                pass

        if score >= 0.7:
            return (
                f"Text shows authentic Vietnamese cultural markers: {', '.join(markers_present[:4])}. "
                f"Score {score:.2f} indicates native-like cultural expression."
            )
        return (
            f"Text partially authentic (score {score:.2f}). "
            f"Present: {markers_present[:4]}. "
            f"Missing: {markers_absent[:4]}. "
            f"Suggest adding conversational particles (nha, à, ơi) and appropriate pronoun registers."
        )

    def benchmark_llm(
        self,
        real_texts: list[str],
        llm_generated_texts: list[str],
    ) -> dict:
        real_scores = [self.score(t).authenticity_score for t in real_texts]
        llm_scores = [self.score(t).authenticity_score for t in llm_generated_texts]

        real_mean = sum(real_scores) / max(len(real_scores), 1)
        llm_mean = sum(llm_scores) / max(len(llm_scores), 1)

        try:
            from sklearn.metrics import roc_auc_score

            all_scores = real_scores + llm_scores
            all_labels = [1] * len(real_scores) + [0] * len(llm_scores)
            auc = roc_auc_score(all_labels, all_scores)
        except Exception:
            auc = 0.0

        return {
            "real_text_mean_score": round(real_mean, 4),
            "llm_text_mean_score": round(llm_mean, 4),
            "score_gap": round(real_mean - llm_mean, 4),
            "discriminator_auc": round(auc, 4),
            "passes_gate": auc >= self.AUC_THRESHOLD,
        }
