"""
Sub-project 4: Culturally-Aware Vietnamese Sentiment Analyzer.
Multi-label classifier for 6 sentiment dimensions using PhoBERT.
Dimensions: valence, arousal, face-saving, collectivist, indirect, explicit.
"""

from __future__ import annotations

from dataclasses import dataclass

SENTIMENT_LABELS = [
    "valence",  # positive(1) vs negative(-1) vs neutral(0)
    "arousal",  # high(1) vs low(-1) vs neutral(0)
    "face_saving",  # text is trying to save face (1=yes, 0=no)
    "collectivist",  # focuses on group/family over individual (1=yes, 0=no)
    "indirect",  # communicates indirectly (1=yes, 0=no)
    "explicit",  # states feelings explicitly (1=yes, 0=no)
]

SENTIMENT_EXPLANATION_PROMPT = """\
Bạn là chuyên gia phân tích cảm xúc văn bản tiếng Việt trong bối cảnh văn hóa.

VĂN BẢN: {text}

KẾT QUẢ PHÂN TÍCH:
- Cảm xúc chính (valence): {valence}
- Mức độ kích động (arousal): {arousal}
- Giữ thể diện (face_saving): {face_saving}
- Tư duy tập thể (collectivist): {collectivist}
- Giao tiếp gián tiếp (indirect): {indirect}
- Bộc lộ trực tiếp (explicit): {explicit}

Giải thích ngắn gọn (2-3 câu tiếng Anh) tại sao văn bản này thể hiện các đặc điểm văn hóa Việt Nam nêu trên.
Đề cập cụ thể từ ngữ hoặc cấu trúc ngôn ngữ.
"""

FACE_SAVING_MARKERS = [
    "xin lỗi",
    "thông cảm",
    "không dám",
    "không biết có đúng không",
    "tôi nghĩ",
    "có lẽ",
    "không chắc",
    "phiền",
    "làm phiền",
]

COLLECTIVIST_MARKERS = [
    "gia đình",
    "chúng ta",
    "mọi người",
    "cộng đồng",
    "tập thể",
    "cùng nhau",
    "anh em",
    "bà con",
    "đoàn kết",
]

INDIRECT_MARKERS = [
    "có lẽ",
    "hình như",
    "không chắc",
    "nếu có thể",
    "thực ra",
    "thật ra",
    "ngại",
    "không tiện",
]

NEGATIVE_WORDS = [
    "buồn",
    "tức",
    "giận",
    "lo",
    "sợ",
    "khó chịu",
    "thất vọng",
    "tệ",
    "xấu",
    "không vui",
    "chán",
    "mệt",
]

POSITIVE_WORDS = [
    "vui",
    "hạnh phúc",
    "tuyệt",
    "tốt",
    "thích",
    "yêu",
    "mừng",
    "phấn khởi",
    "hài lòng",
    "thoải mái",
    "ổn",
    "hay",
]

HIGH_AROUSAL = ["rất", "cực kỳ", "quá", "vô cùng", "kinh khủng", "tuyệt vời", "!!"]
LOW_AROUSAL = ["bình thường", "tạm", "ổn thôi", "không sao", "vẫn vậy"]


@dataclass
class SentimentResult:
    text: str
    valence: float  # -1.0 to 1.0
    arousal: float  # -1.0 to 1.0
    face_saving: float  # 0.0 to 1.0
    collectivist: float  # 0.0 to 1.0
    indirect: float  # 0.0 to 1.0
    explicit: float  # 0.0 to 1.0
    confidence_scores: dict[str, float]
    mean_confidence: float
    cultural_explanation: str
    model_used: str
    passes_gate: bool

    def to_dict(self) -> dict:
        return {
            "text": self.text[:200],
            "valence": self.valence,
            "arousal": self.arousal,
            "face_saving": self.face_saving,
            "collectivist": self.collectivist,
            "indirect": self.indirect,
            "explicit": self.explicit,
            "mean_confidence": self.mean_confidence,
            "cultural_explanation": self.cultural_explanation,
            "model_used": self.model_used,
            "passes_gate": self.passes_gate,
        }


class SentimentAnalyzer:
    CONFIDENCE_THRESHOLD = 0.60

    def __init__(self, llm_client=None, hf_manager=None, memory=None):
        self._llm = llm_client
        self._hf = hf_manager
        self._memory = memory
        self._phobert_pipeline = None

    def _get_phobert(self):
        if self._hf:
            try:
                return self._hf.get_phobert_sentiment()
            except Exception:
                pass
        return None

    def analyze(self, text: str, persona_context: dict | None = None) -> SentimentResult:
        scores, confidences = self._classify_all_dimensions(text)
        mean_conf = sum(confidences.values()) / max(len(confidences), 1)
        explanation = self._explain(text, scores)

        passes = mean_conf >= self.CONFIDENCE_THRESHOLD

        if self._memory:
            self._memory.save_experiment(
                sub_project="sentiment_analysis",
                input_text=text,
                result=scores,
                quality_score=mean_conf,
                cost_usd=0.0,
                model_used="phobert+heuristic",
            )

        return SentimentResult(
            text=text,
            valence=scores["valence"],
            arousal=scores["arousal"],
            face_saving=scores["face_saving"],
            collectivist=scores["collectivist"],
            indirect=scores["indirect"],
            explicit=scores["explicit"],
            confidence_scores=confidences,
            mean_confidence=round(mean_conf, 4),
            cultural_explanation=explanation,
            model_used="phobert+llm" if self._llm else "heuristic",
            passes_gate=passes,
        )

    def _classify_all_dimensions(self, text: str) -> tuple[dict[str, float], dict[str, float]]:
        pipeline = self._get_phobert()
        scores: dict[str, float] = {}
        confidences: dict[str, float] = {}

        valence, val_conf = self._classify_valence(text, pipeline)
        scores["valence"] = valence
        confidences["valence"] = val_conf

        arousal, ar_conf = self._classify_arousal(text)
        scores["arousal"] = arousal
        confidences["arousal"] = ar_conf

        face_saving, fs_conf = self._classify_binary_marker(text, FACE_SAVING_MARKERS)
        scores["face_saving"] = face_saving
        confidences["face_saving"] = fs_conf

        collectivist, col_conf = self._classify_binary_marker(text, COLLECTIVIST_MARKERS)
        scores["collectivist"] = collectivist
        confidences["collectivist"] = col_conf

        indirect, ind_conf = self._classify_binary_marker(text, INDIRECT_MARKERS)
        scores["indirect"] = indirect
        confidences["indirect"] = ind_conf

        scores["explicit"] = 1.0 - indirect
        confidences["explicit"] = ind_conf

        return scores, confidences

    def _classify_valence(self, text: str, pipeline) -> tuple[float, float]:
        if pipeline is not None:
            try:
                results = pipeline(text[:512])
                if results:
                    label = results[0]["label"].upper()
                    score = results[0]["score"]
                    if "POSITIVE" in label or "POS" in label:
                        return 1.0, score
                    if "NEGATIVE" in label or "NEG" in label:
                        return -1.0, score
                    return 0.0, score
            except Exception:
                pass

        lower = text.lower()
        pos_count = sum(1 for w in POSITIVE_WORDS if w in lower)
        neg_count = sum(1 for w in NEGATIVE_WORDS if w in lower)
        total = pos_count + neg_count
        if total == 0:
            return 0.0, 0.60
        valence = (pos_count - neg_count) / total
        confidence = min(0.5 + 0.1 * total, 0.85)
        return round(valence, 3), round(confidence, 3)

    def _classify_arousal(self, text: str) -> tuple[float, float]:
        lower = text.lower()
        high = sum(1 for w in HIGH_AROUSAL if w in lower)
        low = sum(1 for w in LOW_AROUSAL if w in lower)
        total = high + low
        if total == 0:
            return 0.0, 0.60
        arousal = (high - low) / total
        confidence = min(0.5 + 0.08 * total, 0.85)
        return round(arousal, 3), round(confidence, 3)

    def _classify_binary_marker(self, text: str, markers: list[str]) -> tuple[float, float]:
        lower = text.lower()
        hits = sum(1 for m in markers if m in lower)
        if hits == 0:
            return 0.0, 0.62
        score = min(1.0, hits * 0.35)
        confidence = min(0.5 + 0.12 * hits, 0.90)
        return round(score, 3), round(confidence, 3)

    def _explain(self, text: str, scores: dict) -> str:
        if not self._llm:
            return self._heuristic_explanation(scores)
        try:
            prompt = SENTIMENT_EXPLANATION_PROMPT.format(
                text=text[:300],
                valence=f"{scores['valence']:+.2f}",
                arousal=f"{scores['arousal']:+.2f}",
                face_saving=f"{scores['face_saving']:.2f}",
                collectivist=f"{scores['collectivist']:.2f}",
                indirect=f"{scores['indirect']:.2f}",
                explicit=f"{scores['explicit']:.2f}",
            )
            res = self._llm.complete(prompt, task="sentiment_explanation", max_tokens=200)
            return res.get("text", self._heuristic_explanation(scores))
        except Exception:
            return self._heuristic_explanation(scores)

    def _heuristic_explanation(self, scores: dict) -> str:
        parts = []
        if scores["valence"] > 0.3:
            parts.append("positive sentiment")
        elif scores["valence"] < -0.3:
            parts.append("negative sentiment")
        else:
            parts.append("neutral tone")
        if scores["face_saving"] > 0.3:
            parts.append("face-saving language patterns")
        if scores["collectivist"] > 0.3:
            parts.append("collectivist framing")
        if scores["indirect"] > 0.3:
            parts.append("indirect communication style")
        return (
            f"Text shows {', '.join(parts) if parts else 'no strong cultural signals'}. "
            f"Vietnamese cultural dimensions detected via lexical markers."
        )

    def batch_analyze(self, texts: list[str]) -> list[SentimentResult]:
        return [self.analyze(t) for t in texts]
