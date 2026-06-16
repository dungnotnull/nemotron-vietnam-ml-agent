"""
Sub-project 3: Vietnamese Writing Style Transfer.
VietAI/vit5-large (seq2seq) transfers text between persona-defined style groups.
Evaluated by BLEU + BERTScore F1 + LLM style accuracy.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

SUPPORTED_STYLES = {
    "north_formal": "Tiếng Việt chuẩn mực, trang trọng, phong cách Hà Nội",
    "north_informal": "Tiếng Việt thân mật, phong cách miền Bắc",
    "central_formal": "Tiếng Việt trang trọng, phong cách miền Trung",
    "central_informal": "Tiếng Việt thân thiện, phong cách miền Trung",
    "south_formal": "Tiếng Việt trang trọng, phong cách miền Nam",
    "south_informal": "Tiếng Việt cởi mở, vui vẻ, phong cách miền Nam, dùng từ địa phương",
}

TRANSFER_PROMPT = """\
Bạn là chuyên gia chuyển đổi phong cách văn bản tiếng Việt.

VĂN BẢN GỐC ({source_style_desc}):
{source_text}

Hãy viết lại văn bản trên theo phong cách: {target_style_desc}

Yêu cầu:
- Giữ nguyên ý nghĩa cốt lõi
- Thay đổi từ ngữ, xưng hô, cấu trúc câu phù hợp với phong cách đích
- Không giải thích, chỉ trả lời văn bản đã chuyển đổi
"""

QUALITY_PROMPT = """\
Bạn là nhà ngôn ngữ học đánh giá chất lượng chuyển đổi phong cách tiếng Việt.

VĂN BẢN GỐC ({source_style}):
{source_text}

VĂN BẢN ĐÃ CHUYỂN ĐỔI (mục tiêu: {target_style}):
{transferred_text}

Đánh giá trên thang điểm 1-5:
1. Độ chính xác phong cách (style_accuracy): Văn bản đích có khớp phong cách {target_style_desc} không?
2. Bảo toàn ý nghĩa (meaning_preservation): Ý nghĩa cốt lõi có được giữ nguyên không?

Liệt kê dấu hiệu phong cách có/không có.
Trả lời JSON: {{"style_accuracy": int, "meaning_preservation": int, "markers_found": [...], "markers_missing": [...], "comment": "..."}}
"""


@dataclass
class StyleTransferResult:
    source_text: str
    transferred_text: str
    source_style: str
    target_style: str
    bleu_score: float
    bert_score_f1: float
    style_accuracy: float
    meaning_preservation: float
    markers_found: list[str]
    markers_missing: list[str]
    quality_comment: str
    passes_gate: bool
    cost_usd: float
    model_used: str
    transfer_id: str


class StyleTransferEngine:
    BERT_SCORE_THRESHOLD = 0.75
    STYLE_ACCURACY_THRESHOLD = 3.5

    def __init__(self, llm_client=None, hf_manager=None, memory=None):
        self._llm = llm_client
        self._hf = hf_manager
        self._memory = memory
        self._model = None

    def _get_vit5(self):
        if self._hf:
            try:
                return self._hf.get_vit5()
            except Exception:
                pass
        return None

    def transfer(
        self,
        source_text: str,
        source_style: str,
        target_style: str,
    ) -> StyleTransferResult:
        if source_style not in SUPPORTED_STYLES:
            raise ValueError(
                f"Unknown source_style: {source_style}. Choose from {list(SUPPORTED_STYLES)}"
            )
        if target_style not in SUPPORTED_STYLES:
            raise ValueError(
                f"Unknown target_style: {target_style}. Choose from {list(SUPPORTED_STYLES)}"
            )

        source_desc = SUPPORTED_STYLES[source_style]
        target_desc = SUPPORTED_STYLES[target_style]

        transferred, cost_usd, model_used = self._do_transfer(source_text, source_desc, target_desc)

        bleu = self._compute_bleu(source_text, transferred)
        bert_f1 = self._compute_bert_score(source_text, transferred)
        quality = self._assess_quality(
            source_text, transferred, source_style, target_style, target_desc
        )

        passes = (
            bert_f1 >= self.BERT_SCORE_THRESHOLD
            and quality["style_accuracy"] >= self.STYLE_ACCURACY_THRESHOLD
        )

        tid = hashlib.sha256(
            f"{source_style}{target_style}{source_text[:64]}".encode()
        ).hexdigest()[:16]

        if self._memory:
            self._memory.save_style_transfer(
                source_style=source_style,
                target_style=target_style,
                source_text=source_text,
                result_text=transferred,
                bert_score_f1=bert_f1,
                style_accuracy=quality["style_accuracy"],
            )

        return StyleTransferResult(
            source_text=source_text,
            transferred_text=transferred,
            source_style=source_style,
            target_style=target_style,
            bleu_score=round(bleu, 4),
            bert_score_f1=round(bert_f1, 4),
            style_accuracy=quality["style_accuracy"],
            meaning_preservation=quality["meaning_preservation"],
            markers_found=quality.get("markers_found", []),
            markers_missing=quality.get("markers_missing", []),
            quality_comment=quality.get("comment", ""),
            passes_gate=passes,
            cost_usd=cost_usd,
            model_used=model_used,
            transfer_id=tid,
        )

    def _do_transfer(
        self, source_text: str, source_desc: str, target_desc: str
    ) -> tuple[str, float, str]:
        vit5 = self._get_vit5()
        if vit5 is not None:
            try:
                result_text = self._vit5_generate(vit5, source_text, source_desc, target_desc)
                if result_text and len(result_text) > 10:
                    return result_text, 0.0, "vit5-large"
            except Exception:
                pass

        if self._llm:
            try:
                prompt = TRANSFER_PROMPT.format(
                    source_style_desc=source_desc,
                    source_text=source_text,
                    target_style_desc=target_desc,
                )
                res = self._llm.complete(prompt, task="style_transfer", max_tokens=512)
                return (
                    res.get("text", source_text),
                    res.get("cost_usd", 0.0),
                    res.get("model", "llm"),
                )
            except Exception:
                pass

        return self._rule_based_transfer(source_text, target_desc), 0.0, "rule_based"

    def _vit5_generate(
        self, model_tuple, source_text: str, source_desc: str, target_desc: str
    ) -> str:
        tokenizer, model = model_tuple
        prompt = f"Chuyển phong cách sang {target_desc}: {source_text}"
        inputs = tokenizer(prompt, return_tensors="pt", max_length=512, truncation=True)
        outputs = model.generate(
            **inputs,
            max_new_tokens=256,
            num_beams=4,
            early_stopping=True,
        )
        return tokenizer.decode(outputs[0], skip_special_tokens=True)

    def _rule_based_transfer(self, text: str, target_desc: str) -> str:
        result = text
        if "miền Nam" in target_desc or "south" in target_desc.lower():
            result = result.replace("tôi", "tui").replace("không", "hổng")
            if not result.endswith("nha") and not result.endswith("hen"):
                result = result.rstrip(".") + " nha."
        elif "trang trọng" in target_desc or "formal" in target_desc.lower():
            result = result.replace("tui", "tôi").replace("hổng", "không")
        return result

    def _compute_bleu(self, reference: str, hypothesis: str) -> float:
        try:
            import sacrebleu

            result = sacrebleu.sentence_bleu(hypothesis, [reference])
            return result.score / 100.0
        except ImportError:
            pass
        ref_tokens = set(reference.lower().split())
        hyp_tokens = set(hypothesis.lower().split())
        if not hyp_tokens:
            return 0.0
        overlap = len(ref_tokens & hyp_tokens)
        return overlap / len(hyp_tokens)

    def _compute_bert_score(self, reference: str, hypothesis: str) -> float:
        if self._hf:
            try:
                ref_emb = self._hf.encode(reference)
                hyp_emb = self._hf.encode(hypothesis)
                return self._cosine_sim(ref_emb, hyp_emb)
            except Exception:
                pass
        ref_words = set(reference.lower().split())
        hyp_words = set(hypothesis.lower().split())
        if not ref_words or not hyp_words:
            return 0.5
        overlap = len(ref_words & hyp_words)
        precision = overlap / len(hyp_words)
        recall = overlap / len(ref_words)
        if precision + recall == 0:
            return 0.0
        return 2 * precision * recall / (precision + recall)

    def _cosine_sim(self, a: list[float], b: list[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b, strict=False))
        na = math.sqrt(sum(x * x for x in a)) or 1.0
        nb = math.sqrt(sum(x * x for x in b)) or 1.0
        return dot / (na * nb)

    def _assess_quality(
        self,
        source: str,
        transferred: str,
        source_style: str,
        target_style: str,
        target_desc: str,
    ) -> dict:
        if not self._llm:
            return self._heuristic_quality(source, transferred, target_style)
        try:
            import json as _json

            prompt = QUALITY_PROMPT.format(
                source_style=source_style,
                source_text=source,
                target_style=target_style,
                transferred_text=transferred,
                target_style_desc=target_desc,
            )
            res = self._llm.complete(prompt, task="style_quality", max_tokens=300)
            text = res.get("text", "")
            start = text.find("{")
            end = text.rfind("}") + 1
            if start >= 0 and end > start:
                return _json.loads(text[start:end])
        except Exception:
            pass
        return self._heuristic_quality(source, transferred, target_style)

    def _heuristic_quality(self, source: str, transferred: str, target_style: str) -> dict:
        found = []
        missing = []
        if "south" in target_style:
            for marker in ["nha", "hen", "tui", "hổng"]:
                if marker in transferred:
                    found.append(marker)
                else:
                    missing.append(marker)
        style_acc = 4.0 if found else 2.5
        word_overlap = len(set(source.split()) & set(transferred.split())) / max(
            len(set(source.split())), 1
        )
        meaning_pres = min(5.0, word_overlap * 5.0 + 1.0)
        return {
            "style_accuracy": style_acc,
            "meaning_preservation": round(meaning_pres, 1),
            "markers_found": found,
            "markers_missing": missing,
            "comment": "Heuristic assessment (LLM unavailable).",
        }
