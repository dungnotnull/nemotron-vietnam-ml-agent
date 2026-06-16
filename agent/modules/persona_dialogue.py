"""
Sub-project 1: Persona-Adaptive Vietnamese Dialogue.
PhoBERT encodes user text → FAISS persona retrieval → Claude generates response.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from agent.modules.dataset_profiler import PersonaRecord

DIALOGUE_PROMPT = """\
Bạn là trợ lý tiếng Việt thích ứng theo phong cách giao tiếp của một nhân vật cụ thể.

Thông tin nhân vật:
- Tuổi: {age}
- Khu vực: {region}
- Nghề nghiệp: {occupation}
- Trình độ học vấn: {education}
- Cặp đại từ (cách xưng hô): xưng "{pronoun_self}", gọi người dùng là "{pronoun_user}"

Phong cách: {style_notes}

Hãy trả lời câu hỏi sau bằng tiếng Việt tự nhiên, phù hợp với nhân vật này.
Dưới 150 từ. Không giải thích vai trò.

CÂU HỎI: {user_message}
"""

STYLE_NOTES = {
    "north_formal": "Phong cách Hà Nội, trang trọng, lịch sự, dùng từ chuẩn mực.",
    "north_informal": "Phong cách Hà Nội, gần gũi, thoải mái, đôi khi dùng tiếng lóng.",
    "central_formal": "Phong cách miền Trung, trang trọng, giữ gìn truyền thống.",
    "central_informal": "Phong cách miền Trung, thân mật, có thể dùng phương ngữ.",
    "south_formal": "Phong cách miền Nam, trang trọng nhưng cởi mở, thực tế.",
    "south_informal": "Phong cách miền Nam, vui vẻ, thoải mái, dùng từ địa phương (hẻm, hổng, nè, hen).",
}


@dataclass
class DialogueResult:
    user_message: str
    matched_persona_id: str
    matched_persona_age: int
    matched_persona_region: str
    matched_persona_occupation: str
    similarity_score: float
    pronoun_pair: tuple[str, str]
    generated_response: str
    style_label: str
    cost_usd: float
    model_used: str
    pronoun_check_passed: bool


class PersonaDialogue:
    def __init__(
        self,
        llm_client: Any = None,
        hf_manager: Any = None,
        memory: Any = None,
    ) -> None:
        self._llm = llm_client
        self._hf = hf_manager
        self._memory = memory
        self._personas: list[PersonaRecord] = []
        self._embeddings: list[list[float]] = []
        self._index: Any = None

    def load_personas(self, personas: list[PersonaRecord]) -> None:
        self._personas = personas
        if self._hf:
            try:
                texts = [p.background_text[:256] for p in personas]
                self._embeddings = self._hf.encode_batch(texts, batch_size=64)
                self._build_index()
                return
            except Exception:
                pass
        self._embeddings = [self._tfidf_embed(p.background_text) for p in personas]
        self._build_index()

    def _tfidf_embed(self, text: str) -> list[float]:
        import hashlib
        import math

        words = text.lower().split()[:64]
        vec = [0.0] * 128
        for w in words:
            h = int(hashlib.md5(w.encode()).hexdigest(), 16) % 128
            vec[h] += 1.0
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        return [x / norm for x in vec]

    def _build_index(self) -> None:
        if not self._embeddings:
            return
        try:
            import faiss
            import numpy as np

            mat = np.array(self._embeddings, dtype="float32")
            faiss.normalize_L2(mat)
            dim = mat.shape[1]
            self._index = faiss.IndexFlatIP(dim)
            self._index.add(mat)
        except ImportError:
            self._index = None

    def _cosine_sim(self, a: list[float], b: list[float]) -> float:
        import math

        dot = sum(x * y for x, y in zip(a, b, strict=False))
        na = math.sqrt(sum(x * x for x in a)) or 1.0
        nb = math.sqrt(sum(x * x for x in b)) or 1.0
        return dot / (na * nb)

    def _encode_query(self, text: str) -> list[float]:
        if self._hf:
            try:
                return self._hf.encode(text)
            except Exception:
                pass
        return self._tfidf_embed(text)

    def _search_persona(self, query_emb: list[float], k: int = 3) -> list[tuple[int, float]]:
        if self._index is not None:
            try:
                import faiss
                import numpy as np

                q = np.array([query_emb], dtype="float32")
                faiss.normalize_L2(q)
                distances, indices = self._index.search(q, k)
                return [(int(indices[0][i]), float(distances[0][i])) for i in range(k)]
            except Exception:
                pass
        scores = [(i, self._cosine_sim(query_emb, emb)) for i, emb in enumerate(self._embeddings)]
        return sorted(scores, key=lambda x: -x[1])[:k]

    def generate(
        self,
        user_message: str,
        persona_id: str | None = None,
        k: int = 3,
    ) -> DialogueResult:
        if not self._personas:
            raise RuntimeError("Call load_personas() before generate()")

        if persona_id:
            persona = next((p for p in self._personas if p.persona_id == persona_id), None)
            if not persona:
                raise ValueError(f"Persona {persona_id} not found")
            sim_score = 1.0
        else:
            q_emb = self._encode_query(user_message)
            hits = self._search_persona(q_emb, k)
            best_idx, sim_score = hits[0]
            persona = self._personas[best_idx]

        style_label = persona.style_label
        style_notes = STYLE_NOTES.get(style_label, "Tự nhiên, thân thiện.")
        pronoun_self, pronoun_user = persona.pronoun_pair

        prompt = DIALOGUE_PROMPT.format(
            age=persona.age,
            region=persona.region,
            occupation=persona.occupation,
            education=persona.education,
            pronoun_self=pronoun_self,
            pronoun_user=pronoun_user,
            style_notes=style_notes,
            user_message=user_message,
        )

        response_text = ""
        cost_usd = 0.0
        model_used = "fallback"

        if self._llm:
            try:
                result = self._llm.complete(prompt, task="persona_dialogue", max_tokens=200)
                response_text = result.get("text", "")
                cost_usd = result.get("cost_usd", 0.0)
                model_used = result.get("model", "claude")
            except Exception:
                pass

        if not response_text:
            response_text = self._fallback_response(persona, user_message)

        pronoun_ok = self._check_pronoun(response_text, pronoun_self)

        if self._memory:
            self._memory.save_experiment(
                sub_project="persona_dialogue",
                input_text=user_message,
                result={"response": response_text, "persona_id": persona.persona_id},
                quality_score=sim_score,
                cost_usd=cost_usd,
                model_used=model_used,
            )

        return DialogueResult(
            user_message=user_message,
            matched_persona_id=persona.persona_id,
            matched_persona_age=persona.age,
            matched_persona_region=persona.region,
            matched_persona_occupation=persona.occupation,
            similarity_score=round(sim_score, 4),
            pronoun_pair=persona.pronoun_pair,
            generated_response=response_text,
            style_label=style_label,
            cost_usd=cost_usd,
            model_used=model_used,
            pronoun_check_passed=pronoun_ok,
        )

    def _fallback_response(self, persona: PersonaRecord, message: str) -> str:
        pronoun_self, pronoun_user = persona.pronoun_pair
        return (
            f"Cảm ơn {pronoun_user} đã hỏi. {pronoun_self.capitalize()} nghĩ vấn đề này "
            f"rất thú vị với người {persona.age} tuổi làm {persona.occupation} như {pronoun_self}. "
            f"Dựa trên kinh nghiệm ở {persona.region}, {pronoun_self} có thể chia sẻ thêm nếu {pronoun_user} muốn."
        )

    @staticmethod
    def _check_pronoun(text: str, expected: str) -> bool:
        if not expected or not text:
            return True
        first_person = expected.split("/")[0].strip().lower()
        return first_person in text.lower()
