"""
Dataset Profiler — loads and profiles nvidia/Nemotron-Personas-Vietnam.

Provides typed :class:`PersonaRecord` objects and reproducible
train/val/test splits. Falls back to a deterministic synthetic
generator when the HuggingFace Hub is unreachable so the rest of
the pipeline keeps working in offline / CI environments.
"""

from __future__ import annotations

import json
import os
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path

from agent.logging import get_logger

log = get_logger(__name__)

DATASET_NAME = "nvidia/Nemotron-Personas-Vietnam"
CACHE_DIR = Path("data/dataset_cache")

PRONOUN_PAIRS = {
    "elderly_formal": ("cụ", "con"),
    "senior_formal": ("ông/bà", "tôi/con"),
    "adult_formal": ("anh/chị", "tôi/em"),
    "adult_peer": ("bạn", "mình/tôi"),
    "young_peer": ("bạn/cậu", "mình/tớ"),
    "child": ("em", "anh/chị/con"),
}

REGIONS = ["Miền Bắc", "Miền Trung", "Miền Nam"]

EDUCATION_LEVELS = [
    "Tiểu học",
    "Trung học cơ sở",
    "Trung học phổ thông",
    "Cao đẳng",
    "Đại học",
    "Sau đại học",
]


@dataclass
class PersonaRecord:
    persona_id: str
    age: int
    region: str
    occupation: str
    education: str
    gender: str
    personality_traits: list[str] = field(default_factory=list)
    interests: list[str] = field(default_factory=list)
    background_text: str = ""
    sample_texts: list[str] = field(default_factory=list)
    pronoun_pair: tuple[str, str] = ("anh/chị", "tôi")

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def style_label(self) -> str:
        formality = "formal" if self.education in ("Đại học", "Sau đại học") else "informal"
        region_code = (
            "north" if "Bắc" in self.region else ("central" if "Trung" in self.region else "south")
        )
        return f"{region_code}_{formality}"


@dataclass
class DatasetProfile:
    total_records: int
    age_distribution: dict[str, int]
    region_distribution: dict[str, int]
    occupation_distribution: dict[str, int]
    education_distribution: dict[str, int]
    gender_distribution: dict[str, int]
    avg_sample_texts_per_persona: float
    split_sizes: dict[str, int]


def _assign_pronoun_pair(persona: dict) -> tuple[str, str]:
    age = int(persona.get("age", 30))
    edu = persona.get("education", "")
    is_formal = edu in ("Đại học", "Sau đại học")
    if age >= 65:
        return ("cụ", "con")
    if age >= 50:
        return ("ông/bà", "con/tôi")
    if age >= 30:
        return ("anh/chị", "tôi") if is_formal else ("anh/chị", "mình")
    if age >= 18:
        return ("bạn", "tôi") if is_formal else ("bạn/cậu", "mình/tớ")
    return ("em", "anh/chị")


def _parse_hf_record(record: dict, idx: int) -> PersonaRecord:
    raw_text = record.get("text", record.get("persona", ""))
    lines = [line.strip() for line in raw_text.split("\n") if line.strip()]

    age = 30
    for line in lines:
        if "tuổi" in line or "age" in line.lower():
            digits = "".join(c for c in line if c.isdigit())
            if digits and len(digits) <= 2:
                age = int(digits)
                break

    region = "Miền Bắc"
    for r in REGIONS:
        if r in raw_text:
            region = r
            break

    education = "Đại học"
    for edu in EDUCATION_LEVELS:
        if edu in raw_text:
            education = edu
            break

    persona_dict = {
        "age": age,
        "region": region,
        "education": education,
    }

    return PersonaRecord(
        persona_id=f"persona_{idx:06d}",
        age=age,
        region=region,
        occupation=record.get("occupation", "Nhân viên văn phòng"),
        education=education,
        gender=record.get("gender", "không xác định"),
        personality_traits=record.get("personality_traits", []),
        interests=record.get("interests", []),
        background_text=raw_text[:2048],
        sample_texts=[raw_text[:512]] if raw_text else [],
        pronoun_pair=_assign_pronoun_pair(persona_dict),
    )


class DatasetProfiler:
    def __init__(self, cache_dir: str = str(CACHE_DIR)):
        self._cache_dir = Path(cache_dir)
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        self._records: list[PersonaRecord] = []
        self._splits: dict[str, list[int]] = {}

    def load(
        self,
        max_records: int = 5000,
        seed: int = 42,
        split_ratios: tuple[float, float, float] = (0.8, 0.1, 0.1),
    ) -> DatasetProfile:
        cache_file = self._cache_dir / f"personas_{max_records}.json"
        if cache_file.exists():
            self._records = self._load_from_cache(cache_file)
        else:
            self._records = self._load_from_hf(max_records, cache_file)

        self._make_splits(split_ratios, seed)
        return self._build_profile()

    def _load_from_hf(self, max_records: int, cache_file: Path) -> list[PersonaRecord]:
        if os.environ.get("HF_HUB_OFFLINE") or os.environ.get("HF_DATASETS_OFFLINE"):
            log.info("Offline mode (HF_HUB_OFFLINE) — using synthetic personas")
            return self._generate_synthetic(max_records, cache_file)
        try:
            from datasets import load_dataset

            ds = load_dataset(DATASET_NAME, split="train", streaming=True)
            records = []
            for i, row in enumerate(ds):
                if i >= max_records:
                    break
                records.append(_parse_hf_record(row, i))

            with open(cache_file, "w", encoding="utf-8") as f:
                json.dump([r.to_dict() for r in records], f, ensure_ascii=False, indent=2)
            log.info("Loaded %d personas from HuggingFace %s", len(records), DATASET_NAME)
            return records
        except Exception as exc:
            log.warning("HuggingFace load failed (%s); generating synthetic personas", exc)
            return self._generate_synthetic(max_records, cache_file)

    def _generate_synthetic(self, max_records: int, cache_file: Path) -> list[PersonaRecord]:
        rng = random.Random(42)
        occupations = [
            "Giáo viên",
            "Kỹ sư",
            "Bác sĩ",
            "Nông dân",
            "Lập trình viên",
            "Nhân viên văn phòng",
            "Sinh viên",
            "Tiểu thương",
            "Công nhân",
            "Nghệ sĩ",
        ]
        genders = ["Nam", "Nữ"]
        traits = [
            ["thân thiện", "cởi mở"],
            ["nghiêm túc", "kiên nhẫn"],
            ["sáng tạo", "năng động"],
            ["hướng nội", "cẩn thận"],
        ]
        interests = [
            ["đọc sách", "nấu ăn"],
            ["thể thao", "âm nhạc"],
            ["du lịch", "nhiếp ảnh"],
            ["công nghệ", "game"],
        ]

        records = []
        for i in range(max_records):
            age = rng.randint(18, 75)
            region = rng.choice(REGIONS)
            edu = rng.choice(EDUCATION_LEVELS)
            occ = rng.choice(occupations)
            gender = rng.choice(genders)
            bg = (
                f"Tôi là {occ}, {age} tuổi, sống ở {region}. "
                f"Tôi đã học xong {edu} và hiện đang làm việc trong lĩnh vực của mình. "
                f"Cuộc sống của tôi bận rộn nhưng tôi cố gắng cân bằng công việc và gia đình."
            )
            persona_dict = {"age": age, "region": region, "education": edu}
            records.append(
                PersonaRecord(
                    persona_id=f"persona_{i:06d}",
                    age=age,
                    region=region,
                    occupation=occ,
                    education=edu,
                    gender=gender,
                    personality_traits=rng.choice(traits),
                    interests=rng.choice(interests),
                    background_text=bg,
                    sample_texts=[bg],
                    pronoun_pair=_assign_pronoun_pair(persona_dict),
                )
            )

        with open(cache_file, "w", encoding="utf-8") as f:
            json.dump([r.to_dict() for r in records], f, ensure_ascii=False, indent=2)
        return records

    def _load_from_cache(self, cache_file: Path) -> list[PersonaRecord]:
        with open(cache_file, encoding="utf-8") as f:
            data = json.load(f)
        records = []
        for d in data:
            pronoun_pair = tuple(d.pop("pronoun_pair", ["anh/chị", "tôi"]))
            r = PersonaRecord(**d, pronoun_pair=pronoun_pair)
            records.append(r)
        return records

    def _make_splits(self, ratios: tuple[float, float, float], seed: int) -> None:
        n = len(self._records)
        indices = list(range(n))
        random.Random(seed).shuffle(indices)
        train_end = int(n * ratios[0])
        val_end = train_end + int(n * ratios[1])
        self._splits = {
            "train": indices[:train_end],
            "val": indices[train_end:val_end],
            "test": indices[val_end:],
        }

    def _build_profile(self) -> DatasetProfile:
        from collections import Counter

        ages = [r.age for r in self._records]
        age_bins = {"18-29": 0, "30-44": 0, "45-59": 0, "60+": 0}
        for a in ages:
            if a < 30:
                age_bins["18-29"] += 1
            elif a < 45:
                age_bins["30-44"] += 1
            elif a < 60:
                age_bins["45-59"] += 1
            else:
                age_bins["60+"] += 1

        avg_samples = sum(len(r.sample_texts) for r in self._records) / max(len(self._records), 1)

        return DatasetProfile(
            total_records=len(self._records),
            age_distribution=age_bins,
            region_distribution=dict(Counter(r.region for r in self._records)),
            occupation_distribution=dict(
                Counter(r.occupation for r in self._records).most_common(10)
            ),
            education_distribution=dict(Counter(r.education for r in self._records)),
            gender_distribution=dict(Counter(r.gender for r in self._records)),
            avg_sample_texts_per_persona=avg_samples,
            split_sizes={k: len(v) for k, v in self._splits.items()},
        )

    def get_split(self, split: str = "train") -> list[PersonaRecord]:
        indices = self._splits.get(split, [])
        return [self._records[i] for i in indices]

    def get_all(self) -> list[PersonaRecord]:
        return self._records

    def get_by_id(self, persona_id: str) -> PersonaRecord | None:
        for r in self._records:
            if r.persona_id == persona_id:
                return r
        return None

    def sample(self, n: int, split: str = "train", seed: int = 0) -> list[PersonaRecord]:
        pool = self.get_split(split)
        rng = random.Random(seed)
        return rng.sample(pool, min(n, len(pool)))
