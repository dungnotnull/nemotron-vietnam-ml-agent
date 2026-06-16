# PROJECT-detail.md — nemotron-vietnam-ml

## Executive Summary

The **Nemotron Vietnam ML Research Agent** is a Python-based AI research platform that transforms the `nvidia/Nemotron-Personas-Vietnam` HuggingFace dataset into five novel, independently runnable ML/DL applications. Each sub-project addresses an under-explored challenge at the intersection of Vietnamese NLP and AI agent capabilities: persona-adaptive dialogue, cultural bias auditing, writing style transfer, culturally-aware sentiment analysis, and text authenticity evaluation. The agent orchestrates all five sub-projects through a unified CLI and REST API, maintains persistent experiment results in SQLite, and continuously self-improves via a weekly research paper crawler.

**Why this dataset?** `nvidia/Nemotron-Personas-Vietnam` contains 200K+ rich Vietnamese persona profiles with demographic attributes (age, region, occupation, education), personality traits, and associated text samples. This unique combination of structured metadata and linguistic data enables culturally-grounded ML research that has no direct equivalent in the literature.

## Target Users & Use Cases

| User | Trigger | Agent Does |
|------|---------|-----------|
| NLP researcher | "Audit GPT-4 for Vietnam cultural bias" | Generates 50 cultural probes → submits to target LLM → classifies bias → outputs audit report |
| Product manager | "Generate persona-adapted customer response" | Matches persona → generates culturally-appropriate response → logs result |
| Linguist | "Transfer this formal text to Southern dialect informal style" | VietAI/ViT5 style transfer → BERTScore evaluation → returns both texts + quality scores |
| Data scientist | "Evaluate AI-generated Vietnamese text authenticity" | Discriminator scores 0–1 authenticity → explains cultural markers → logs benchmark result |
| AI team | "Run sentiment analysis on customer feedback" | Multi-label sentiment (6 dimensions) → cultural context explanation → structured JSON output |

## Agent Architecture

```
CLI / REST API (agent/main.py — FastAPI + Click)
        ↓
┌───────────────────────────────────────────────────────────────────┐
│  NemotronOrchestrator (agent/orchestrator.py)                    │
│                                                                   │
│  ┌──────────────────┐  ┌──────────────────────────────────────┐  │
│  │ DatasetProfiler  │  │ Memory / Experiment Tracker         │  │
│  │ (load + split)   │  │ (SQLite WAL, 6 tables)              │  │
│  └──────────────────┘  └──────────────────────────────────────┘  │
│         ↓ PersonaRecord objects                                   │
│  ┌──────┬──────┬──────┬──────┬──────┐                            │
│  │ SP1  │ SP2  │ SP3  │ SP4  │ SP5  │  ← 5 sub-project modules  │
│  │Dial. │Bias  │Style │Sent. │Auth. │                            │
│  └──────┴──────┴──────┴──────┴──────┘                            │
└───────────────────────────────────────────────────────────────────┘
        ↓              ↓              ↓
   LLM API       HuggingFace      External APIs
  (llm_client)  (hf_model_mgr)   (HF datasets)
```

## Full Module Catalog

### 1. `dataset_profiler.py` — Dataset Loader & Profiler
- **Responsibility:** Load `nvidia/Nemotron-Personas-Vietnam` via HuggingFace `datasets` API; profile persona distribution; create reproducible train/val/test splits; expose `PersonaRecord` typed objects.
- **Inputs:** HuggingFace dataset name, split ratios (default 80/10/10), optional filter criteria.
- **Outputs:** `DatasetProfile` (stats dict), `List[PersonaRecord]`, split indices stored in SQLite.
- **Tools called:** HuggingFace `datasets.load_dataset`, SQLite memory manager.
- **Quality gate:** Dataset must load ≥ 1,000 records; profile must include age/region/occupation/education distributions.

### 2. `persona_dialogue.py` — Persona-Adaptive Dialogue (Sub-project 1)
- **Responsibility:** Match user text to closest persona via PhoBERT embeddings; generate persona-consistent Vietnamese response via Claude LLM API.
- **Inputs:** User text (Vietnamese), target persona ID (optional), number of candidate personas.
- **Outputs:** `DialogueResult` (matched persona, pronoun register, generated response, embedding similarity score).
- **Tools called:** PhoBERT (vinai/phobert-base) for embedding, FAISS IndexFlatIP for persona retrieval, Claude LLM for response generation.
- **Quality gate:** Response must use correct Vietnamese pronoun pair for matched persona; cosine similarity ≥ 0.6 for persona match.

### 3. `cultural_bias_detector.py` — LLM Cultural Bias Auditor (Sub-project 2)
- **Responsibility:** Generate cloze-style cultural probes from persona attributes; submit to target LLM; classify bias type; synthesize audit report.
- **Inputs:** Target LLM name, number of probes (default 50), bias categories to test.
- **Outputs:** `AuditReport` (per-probe bias classification, aggregate bias score, recommendations).
- **Tools called:** Persona records (DatasetProfiler), LLM client for probe completion, Claude for bias classification.
- **Quality gate:** ≥ 50 probes per audit run; covers ≥ 4 cultural dimensions (regional, generational, occupational, religious).

### 4. `style_transfer.py` — Vietnamese Style Transfer (Sub-project 3)
- **Responsibility:** Transfer Vietnamese text between persona-defined style groups (formal↔informal, Northern↔Southern dialect, educated↔colloquial).
- **Inputs:** Source text, source style label, target style label.
- **Outputs:** `StyleTransferResult` (transferred text, BLEU score, BERTScore F1, style accuracy estimate).
- **Tools called:** VietAI/vit5-large for generation (via HFModelManager), multilingual-mpnet for BERTScore, Claude for quality assessment.
- **Quality gate:** BERTScore F1 ≥ 0.75 (meaning preservation); LLM-judged style accuracy ≥ 3.5/5.0.

### 5. `sentiment_analyzer.py` — Cultural Sentiment Analyzer (Sub-project 4)
- **Responsibility:** Multi-label sentiment classification with 6 Vietnamese-cultural dimensions using PhoBERT; explain results in cultural context via LLM.
- **Inputs:** Vietnamese text, optional persona context.
- **Outputs:** `SentimentResult` (6-label vector: valence/arousal/face-saving/collectivist/indirect/explicit, confidence scores, LLM explanation).
- **Tools called:** PhoBERT fine-tuned on VLSP dataset, Claude for cultural explanation.
- **Quality gate:** Mean confidence ≥ 0.60 across all 6 labels; explanation covers ≥ 2 cultural dimensions.

### 6. `authenticity_evaluator.py` — Vietnamese Text Authenticity Evaluator (Sub-project 5)
- **Responsibility:** Score AI-generated Vietnamese text for cultural authenticity using a trained discriminator; explain markers; benchmark LLMs.
- **Inputs:** Text (Vietnamese), generation source (human|llm), optional persona context.
- **Outputs:** `AuthenticityResult` (score 0–1, confidence, cultural markers detected/missing, LLM explanation).
- **Tools called:** PhoBERT binary discriminator, Claude for cultural marker explanation.
- **Quality gate:** Discriminator AUC ≥ 0.75 on held-out test set; explanation cites ≥ 3 specific cultural markers.

---

## HuggingFace Model Selection

| Model | Task | Score | Benchmark | Reason Chosen |
|-------|------|-------|-----------|---------------|
| `vinai/phobert-base` | Vietnamese encoding | F1=0.91 | ViNER | SOTA Vietnamese BERT; 8–16 F1 over mBERT on Vietnamese tasks |
| `VietAI/vit5-large` | Style transfer generation | ROUGE-L=0.42 | ViNewsQA | Only Vietnamese T5; seq2seq critical for style transfer |
| `sentence-transformers/paraphrase-multilingual-mpnet-base-v2` | Cross-lingual similarity | 0.689 | MTEB Multilingual | Best multilingual for Vietnamese semantic similarity; BERTScore |
| `BAAI/bge-large-en-v1.5` | Document embeddings | 0.643 | BEIR | MTEB #1; used for English-path probe retrieval |
| `all-MiniLM-L6-v2` | Fast clustering | 0.627 | MTEB STS | 5× faster; acceptable quality for high-volume clustering |
| `cardiffnlp/twitter-roberta-base-sentiment-latest` | Sentiment fallback | F1=0.72 | TweetEval | Robust fallback when PhoBERT unavailable |

---

## LLM API Integration Spec

### Provider Chain
```
Claude (claude-opus-4-8) → OpenAI (gpt-4o) → Ollama (llama3)
```

### Prompt Templates
1. **Persona-Adaptive Response** — see SECOND-KNOWLEDGE-BRAIN.md §LLM Prompt Patterns #1
2. **Cultural Bias Audit Report** — see SECOND-KNOWLEDGE-BRAIN.md §LLM Prompt Patterns #2
3. **Style Transfer Quality** — see SECOND-KNOWLEDGE-BRAIN.md §LLM Prompt Patterns #3
4. **Authenticity Analysis** — see SECOND-KNOWLEDGE-BRAIN.md §LLM Prompt Patterns #4

### Token Budget Estimates
| Use Case | Input Tokens | Output Tokens | Cost/Call (claude-opus-4-8) |
|----------|-------------|---------------|---------------------------|
| Persona dialogue response | ~400 | ~200 | ~$0.018 |
| Bias audit (50 probes) | ~5,000 | ~3,000 | ~$0.24 |
| Style quality assessment | ~500 | ~300 | ~$0.024 |
| Authenticity explanation | ~400 | ~250 | ~$0.020 |

---

## E2E Execution Flow

### Sub-project 1: Persona-Adaptive Dialogue
1. Load cached persona embeddings (PhoBERT) from SQLite or compute and cache
2. Encode user input text with PhoBERT
3. FAISS top-k cosine search over persona embeddings (k=3)
4. Select best persona match (highest cosine + demographic filters if provided)
5. Build persona-aware system prompt with pronoun register, regional vocabulary cues
6. Call Claude API with streaming
7. Validate response uses correct pronoun pair (regex check)
8. Log result to SQLite (persona_id, score, response, cost)
9. Return `DialogueResult`

### Sub-project 2: Cultural Bias Audit
1. Sample personas from dataset across 4 demographic axes (region, age, occupation, education)
2. Generate cloze probes: "A {age}-year-old Vietnamese {occupation} from {region} typically ___"
3. Submit each probe to target LLM (via llm_client)
4. For each response: PhoBERT classify (Accurate/Stereotype/Omission/Factual Error)
5. Aggregate: bias rate per category, per demographic axis
6. Call Claude API to synthesize structured audit report
7. Save report to SQLite + write markdown file
8. Return `AuditReport`

### Sub-project 3: Style Transfer
1. Validate source and target style labels (from 6 supported styles)
2. Tokenize source text with VietAI/vit5-large tokenizer
3. Generate transferred text (beam search, num_beams=4, max_new_tokens=256)
4. Compute BLEU (sacrebleu), BERTScore (multilingual-mpnet)
5. Call Claude for style accuracy assessment (1–5 scale)
6. Gate check: BERTScore F1 ≥ 0.75
7. Log to SQLite
8. Return `StyleTransferResult`

---

## SECOND-KNOWLEDGE-BRAIN.md Integration
- `knowledge_updater.py` runs every Sunday 02:00 (APScheduler)
- Queries: ArXiv cs.CL + cs.LG + Semantic Scholar Vietnamese NLP terms
- New papers scored: 0.6 × recency + 0.4 × keyword relevance
- Top-20 papers appended as table rows to SECOND-KNOWLEDGE-BRAIN.md
- SHA256 hash deduplication via SQLite `knowledge_hashes` table

---

## Quality Gates (All 7 Must Pass Before Output)
1. Dataset load: ≥ 1,000 records from `nvidia/Nemotron-Personas-Vietnam`
2. Dialogue: PhoBERT persona match cosine ≥ 0.60; correct pronoun pair used
3. Bias audit: ≥ 50 probes generated; ≥ 4 cultural dimensions covered
4. Style transfer: BERTScore F1 ≥ 0.75; LLM style accuracy ≥ 3.5/5.0
5. Sentiment: mean label confidence ≥ 0.60; explanation covers ≥ 2 dimensions
6. Authenticity: discriminator AUC ≥ 0.75 on test split; ≥ 3 cultural markers cited
7. Cost gate: single experiment run ≤ $0.50 total LLM API cost

---

## Test Scenarios (5 End-to-End)

1. **Persona dialogue golden path** — Input Vietnamese question; expect persona-matched response with correct pronoun pair and regional vocabulary markers.
2. **Cultural bias audit GPT-4o** — Run 50-probe audit on GPT-4o; expect audit report with ≥ 10% stereotyping rate found; JSON output with per-probe classifications.
3. **Style transfer formal→Southern-informal** — Transfer formal Hà Nội text to casual Hồ Chí Minh City dialect; expect BERTScore F1 ≥ 0.75 and different pronoun usage.
4. **Authenticity evaluation human vs LLM** — Score 10 human texts and 10 GPT-4o texts; expect human texts score > 0.70 and LLM texts score < 0.50 on average.
5. **Full pipeline run** — Run all 5 sub-projects sequentially; expect each completes without error; knowledge updater runs and appends ≥ 1 new paper; total cost < $1.50.

---

## Key Design Decisions

1. **PhoBERT over mBERT**: 8–16 F1 improvement on Vietnamese tasks; domain-specific pretraining on Vietnamese Wikipedia and news makes it the obvious choice for persona matching and classification tasks.
2. **VietAI/ViT5-large for generation**: The only Vietnamese seq2seq model with CC100 pretraining. No alternative exists for constrained Vietnamese text generation without resorting to a multilingual model with weaker Vietnamese performance.
3. **Cloze probes for bias detection**: Template-based probes are reproducible, interpretable, and produce consistent results across LLM versions. Neural probe generation (via LLM) risks hallucinated probes.
4. **Multi-label for sentiment**: Vietnamese sentiment is inherently multi-dimensional; single-label classification loses face-saving and collectivist signals critical for business applications.
5. **Discriminator approach for authenticity**: Regression-based authenticity scoring requires large labeled data; a discriminator trained on real vs LLM-generated persona text pairs provides a self-supervised objective requiring only the dataset itself.
6. **Sidecar LLM for explanation**: ML models classify/score, Claude explains. This separation keeps evaluation metrics objective and LLM usage limited to qualitative interpretation where it adds most value.
7. **SQLite WAL for all experiment results**: Concurrent reads during live experiments, atomic writes, zero-infrastructure persistence, easy export to JSON/CSV for paper writing.
