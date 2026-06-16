# CLAUDE.md — nemotron-vietnam-ml

## Agent Identity
**Name:** Nemotron Vietnam ML Research Agent  
**Version:** 1.0.0  
**Cluster:** E — AI/ML Application Agents  
**Build Phase:** Phase 1 — Core Agent Modules  

## Tagline
Five novel ML/DL research applications built on the nvidia/Nemotron-Personas-Vietnam dataset — persona-adaptive dialogue, cultural bias auditing, Vietnamese style transfer, culturally-aware sentiment analysis, and text authenticity evaluation.

## Problem Statement
The nvidia/Nemotron-Personas-Vietnam dataset contains rich Vietnamese cultural persona profiles, yet the NLP community has barely scratched the surface of its potential beyond basic fine-tuning. This agent identifies and implements five under-explored ML/DL applications: (1) adapting AI dialogue systems to Vietnamese demographic personas in real-time, (2) systematically auditing LLMs for cultural misrepresentation of Vietnam, (3) transferring writing styles between Vietnamese sociocultural groups, (4) performing sentiment analysis that accounts for Vietnamese indirect communication norms, and (5) evaluating AI-generated Vietnamese text for cultural authenticity. Each sub-project runs as an autonomous pipeline with its own model stack, dataset splits, and reproducible evaluation metrics — forming a comprehensive research platform that self-improves via weekly literature crawling.

## Agent Architecture Summary
1. **Dataset Profiler** (`modules/dataset_profiler.py`) — loads nvidia/Nemotron-Personas-Vietnam via HuggingFace datasets API, profiles persona distribution (age/region/occupation/education), generates train/val/test splits, caches locally, exposes typed `PersonaRecord` objects to all sub-projects.
2. **Persona-Adaptive Dialogue** (`modules/persona_dialogue.py`) — sub-project 1: PhoBERT encodes incoming user text → cosine similarity against persona embeddings → top-3 persona match → Claude generates persona-consistent response.
3. **Cultural Bias Detector** (`modules/cultural_bias_detector.py`) — sub-project 2: constructs cloze-style cultural probes from persona attributes → submits to target LLM → classifies bias type (stereotyping/omission/factual error) → outputs audit report.
4. **Style Transfer Engine** (`modules/style_transfer.py`) — sub-project 3: VietAI/vit5-large fine-tuned (LoRA) for source→target persona style transfer; evaluated by style accuracy + meaning preservation (BERTScore).
5. **Cultural Sentiment Analyzer** (`modules/sentiment_analyzer.py`) — sub-project 4: PhoBERT fine-tuned multi-label classifier for 6 sentiment dimensions (valence/arousal/face-saving/collectivist/indirect/explicit); benchmark on persona dialogue samples.
6. **Authenticity Evaluator** (`modules/authenticity_evaluator.py`) — sub-project 5: discriminator model trained on real persona texts vs LLM-generated imitations; scores 0–1 cultural authenticity; benchmark for Vietnamese LLM evaluation.

## Module List
| File | Description |
|------|-------------|
| `agent/modules/dataset_profiler.py` | Load, profile, split, and cache the Nemotron-Personas-Vietnam dataset |
| `agent/modules/persona_dialogue.py` | Real-time persona-adaptive Vietnamese dialogue (sub-project 1) |
| `agent/modules/cultural_bias_detector.py` | LLM cultural bias probe generation and audit (sub-project 2) |
| `agent/modules/style_transfer.py` | Vietnamese writing style transfer between persona groups (sub-project 3) |
| `agent/modules/sentiment_analyzer.py` | Culturally-aware multi-label Vietnamese sentiment analysis (sub-project 4) |
| `agent/modules/authenticity_evaluator.py` | AI-generated Vietnamese text authenticity scoring (sub-project 5) |

## Tools Used
| File | Description |
|------|-------------|
| `agent/memory/memory_manager.py` | SQLite-backed persistent memory for experiments, results, and cost tracking |
| `tools/knowledge_updater.py` | crawl4ai pipeline: ArXiv cs.CL+cs.LG + Semantic Scholar + ACL Anthology → SECOND-KNOWLEDGE-BRAIN.md weekly |
| `tools/llm_client.py` | Unified Claude/OpenAI/Ollama client with retry, streaming, and cost tracking |
| `tools/hf_model_manager.py` | HuggingFace lazy model loader: PhoBERT, ViT5, multilingual-mpnet, sentiment models |

## HuggingFace Models
| Model ID | Task | Why Chosen |
|----------|------|-----------|
| `vinai/phobert-base` | Vietnamese text encoding, persona matching | SOTA Vietnamese BERT; 16-point F1 gain over mBERT on ViNLI |
| `VietAI/vit5-large` | Style transfer text generation | Only Vietnamese T5 with CC100 pretraining; seq2seq for style transfer |
| `sentence-transformers/paraphrase-multilingual-mpnet-base-v2` | Cross-lingual embeddings, semantic similarity | Best multilingual model on MTEB multilingual benchmark |
| `cardiffnlp/twitter-roberta-base-sentiment-latest` | Sentiment fallback | Robust sentiment; used as fallback when PhoBERT not loaded |
| `BAAI/bge-large-en-v1.5` | Document embeddings, bias probe retrieval | #1 MTEB English; used for English-language analysis paths |
| `sentence-transformers/all-MiniLM-L6-v2` | Fast lightweight embeddings for clustering | 5× faster than BGE with acceptable quality for clustering |

## LLM API Integration
| Provider | Models | Use Cases |
|----------|--------|-----------|
| Claude (primary) | claude-opus-4-8 | Persona-adaptive dialogue generation, bias audit report synthesis, authenticity scoring explanation |
| OpenAI (fallback) | gpt-4o | Same use cases when Claude is unavailable |
| Ollama (offline) | llama3 / mistral | Privacy mode; high-volume probe generation |

## Knowledge Crawl Sources
- ArXiv: `cs.CL`, `cs.LG` — weekly
- Semantic Scholar: Vietnamese NLP, persona modeling, cultural bias in NLP
- ACL Anthology: EMNLP, ACL, NAACL Vietnamese NLP papers
- VLSP Workshop proceedings (Vietnamese Language and Speech Processing)
- HuggingFace Papers daily digest
- Papers with Code: Vietnamese NLP leaderboards

## Supporting Tools (`tools/`)
- `knowledge_updater.py` — ArXiv XML API + Semantic Scholar graph API; SHA256 dedup; weekly APScheduler; appends to SECOND-KNOWLEDGE-BRAIN.md
- `llm_client.py` — Claude/OpenAI/Ollama with exponential backoff (1s/2s/4s), streaming, PRIVACY_MODE env override, per-call cost logging
- `hf_model_manager.py` — Singleton registry; lazy loading; CUDA auto-detect; 600s idle unload; TF-IDF fallback encode

## Active Development Tasks
- [x] Dataset profiler: load, profile, split Nemotron-Personas-Vietnam
- [x] Sub-project 1: persona-adaptive dialogue pipeline
- [x] Sub-project 2: cultural bias detector and audit report
- [x] Sub-project 3: style transfer (VietAI/vit5-large)
- [x] Sub-project 4: cultural sentiment multi-label classifier
- [x] Sub-project 5: authenticity evaluator discriminator
- [x] Memory manager: SQLite WAL, experiment tracking
- [x] LLM client: Claude/OpenAI/Ollama unified
- [x] HF model manager: PhoBERT/ViT5/mpnet lazy loading
- [x] Knowledge updater: ArXiv cs.CL+cs.LG weekly crawl
- [x] Docker: docker-compose.yml with GPU profile
- [x] Tests: 5+ scenarios, 35+ unit tests
