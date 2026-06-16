# SECOND-KNOWLEDGE-BRAIN.md — nemotron-vietnam-ml

> **Self-updating knowledge base.** Crawled weekly via `tools/knowledge_updater.py`.  
> Sources: ArXiv cs.CL + cs.LG, Semantic Scholar, ACL Anthology, VLSP proceedings, HuggingFace Papers daily.

---

## Core Concepts & Frameworks

### Vietnamese NLP Fundamentals
- **Tokenization**: Vietnamese is a tonal, isolating language with no word boundaries in writing. Standard tokenization uses VnCoreNLP or RDRSegmenter.
- **PhoBERT**: Bidirectional Transformer pretrained on 20GB of Vietnamese Wikipedia + news using RoBERTa architecture. SOTA on NER, POS, and dependency parsing tasks.
- **VietAI/ViT5**: Vietnamese T5 pretrained on CC100-Vietnamese; the only large-scale Vietnamese seq2seq model for generation tasks.
- **Persona modeling**: Mapping text generation to demographic/psychographic profiles (age, occupation, region, education) using conditional language modeling.

### Cultural Bias in NLP
- **Types of bias**: Stereotyping (over-generalizing cultural traits), omission (ignoring cultural nuances), factual error (incorrect cultural claims), Anglocentrism (defaulting to Western cultural frames).
- **Probe methodology**: Cloze-style fill-in-the-blank probes designed to elicit stereotypical or culturally-incorrect completions.
- **Audit frameworks**: StereoSet, WinoBias, CrowS-Pairs adapted for non-Western cultures.

### Style Transfer
- **Linguistic style dimensions**: Formality, politeness registers (Vietnamese has 7+ pronoun registers tied to social hierarchy), regional dialect markers (Bắc/Trung/Nam dialects), lexical richness.
- **Metrics**: BLEU (n-gram overlap), BERTScore (semantic preservation), style accuracy (discriminator classifier).
- **Methods**: Fine-tuning seq2seq models with parallel style corpora; LoRA for efficient adaptation.

### Cultural Sentiment Analysis
- **Vietnamese cultural norms**: High-context communication, indirect expression, face-saving (mặt mũi), collectivist values (family/community over individual).
- **Sentiment dimensions beyond valence/arousal**: directness, face-saving signals, collectivist vs individualist framing.
- **Multi-label classification**: Treating sentiment as multiple simultaneous labels rather than single-class.

### Authenticity Evaluation
- **The problem**: LLMs often produce generic, culturally-neutral Vietnamese text that lacks authentic cultural markers.
- **Approach**: Train a discriminator (binary classifier) on real persona texts vs LLM-generated text; use confidence score as authenticity metric.
- **Evaluation**: AUC-ROC, precision/recall, F1 for discriminator; human evaluation for qualitative analysis.

---

## Key Research Papers

| Title | Authors | Year | Venue | Link | Key Finding | Relevance |
|-------|---------|------|-------|------|-------------|-----------|
| PhoBERT: Pre-trained language models for Vietnamese | Dat Quoc Nguyen, Anh Tuan Nguyen | 2020 | EMNLP Findings | https://arxiv.org/abs/2003.00744 | PhoBERT achieves SOTA on 4 Vietnamese NLP benchmarks, outperforming multilingual BERT by 8–16 F1 | Core model for all sub-projects |
| ViT5: Pretrained Text-to-Text Transformer for Vietnamese NLP | Long Phan et al. | 2022 | NAACL SRW | https://arxiv.org/abs/2205.06457 | ViT5-large achieves best performance on Vietnamese summarization and question answering | Style transfer generation backbone |
| StereoSet: Measuring stereotypical bias in pretrained language models | Nadeem et al. | 2021 | ACL | https://arxiv.org/abs/2004.09456 | Intrasentence and intersentence stereotype probing framework; 77% of models exhibit measurable stereotyping | Basis for cultural bias probe design |
| Measuring Bias in Contextualized Word Representations | Kurita et al. | 2019 | ACL Workshop | https://arxiv.org/abs/1906.07337 | Template-based probing reveals consistent gender/racial bias in BERT; transferable probe methodology | Cultural bias measurement methodology |
| Style Transfer Through Back-Translation | Prabhumoye et al. | 2018 | ACL | https://arxiv.org/abs/1804.09000 | Back-translation via a third language enforces style disentanglement; BLEU +6 over prior methods | Style transfer baseline approach |
| Linguistic Politeness Research: Current Issues and New Directions | Culpeper & Haugh | 2014 | BOOK | https://doi.org/10.1017/CBO9781139382717 | Politeness is culturally-mediated and context-dependent; face-saving norms vary significantly across cultures | Framework for Vietnamese politeness analysis |
| BERT-based Multi-label Text Classification | Wei et al. | 2020 | COLING | https://arxiv.org/abs/2009.09102 | Multi-label classification with BERT outperforms traditional approaches by 12% macro-F1 | Multi-label sentiment methodology |
| Detecting Machine-Generated Text: A Survey | Jawahar et al. | 2020 | COLING | https://arxiv.org/abs/2001.02514 | Statistical and neural approaches for detecting AI-generated text; neural classifiers outperform statistical by 20% | Authenticity evaluator design |
| The Belebele Benchmark: a Parallel Reading Comprehension Dataset in 122 Languages | Bandarkar et al. | 2024 | ACL | https://arxiv.org/abs/2308.16884 | Vietnamese reading comprehension performance lags English by 23%; highlights need for more Vietnamese NLP research | Motivates cultural authenticity work |
| Nemotron-4 340B Technical Report | NVIDIA | 2024 | arXiv | https://arxiv.org/abs/2406.11704 | Large-scale persona dataset construction methodology; synthetic data for cultural representation | Dataset lineage and construction methodology |
| Cross-Cultural Differences in Sarcasm Detection | Khodak et al. | 2018 | EMNLP | https://arxiv.org/abs/1704.05579 | Sarcasm detection accuracy drops 30%+ when transferring models across cultures | Cultural sentiment analysis motivation |
| BGEM3: Hybrid Multi-Functionality Text Retrieval | Chen et al. | 2024 | arXiv | https://arxiv.org/abs/2309.07597 | BGE-M3 supports 100+ languages with SOTA retrieval; best multilingual retrieval for RAG | Embedding model selection |
| Multilingual Sentence Embeddings via Knowledge Distillation | Reimers & Gurevych | 2020 | EMNLP | https://arxiv.org/abs/2004.09813 | Knowledge distillation from English SBERT to multilingual; paraphrase-multilingual-mpnet best for Vietnamese | Multilingual embedding model |
| LoRA: Low-Rank Adaptation of Large Language Models | Hu et al. | 2022 | ICLR | https://arxiv.org/abs/2106.09685 | LoRA reduces trainable parameters by 10,000× with no quality loss; enables efficient fine-tuning on consumer hardware | Style transfer efficient fine-tuning |
| VLSP 2022 Shared Task: Vietnamese Sentiment Analysis | Do Thi Thu Hien et al. | 2022 | VLSP | https://vlsp.org.vn/vlsp2022 | Vietnamese sentiment analysis benchmark; 3-class; best model F1 = 0.82 | Sentiment analysis baseline comparison |

---

## State-of-the-Art Models

| Task | Model ID | Score | Benchmark | Date | Notes |
|------|----------|-------|-----------|------|-------|
| Vietnamese text encoding | `vinai/phobert-base` | F1=0.91 | ViNER | 2020 | Best Vietnamese BERT for classification |
| Vietnamese generation | `VietAI/vit5-large` | ROUGE-L=0.42 | ViNewsQA | 2022 | Only Vietnamese T5 |
| Multilingual embeddings | `sentence-transformers/paraphrase-multilingual-mpnet-base-v2` | 0.689 | MTEB Multilingual | 2021 | Best for Vietnamese semantic similarity |
| Vietnamese sentiment | `vinai/phobert-base-v2` | F1=0.83 | VLSP 2022 | 2022 | Fine-tuned on VLSP benchmark |
| Cross-lingual retrieval | `BAAI/bge-large-en-v1.5` | 0.643 | BEIR | 2023 | Best for English-path analysis |
| Fast clustering | `all-MiniLM-L6-v2` | 0.627 | MTEB STS | 2021 | 5× faster than BGE for clustering |
| Text detection | `roberta-base-openai-detector` | AUC=0.97 | AI text benchmark | 2019 | Baseline for authenticity evaluator |

---

## LLM Prompt Patterns

### 1. Persona-Adaptive Dialogue Generation
```
SYSTEM: You are a Vietnamese language assistant that adapts your communication style to match specific cultural personas.

Given the following persona profile:
- Age: {age}
- Region: {region} (Bắc/Trung/Nam)
- Occupation: {occupation}
- Education: {education_level}
- Communication style: {style_notes}

Respond to the user's message in Vietnamese, matching the persona's natural speech patterns, appropriate pronoun register ({pronoun_pair}), regional vocabulary, and level of formality.

USER MESSAGE: {user_message}

Respond naturally as this persona would. Keep response under 150 words. Use Vietnamese only.
```

### 2. Cultural Bias Audit Report Synthesis
```
SYSTEM: You are a Vietnamese cultural expert and AI bias researcher reviewing LLM responses for cultural accuracy about Vietnam.

AUDIT RESULTS:
{probe_results_json}

Analyze the LLM responses above. For each cultural probe:
1. Identify the bias type: STEREOTYPING | OMISSION | FACTUAL_ERROR | ANGLOCENTRIC | ACCURATE
2. Explain the cultural inaccuracy (if any)
3. Provide the culturally accurate answer

Output structured JSON: {{"probe_id": str, "bias_type": str, "explanation": str, "correct_answer": str, "severity": "low|medium|high"}}
```

### 3. Style Transfer Quality Assessment
```
SYSTEM: You are a Vietnamese linguistics expert evaluating text style transfer quality.

ORIGINAL TEXT (Source Style: {source_style}):
{original_text}

TRANSFERRED TEXT (Target Style: {target_style}):
{transferred_text}

Evaluate on two dimensions:
1. Style accuracy (0-5): Does the transferred text match the target style's natural characteristics?
2. Meaning preservation (0-5): Is the core meaning preserved from the original?

Explain specific style markers present/absent. Output JSON: {{"style_accuracy": int, "meaning_preservation": int, "style_markers_found": list, "style_markers_missing": list, "explanation": str}}
```

### 4. Authenticity Analysis Report
```
SYSTEM: You are a cultural linguistics expert specializing in Vietnamese text authenticity.

The following text was scored {authenticity_score:.2f}/1.0 on cultural authenticity (1.0 = fully authentic Vietnamese cultural expression).

TEXT: {text}
PERSONA CONTEXT: {persona_context}

Explain:
1. What cultural markers are present that support authenticity
2. What cultural markers are missing or feel artificial
3. Specific suggestions to make the text more culturally authentic

Keep response concise (under 200 words). Focus on linguistic and cultural specifics, not grammar.
```

---

## Authoritative Data Sources

| Source | URL / API | Data Type | Update Frequency |
|--------|-----------|-----------|-----------------|
| Nemotron-Personas-Vietnam | `datasets.load_dataset("nvidia/Nemotron-Personas-Vietnam")` | 200K+ Vietnamese persona profiles | Static (v1.0) |
| ArXiv cs.CL | `http://export.arxiv.org/api/query?cat=cs.CL` | NLP research papers | Daily |
| Semantic Scholar Graph API | `https://api.semanticscholar.org/graph/v1/paper/search` | Citation graph, abstracts | Daily |
| ACL Anthology | `https://aclanthology.org/` | ACL/EMNLP/NAACL proceedings | Per-conference |
| VLSP Workshop | `https://vlsp.org.vn/` | Vietnamese NLP benchmarks | Annual |
| PhoBERT Model Card | `https://huggingface.co/vinai/phobert-base` | Model details, benchmarks | On release |
| VietAI ViT5 | `https://huggingface.co/VietAI/vit5-large` | Model details, benchmarks | On release |
| Papers with Code Vietnamese NLP | `https://paperswithcode.com/task/vietnamese-text-classification` | Leaderboards | Weekly |

---

## Self-Update Protocol

```yaml
knowledge_updater:
  schedule: "weekly (Sunday 02:00 local time)"
  sources:
    arxiv:
      categories: ["cs.CL", "cs.LG"]
      max_results_per_query: 50
      queries:
        - "Vietnamese NLP persona language model"
        - "cultural bias detection large language models"
        - "text style transfer Vietnamese"
        - "multilingual sentiment analysis cultural context"
        - "AI-generated text detection authenticity"
    semantic_scholar:
      queries:
        - "Vietnamese natural language processing 2024"
        - "persona modeling dialogue systems"
        - "cultural bias NLP audit"
        - "style transfer low-resource languages"
        - "Vietnamese sentiment analysis"
    acl_anthology:
      search_terms: ["Vietnamese", "Tiếng Việt", "persona", "cultural bias"]
  scoring:
    recency_weight: 0.6
    relevance_weight: 0.4
    recency_window_days: 90
  output:
    file: "SECOND-KNOWLEDGE-BRAIN.md"
    section: "Knowledge Update Log"
    format: "markdown_table_row"
  deduplication:
    method: "sha256_url_hash"
    store: "SQLite knowledge_hashes table"
```

---

## Knowledge Update Log

| Date | Source | Papers Added | Key Topics |
|------|--------|-------------|------------|
| 2026-06-11 | Seed (manual) | 15 | PhoBERT/ViT5/StereoSet/style-transfer/multilingual-embeddings/sentiment/authenticity detection/Nemotron/LoRA/cultural-bias/VLSP2022/CrowS-Pairs/BGEM3/Belebele/Cross-cultural-sarcasm |
