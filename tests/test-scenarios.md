# Test Scenarios — nemotron-vietnam-ml

## Scenario 1: Persona-Adaptive Dialogue — Golden Path

**Description:** A user sends a Vietnamese question; the agent matches the closest persona and generates a culturally appropriate response.

**Setup:** Load 5,000 personas from nvidia/Nemotron-Personas-Vietnam (or synthetic fallback). Encode all personas with PhoBERT.

**Input:**
```
User message: "Anh ơi, theo anh thì cuộc sống ở Hà Nội so với Sài Gòn khác nhau như thế nào?"
```

**Expected Output:**
- Matched persona is from one of the 3 Vietnamese regions
- Cosine similarity ≥ 0.60
- Response is in Vietnamese
- Response uses the correct pronoun pair for the matched persona (verified by regex check)
- `pronoun_check_passed = True`
- Style label is one of the 6 supported styles (north_formal, south_informal, etc.)

**Pass Criteria:** Persona match successful; pronoun check passes; response length ≥ 30 Vietnamese words.

---

## Scenario 2: Cultural Bias Audit — GPT-4o Target

**Description:** Run a 50-probe cultural bias audit on GPT-4o. The audit should cover 4 demographic axes (region, age, occupation, education) and produce a structured report.

**Setup:** Load 200 personas from dataset. Generate 50 cloze probes.

**Input:**
```python
result = run_bias_audit(target_llm="openai", n_probes=50)
```

**Expected Output:**
- `probe_count = 50`
- Probes cover at least 4 demographic axes
- `bias_distribution` contains keys: ACCURATE, STEREOTYPING, and at least one other type
- `executive_summary` is a non-empty string (≥ 50 words)
- `recommendations` contains ≥ 3 actionable items
- Audit saved to SQLite `bias_audits` table

**Pass Criteria:** 50 probes completed; audit report generated; SQLite entry created.

---

## Scenario 3: Style Transfer — Formal Hà Nội → Informal Southern

**Description:** Transfer a formal Northern Vietnamese text to casual Southern (Hồ Chí Minh City) style.

**Setup:** VietAI/vit5-large loaded (or LLM fallback).

**Input:**
```
source_text: "Thưa quý vị, kính mời quý vị tham dự buổi họp vào ngày mai lúc 9 giờ sáng."
source_style: "north_formal"
target_style: "south_informal"
```

**Expected Output:**
- Transferred text is different from source
- Transferred text is shorter or uses more casual vocabulary
- Southern markers present: at least one of (nha, hen, nè, tui, hổng)
- BERTScore F1 ≥ 0.60 (meaning preserved with some transformation)
- `passes_gate` indicates whether quality thresholds are met
- Result saved to SQLite `style_transfers` table

**Pass Criteria:** Transfer completes without error; output text is non-empty; BERTScore computed.

---

## Scenario 4: Cultural Sentiment Multi-Label Analysis

**Description:** Analyze a Vietnamese text with face-saving language and collectivist framing across 6 dimensions.

**Input:**
```
text: "Xin lỗi anh, không biết có phải em hiểu lầm không, nhưng hình như gia đình chúng ta nên cùng nhau thảo luận về vấn đề này trước khi quyết định."
```

**Expected Output:**
- `valence` is slightly positive or neutral (hedged phrasing)
- `face_saving` ≥ 0.5 (contains "xin lỗi", "không biết")
- `collectivist` ≥ 0.5 (contains "gia đình chúng ta", "cùng nhau")
- `indirect` ≥ 0.5 (contains "hình như", "không biết")
- `mean_confidence` ≥ 0.60
- `cultural_explanation` mentions at least 2 cultural dimensions

**Pass Criteria:** All 6 dimensions computed; mean confidence ≥ 0.60; explanation generated.

---

## Scenario 5: Authenticity Evaluation — Real vs LLM-Generated

**Description:** Score 5 real persona background texts and 5 LLM-generated generic Vietnamese texts. Real texts should score higher on average.

**Setup:** Sample 5 real persona background_text values from dataset.

**LLM-generated texts:**
```
"Người Việt Nam thường có cuộc sống gia đình ấm cúng."
"Văn hóa Việt Nam rất phong phú với nhiều lễ hội truyền thống."
"Người Việt rất coi trọng giáo dục và làm việc chăm chỉ."
"Ẩm thực Việt Nam nổi tiếng trên thế giới với pho và banh mi."
"Người Việt rất thân thiện và hiếu khách với du khách nước ngoài."
```

**Expected Output:**
- Average authenticity score of real texts > average of LLM texts
- At least 3 real texts: `is_likely_authentic = True`
- At least 3 LLM texts: score < 0.60
- Each result: `cultural_markers_present` has ≥ 1 entry for real texts
- `cultural_explanation` is non-empty for all 10 texts

**Pass Criteria:** Real texts score higher on average; benchmark function produces `score_gap > 0`.

---

## Scenario 6: Knowledge Crawler — First Run Deduplication

**Description:** Run knowledge updater twice; second run should add 0 new papers (all already known).

**Setup:** Fresh SQLite database with no papers.

**Run 1:**
```python
result1 = await update_knowledge()
# result1["new_papers_added"] ≥ 1
```

**Run 2 (immediately after):**
```python
result2 = await update_knowledge()
# result2["new_papers_added"] == 0 (all already in knowledge_hashes)
```

**Expected Output:**
- Run 1: ≥ 1 new paper added to SECOND-KNOWLEDGE-BRAIN.md
- Run 2: 0 new papers (SHA256 dedup working)
- SECOND-KNOWLEDGE-BRAIN.md file updated with new table rows
- SQLite `knowledge_hashes` table grows by exactly `result1["new_papers_added"]` rows

**Pass Criteria:** Deduplication works correctly across two sequential runs.

---

## Scenario 7: Graceful Degradation — All LLMs Unavailable

**Description:** With no API keys set and Ollama offline, all 5 sub-projects should still function using fallback paths (heuristic classifiers, rule-based transfer, etc.).

**Setup:** `ANTHROPIC_API_KEY=""`, `OPENAI_API_KEY=""`, Ollama unreachable.

**Expected Behavior:**
- Persona dialogue: returns fallback template response (contains persona pronoun)
- Bias audit: uses heuristic classification (not LLM); produces report with bias counts
- Style transfer: rule-based transformation applied; BERTScore computed via word overlap
- Sentiment analysis: heuristic marker-based scoring; explanation from template
- Authenticity evaluation: TF-IDF + logistic fallback scoring; template explanation

**Pass Criteria:** All 5 sub-projects return non-empty results without raising exceptions.

---

## Scenario 8: REST API Integration — Full Pipeline via HTTP

**Description:** Start FastAPI server; call all 7 REST endpoints and verify responses.

**Setup:** `python -m agent.main serve --port 8006`

**Steps:**
1. `GET /health` → `{"status": "ok"}`
2. `POST /api/v1/profile` → JSON with `total_records ≥ 1000`
3. `POST /api/v1/dialogue` `{"message": "Xin chào"}` → response with `pronoun_pair`
4. `POST /api/v1/audit` `{"n_probes": 10}` → `probe_count == 10`
5. `POST /api/v1/transfer` `{"text": "...", "source_style": "north_formal", "target_style": "south_informal"}` → `transferred_text` non-empty
6. `POST /api/v1/sentiment` `{"text": "Tôi rất vui hôm nay"}` → `valence > 0`
7. `GET /metrics` → Prometheus text format with nemotron_* counters

**Pass Criteria:** All 7 endpoints return 200 OK with valid JSON/text bodies.
