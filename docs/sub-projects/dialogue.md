# Persona-adaptive dialogue (Sub-project 1)

Matches an incoming Vietnamese message to the closest persona in the
dataset, then asks the LLM to respond in that persona's register.

## Pipeline

1. Load 5 000 personas from `nvidia/Nemotron-Personas-Vietnam`.
2. Encode each persona's `background_text` with the
   `sentence-transformers/paraphrase-multilingual-mpnet-base-v2`
   model (PhoBERT-based fallback: hash-bucket 128-d embeddings).
3. Build a FAISS `IndexFlatIP` over L2-normalized embeddings.
4. At query time, encode the user message with the same model and
   run a top-k search (k defaults to 3).
5. Pick the best persona (or use an explicit `persona_id`).
6. Build a pronoun-aware system prompt using the persona's
   `pronoun_pair` and `style_label`.
7. Stream a response from Claude (or OpenAI / Ollama).
8. Verify the response uses the requested first-person pronoun.
9. Persist the result to the `experiments` SQLite table.

## Quality gate

| Check                              | Threshold |
|------------------------------------|-----------|
| Cosine similarity to persona       | ≥ 0.60    |
| Pronoun check (response vs persona)| passes    |

## Pronoun register

The dataset does not contain explicit pronouns, so
`DatasetProfiler._assign_pronoun_pair` derives them from age +
education level:

| Age      | Education ≥ ĐH        | Education < ĐH      |
|----------|-----------------------|---------------------|
| ≥ 65     | (`cụ`, `con`)         | (`cụ`, `con`)       |
| 50–64    | (`ông/bà`, `con/tôi`) | (`ông/bà`, `con/tôi`)|
| 30–49    | (`anh/chị`, `tôi`)    | (`anh/chị`, `mình`) |
| 18–29    | (`bạn`, `tôi`)        | (`bạn/cậu`, `mình/tớ`)|

## Example

```python
import asyncio
from agent.orchestrator import NemotronOrchestrator

async def main():
    orc = NemotronOrchestrator(enable_scheduler=False)
    result = await orc.run_dialogue(
        "Anh ơi, cuộc sống ở Hà Nội với Sài Gòn khác nhau thế nào?"
    )
    print(result["response"])

asyncio.run(main())
```

## Tuning

| Knob                            | Where                                       |
|---------------------------------|---------------------------------------------|
| Embedding model                 | `persona_dialogue.phobert_model` in YAML    |
| Top-k                           | `persona_dialogue.top_k_personas`            |
| Similarity threshold            | `persona_dialogue.min_similarity_threshold`  |
| Max response tokens             | `persona_dialogue.max_response_tokens`       |
| Pronoun check toggle            | `persona_dialogue.pronoun_check_enabled`     |
