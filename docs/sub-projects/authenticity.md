# Authenticity evaluator (Sub-project 5)

Scores how *culturally authentic* a piece of Vietnamese text is —
specifically, how likely it was written by a native Vietnamese
speaker vs synthesized by an LLM.

## Discriminator

The evaluator trains a binary PhoBERT classifier on:

- **Real texts**: persona `background_text` from the dataset (label 1).
- **Synthetic texts**: rule-templated "Vietnamese culture is..."
  boilerplate (label 0).

At inference, the softmax probability of class 1 is the authenticity
score (0–1). Confidence is `max(p_real, p_synthetic)`.

### Fallback

If PhoBERT cannot be loaded (no torch, no model cache), the evaluator
falls back to a TF-IDF + logistic regression classifier trained on
the same labels.

## Cultural markers

Alongside the score, the evaluator reports which positive and
negative markers fired:

| Positive markers                              | Negative markers |
|-----------------------------------------------|------------------|
| `à`, `ơi`, `nhé`, `nha`, `hen`, `nè`, `chứ`, `thôi` | `I`, `me`, `my`, `thank you` |
| `ạ`, `dạ`, `vâng`, `thưa`                     | `please`, `sorry` |
| `gia đình`, `bà con`, `anh em`                |                   |
| `tôi`, `mình`, `em`, `anh`, `chị`, `cô`, `chú`|                   |

Plus a list of generic patterns that *lower* the score
(`như một người Việt Nam`, `theo văn hóa Việt Nam`, ...).

## Quality gate

| Check                          | Threshold |
|--------------------------------|-----------|
| Discriminator AUC (test split) | ≥ 0.75    |
| Cultural markers cited         | ≥ 3       |
| Confidence                     | ≥ 0.60    |

## Example

```python
import asyncio
from agent.orchestrator import NemotronOrchestrator

async def main():
    orc = NemotronOrchestrator(enable_scheduler=False)
    await orc.train_authenticity_model(n_real=500, n_generated=500)
    result = await orc.run_authenticity(
        "Ơi anh ơi, dạ em xin lỗi vì đã làm phiền anh nha."
    )
    print(result["authenticity_score"], result["cultural_markers_present"])

asyncio.run(main())
```

## Benchmarking

```python
report = orc._get_auth_eval().benchmark_llm(real_texts, llm_texts)
# {"real_text_mean_score": 0.78, "llm_text_mean_score": 0.42,
#  "score_gap": 0.36, "discriminator_auc": 0.81, "passes_gate": True}
```
