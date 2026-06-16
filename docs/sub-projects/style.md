# Style transfer (Sub-project 3)

Rewrites Vietnamese text between six style buckets using
`VietAI/vit5-large` as the seq2seq generator.

## Supported styles

```
north_formal      north_informal
central_formal    central_informal
south_formal      south_informal
```

`north_*` covers Hanoi register, `central_*` Hue and central Vietnam,
`south_*` Ho Chi Minh City and the Mekong. The `_formal`/`_informal`
suffix maps roughly to `Đại học`+ vs below.

## Pipeline

1. Validate source and target style labels.
2. Tokenize the source text with the ViT5 tokenizer.
3. Generate via beam search (`num_beams=4`, `max_new_tokens=256`).
4. Compute BLEU against the source (sacrebleu) and BERTScore F1
   (multilingual-mpnet).
5. Ask the LLM for a 1–5 style-accuracy + meaning-preservation rating.
6. Apply the quality gate.

## Quality gate

| Check                  | Threshold |
|------------------------|-----------|
| BERTScore F1           | ≥ 0.75    |
| LLM style accuracy     | ≥ 3.5/5.0 |

## Fallbacks

If ViT5 cannot be loaded, the engine falls through to the LLM client
(Claude/OpenAI/Ollama) with a templated prompt. If the LLM is also
unavailable, a rule-based rewriter performs pronoun + particle
substitution (e.g. `tôi → tui`, `không → hổng`, append `nha`).

## Example

```python
import asyncio
from agent.orchestrator import NemotronOrchestrator

async def main():
    orc = NemotronOrchestrator(enable_scheduler=False)
    result = await orc.run_style_transfer(
        text="Thưa quý vị, kính mời quý vị tham dự buổi họp vào ngày mai.",
        source_style="north_formal",
        target_style="south_informal",
    )
    print(result["transferred_text"], result["bert_score_f1"])

asyncio.run(main())
```
