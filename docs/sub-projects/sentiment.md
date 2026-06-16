# Sentiment analyzer (Sub-project 4)

Classifies Vietnamese text across six cultural sentiment dimensions
and explains the result in cultural context.

## Dimensions

| Dimension      | Range      | Meaning                                            |
|----------------|------------|----------------------------------------------------|
| `valence`      | -1.0..1.0  | Positive vs negative affect.                       |
| `arousal`      | -1.0..1.0  | High-energy vs calm.                               |
| `face_saving`  | 0.0..1.0   | Hedged, polite, indirect to preserve face.         |
| `collectivist` | 0.0..1.0   | Group / family / community framing.                |
| `indirect`     | 0.0..1.0   | Indirect communication style.                      |
| `explicit`     | 0.0..1.0   | Direct, explicit communication (`1 - indirect`).   |

## Lexicon markers

The heuristic path counts hits on curated lists:

- **face-saving**: `xin lỗi`, `thông cảm`, `không dám`,
  `không biết có đúng không`, `tôi nghĩ`, `có lẽ`, ...
- **collectivist**: `gia đình`, `chúng ta`, `mọi người`,
  `cộng đồng`, `tập thể`, `cùng nhau`, ...
- **indirect**: `có lẽ`, `hình như`, `không chắc`, `nếu có thể`,
  `thực ra`, `ngại`, ...
- **positive / negative valence**: standard Vietnamese affect lexicon.
- **high / low arousal**: intensifiers (`rất`, `cực kỳ`, `quá`)
  vs dampeners (`bình thường`, `tạm`, `ổn thôi`).

When the PhoBERT sentiment pipeline is available, valence comes from
the model; everything else still uses the lexicon.

## Quality gate

| Check                  | Threshold |
|------------------------|-----------|
| Mean label confidence  | ≥ 0.60    |

## Example

```python
import asyncio
from agent.orchestrator import NemotronOrchestrator

async def main():
    orc = NemotronOrchestrator(enable_scheduler=False)
    r = await orc.run_sentiment(
        "Xin lỗi anh, không biết có phải em hiểu lầm không, "
        "nhưng hình như gia đình chúng ta nên cùng nhau thảo luận."
    )
    print(r["face_saving"], r["collectivist"], r["indirect"])

asyncio.run(main())
```
