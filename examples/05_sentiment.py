"""Example 5: Cultural sentiment analysis.

Scores a Vietnamese text across six cultural dimensions and prints
the explanation.
"""

from __future__ import annotations

import asyncio

from agent.orchestrator import NemotronOrchestrator


async def main() -> None:
    orc = NemotronOrchestrator(enable_scheduler=False)

    text = (
        "Xin lỗi anh, không biết có phải em hiểu lầm không, "
        "nhưng hình như gia đình chúng ta nên cùng nhau thảo luận "
        "về vấn đề này trước khi quyết định."
    )
    result = await orc.run_sentiment(text)

    print(f"Text          : {text}")
    print(f"Valence       : {result['valence']:+.3f}")
    print(f"Arousal       : {result['arousal']:+.3f}")
    print(f"Face-saving   : {result['face_saving']:.3f}")
    print(f"Collectivist  : {result['collectivist']:.3f}")
    print(f"Indirect      : {result['indirect']:.3f}")
    print(f"Explicit      : {result['explicit']:.3f}")
    print(f"Mean conf     : {result['mean_confidence']:.3f}")
    print(f"\nExplanation:\n{result['cultural_explanation']}")


if __name__ == "__main__":
    asyncio.run(main())
