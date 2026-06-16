"""Example 6: Authenticity evaluation.

Trains the discriminator on real vs synthetic Vietnamese text and
scores a new text for cultural authenticity.
"""

from __future__ import annotations

import asyncio

from agent.orchestrator import NemotronOrchestrator


async def main() -> None:
    orc = NemotronOrchestrator(enable_scheduler=False)

    print("Training discriminator (this may take a moment)...")
    train_info = await orc.train_authenticity_model(n_real=200, n_generated=200)
    print(f"Trained: {train_info}")

    text = "Ơi anh ơi, dạ em xin lỗi vì đã làm phiền anh nha."
    result = await orc.run_authenticity(text)

    print(f"\nText          : {text}")
    print(f"Score         : {result['authenticity_score']:.3f}/1.0")
    print(f"Confidence    : {result['confidence']:.3f}")
    print(f"Authentic?    : {'Yes' if result['is_likely_authentic'] else 'No'}")
    print(f"Markers (+)   : {result['cultural_markers_present']}")
    print(f"Markers (-)   : {result['cultural_markers_absent']}")
    print(f"\nExplanation:\n{result['cultural_explanation']}")


if __name__ == "__main__":
    asyncio.run(main())
