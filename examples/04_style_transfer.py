"""Example 4: Vietnamese style transfer.

Transfers a formal Northern Vietnamese text to casual Southern style
and prints BLEU, BERTScore, and the gate verdict.
"""

from __future__ import annotations

import asyncio

from agent.orchestrator import NemotronOrchestrator


async def main() -> None:
    orc = NemotronOrchestrator(enable_scheduler=False)

    source_text = "Thưa quý vị, kính mời quý vị tham dự buổi họp vào ngày mai lúc 9 giờ sáng."
    result = await orc.run_style_transfer(
        text=source_text,
        source_style="north_formal",
        target_style="south_informal",
    )

    print(f"Original    : {result['source_text']}")
    print(f"Transferred : {result['transferred_text']}")
    print(f"BLEU        : {result['bleu_score']:.3f}")
    print(f"BERTScore   : {result['bert_score_f1']:.3f}")
    print(f"Style acc   : {result['style_accuracy']:.1f}/5.0")
    print(f"Meaning     : {result['meaning_preservation']:.1f}/5.0")
    print(f"Markers     : {result['markers_found']}")
    print(f"Gate        : {'PASS' if result['passes_gate'] else 'FAIL'}")


if __name__ == "__main__":
    asyncio.run(main())
