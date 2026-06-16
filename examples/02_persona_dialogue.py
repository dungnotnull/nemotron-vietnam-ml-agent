"""Example 2: Persona-adaptive dialogue.

Matches a user message to the closest persona and generates a
culturally appropriate response.
"""

from __future__ import annotations

import asyncio

from agent.orchestrator import NemotronOrchestrator


async def main() -> None:
    orc = NemotronOrchestrator(enable_scheduler=False)

    message = "Anh ơi, cuộc sống ở Hà Nội với Sài Gòn khác nhau như thế nào?"
    result = await orc.run_dialogue(message)

    print(f"Matched persona : {result['matched_persona_id']}")
    print(f"Region          : {result['matched_region']}")
    print(f"Occupation      : {result['matched_occupation']}")
    print(f"Similarity      : {result['similarity_score']:.3f}")
    print(f"Pronoun pair    : {result['pronoun_pair']}")
    print(f"Pronoun check   : {'PASS' if result['pronoun_check_passed'] else 'FAIL'}")
    print(f"\nResponse:\n{result['response']}")


if __name__ == "__main__":
    asyncio.run(main())
