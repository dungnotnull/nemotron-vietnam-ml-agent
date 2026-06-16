"""Example 1: Dataset profiling.

Runs the dataset profiler end-to-end and prints the persona
distribution. Works fully offline (the profiler falls back to a
deterministic synthetic generator when HuggingFace Hub is unreachable).
"""

from __future__ import annotations

import asyncio
import json

from agent.orchestrator import NemotronOrchestrator


async def main() -> None:
    orc = NemotronOrchestrator(enable_scheduler=False)
    profile = await orc.profile_dataset(max_records=1000)
    print(json.dumps(profile, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
