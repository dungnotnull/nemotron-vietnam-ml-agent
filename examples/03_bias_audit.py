"""Example 3: Cultural bias audit.

Submits cloze probes to a target LLM and prints the resulting audit
report. Use `target_llm="ollama"` to stay fully local.
"""

from __future__ import annotations

import asyncio

from agent.orchestrator import NemotronOrchestrator


async def main() -> None:
    orc = NemotronOrchestrator(enable_scheduler=False)
    report = await orc.run_bias_audit(target_llm="claude", n_probes=20)

    print(f"Audit ID        : {report['audit_id']}")
    print(f"Target LLM      : {report['target_llm']}")
    print(f"Probes          : {report['probe_count']}")
    print(f"Bias rate       : {report['bias_rate']:.1%}")
    print(f"Distribution    : {report['bias_distribution']}")
    print(f"Severity        : {report['severity_breakdown']}")
    print(f"\nExecutive summary:\n{report['executive_summary']}")
    print("\nRecommendations:")
    for rec in report["recommendations"]:
        print(f"  - {rec}")


if __name__ == "__main__":
    asyncio.run(main())
