"""Example 7: REST API client.

Calls every endpoint on a running ``nemotron-vietnam-ml serve``
instance. Requires httpx (already a project dependency) and a live
server on localhost:8006.
"""

from __future__ import annotations

import asyncio
import json

import httpx

BASE_URL = "http://localhost:8006"


async def call(client: httpx.AsyncClient, method: str, path: str, **kwargs) -> dict:
    resp = await client.request(method, f"{BASE_URL}{path}", **kwargs)
    resp.raise_for_status()
    return resp.json()


async def main() -> None:
    async with httpx.AsyncClient(timeout=120.0) as client:
        health = await call(client, "GET", "/health")
        print("Health:", json.dumps(health, indent=2))

        profile = await call(client, "POST", "/api/v1/profile?max_records=500")
        print(f"\nDataset records: {profile['total_records']}")

        dialogue = await call(
            client,
            "POST",
            "/api/v1/dialogue",
            json={"message": "Xin chào, bạn khỏe không?"},
        )
        print(f"\nDialogue response:\n{dialogue['response']}")

        sentiment = await call(
            client,
            "POST",
            "/api/v1/sentiment",
            json={"text": "Tôi rất vui hôm nay!"},
        )
        print(f"\nSentiment valence: {sentiment['valence']:+.3f}")

        cost = await call(client, "GET", "/api/v1/cost?days=1")
        print(f"\nCost report: {json.dumps(cost, indent=2)}")


if __name__ == "__main__":
    asyncio.run(main())
