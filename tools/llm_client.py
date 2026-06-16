"""
Unified LLM client: Claude (primary) -> OpenAI (fallback) -> Ollama (offline).

Provides :meth:`LLMClient.complete`, :meth:`LLMClient.complete_async`,
and :meth:`LLMClient.stream` with exponential backoff retry and
per-call cost tracking logged to the persistent memory manager.
"""

from __future__ import annotations

import os
import time
from collections.abc import Generator
from typing import Any

from agent.logging import get_logger

log = get_logger(__name__)

COST_PER_1K: dict[str, dict[str, float]] = {
    "claude-opus-4-7": {"input": 0.015, "output": 0.075},
    "claude-opus-4-6": {"input": 0.015, "output": 0.075},
    "claude-sonnet-4-6": {"input": 0.003, "output": 0.015},
    "claude-haiku-4-5": {"input": 0.00025, "output": 0.00125},
    "gpt-4o": {"input": 0.005, "output": 0.015},
    "gpt-4o-mini": {"input": 0.00015, "output": 0.0006},
    "llama3": {"input": 0.0, "output": 0.0},
    "llama3.1": {"input": 0.0, "output": 0.0},
    "mistral": {"input": 0.0, "output": 0.0},
}

PROVIDER_PRIORITY = ["claude", "openai", "ollama"]
MAX_RETRIES = 3


class LLMResult:
    def __init__(
        self,
        text: str,
        model: str,
        provider: str,
        input_tokens: int,
        output_tokens: int,
        cost_usd: float,
    ):
        self.text = text
        self.model = model
        self.provider = provider
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens
        self.cost_usd = cost_usd

    def get(self, key: str, default=None):
        return getattr(self, key, default)


class LLMClient:
    def __init__(self, memory=None):
        self._memory = memory
        self._privacy_mode = os.getenv("PRIVACY_MODE", "").lower() in ("1", "true", "yes")
        self._claude_key = os.getenv("ANTHROPIC_API_KEY", "")
        self._openai_key = os.getenv("OPENAI_API_KEY", "")
        self._ollama_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        self._claude_model = os.getenv("CLAUDE_MODEL", "claude-sonnet-4-6")
        self._openai_model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        self._ollama_model = os.getenv("OLLAMA_MODEL", "llama3")

    def _build_chain(self, provider_override: str | None = None) -> list[str]:
        if self._privacy_mode:
            return ["ollama"]
        if provider_override:
            rest = [p for p in PROVIDER_PRIORITY if p != provider_override]
            return [provider_override, *rest]
        return list(PROVIDER_PRIORITY)

    def complete(
        self,
        prompt: str,
        task: str = "",
        max_tokens: int = 512,
        provider_override: str | None = None,
        system: str | None = None,
    ) -> dict:
        chain = self._build_chain(provider_override)
        last_exc: Exception | None = None

        for provider in chain:
            for attempt in range(MAX_RETRIES):
                try:
                    result = self._call_provider(provider, prompt, max_tokens, system)
                    self._log_cost(result, task)
                    log.debug(
                        "LLM complete provider=%s model=%s cost=$%.6f task=%s",
                        result.provider,
                        result.model,
                        result.cost_usd,
                        task or "-",
                    )
                    return {
                        "text": result.text,
                        "model": result.model,
                        "provider": result.provider,
                        "cost_usd": result.cost_usd,
                        "input_tokens": result.input_tokens,
                        "output_tokens": result.output_tokens,
                    }
                except Exception as exc:
                    last_exc = exc
                    log.debug(
                        "LLM provider %s failed (attempt %d/%d): %s",
                        provider,
                        attempt + 1,
                        MAX_RETRIES,
                        exc,
                    )
                    if attempt < MAX_RETRIES - 1:
                        time.sleep(2**attempt)

        log.warning("All LLM providers failed for task=%s: %s", task or "-", last_exc)
        return {
            "text": "",
            "model": "unavailable",
            "provider": "none",
            "cost_usd": 0.0,
            "error": str(last_exc) if last_exc else "no provider available",
        }

    def complete_sync(self, prompt: str, **kwargs) -> dict:
        return self.complete(prompt, **kwargs)

    def stream(
        self, prompt: str, task: str = "", max_tokens: int = 512
    ) -> Generator[str, None, None]:
        chain = self._build_chain()
        for provider in chain:
            try:
                yield from self._stream_provider(provider, prompt, max_tokens)
                return
            except Exception:
                continue
        yield ""

    def _call_provider(
        self,
        provider: str,
        prompt: str,
        max_tokens: int,
        system: str | None,
    ) -> LLMResult:
        if provider == "claude":
            return self._call_claude(prompt, max_tokens, system)
        if provider == "openai":
            return self._call_openai(prompt, max_tokens, system)
        return self._call_ollama(prompt, max_tokens)

    def _call_claude(self, prompt: str, max_tokens: int, system: str | None) -> LLMResult:
        import anthropic

        client = anthropic.Anthropic(api_key=self._claude_key)
        msgs = [{"role": "user", "content": prompt}]
        kwargs: dict[str, Any] = {
            "model": self._claude_model,
            "max_tokens": max_tokens,
            "messages": msgs,
        }
        if system:
            kwargs["system"] = system

        resp = client.messages.create(**kwargs)
        text = resp.content[0].text if resp.content else ""
        in_tok = resp.usage.input_tokens
        out_tok = resp.usage.output_tokens
        cost = self._calc_cost(self._claude_model, in_tok, out_tok)
        return LLMResult(text, self._claude_model, "claude", in_tok, out_tok, cost)

    def _call_openai(self, prompt: str, max_tokens: int, system: str | None) -> LLMResult:
        from openai import OpenAI

        client = OpenAI(api_key=self._openai_key)
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        resp = client.chat.completions.create(
            model=self._openai_model,
            messages=messages,
            max_tokens=max_tokens,
        )
        text = resp.choices[0].message.content or ""
        in_tok = resp.usage.prompt_tokens
        out_tok = resp.usage.completion_tokens
        cost = self._calc_cost(self._openai_model, in_tok, out_tok)
        return LLMResult(text, self._openai_model, "openai", in_tok, out_tok, cost)

    def _call_ollama(self, prompt: str, max_tokens: int) -> LLMResult:
        import json
        import urllib.request

        payload = json.dumps(
            {
                "model": self._ollama_model,
                "prompt": prompt,
                "stream": False,
                "options": {"num_predict": max_tokens},
            }
        ).encode()
        req = urllib.request.Request(
            f"{self._ollama_url}/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read())
        text = data.get("response", "")
        return LLMResult(text, self._ollama_model, "ollama", 0, 0, 0.0)

    def _stream_provider(
        self, provider: str, prompt: str, max_tokens: int
    ) -> Generator[str, None, None]:
        if provider == "claude":
            yield from self._stream_claude(prompt, max_tokens)
        elif provider == "openai":
            yield from self._stream_openai(prompt, max_tokens)
        else:
            result = self._call_ollama(prompt, max_tokens)
            yield result.text

    def _stream_claude(self, prompt: str, max_tokens: int) -> Generator[str, None, None]:
        import anthropic

        client = anthropic.Anthropic(api_key=self._claude_key)
        with client.messages.stream(
            model=self._claude_model,
            max_tokens=max_tokens,
            messages=[{"role": "user", "content": prompt}],
        ) as stream:
            yield from stream.text_stream

    def _stream_openai(self, prompt: str, max_tokens: int) -> Generator[str, None, None]:
        from openai import OpenAI

        client = OpenAI(api_key=self._openai_key)
        stream = client.chat.completions.create(
            model=self._openai_model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            stream=True,
        )
        for chunk in stream:
            delta = chunk.choices[0].delta.content
            if delta:
                yield delta

    @staticmethod
    def _calc_cost(model: str, in_tok: int, out_tok: int) -> float:
        rates = COST_PER_1K.get(model, {"input": 0.003, "output": 0.015})
        return (in_tok / 1000) * rates["input"] + (out_tok / 1000) * rates["output"]

    def _log_cost(self, result: LLMResult, task: str) -> None:
        if self._memory:
            try:
                self._memory.log_llm_cost(
                    provider=result.provider,
                    model=result.model,
                    input_tokens=result.input_tokens,
                    output_tokens=result.output_tokens,
                    cost_usd=result.cost_usd,
                    task=task,
                )
            except Exception as exc:
                log.debug("Failed to persist LLM cost ledger entry: %s", exc)


# ── Convenience module-level helpers ────────────────────────────────────────

_default_client: LLMClient | None = None


def get_default_client() -> LLMClient:
    """Return a process-wide default :class:`LLMClient` (lazily created)."""
    global _default_client
    if _default_client is None:
        _default_client = LLMClient()
    return _default_client
