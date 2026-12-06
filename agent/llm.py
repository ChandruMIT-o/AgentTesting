"""Pluggable LLM client abstraction (LiteLLM for production, ScriptedLLMClient for tests)."""

from __future__ import annotations

from dataclasses import dataclass
import re
import time
from typing import Any, Protocol, Sequence

RETRY_DELAY_RE = re.compile(r"(?:retry in|\"retryDelay\":\s*\")\s*([0-9]+(?:\.[0-9]+)?)s", re.IGNORECASE)


def parse_retry_delay_seconds(error_text: str, default_seconds: float) -> float:
    """Extract provider-suggested retry delay (e.g. Gemini 'retry in 23.2s' or retryDelay: '23s')."""
    match = RETRY_DELAY_RE.search(error_text)
    if not match:
        return default_seconds
    return min(float(match.group(1)) + 2.0, 120.0)


@dataclass
class LLMResponse:
    content: str
    cost_usd: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0


class LLMClient(Protocol):
    def complete(self, messages: list[dict[str, str]]) -> LLMResponse:
        ...


class LiteLLMClient:
    """Thin wrapper around litellm.completion with cost and token extraction."""

    def __init__(
        self,
        model: str,
        temperature: float = 0.0,
        max_retries: int = 5,
    ) -> None:
        self.model = model
        self.temperature = temperature
        self.max_retries = max_retries

    def complete(self, messages: list[dict[str, str]]) -> LLMResponse:
        try:
            from litellm import completion  # type: ignore[import-not-found]
            from litellm.exceptions import RateLimitError, ServiceUnavailableError  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "litellm is required to call live models. Install it with: pip install -r requirements.txt"
            ) from exc

        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
        }
        # Gemini 3+ deprecates explicit temperature; only pass it for other models.
        if not any(tag in self.model.lower() for tag in ("gemini-3", "gemini-4")):
            kwargs["temperature"] = self.temperature

        resp: Any = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = completion(**kwargs)
                break
            except (RateLimitError, ServiceUnavailableError) as exc:
                if attempt >= self.max_retries:
                    raise
                backoff = min(15.0 * (2**attempt), 90.0)
                delay = parse_retry_delay_seconds(str(exc), default_seconds=backoff)
                print(
                    f"[LLM Retry {attempt + 1}/{self.max_retries}] Rate-limited/transient error; "
                    f"sleeping {delay:.1f}s before retrying...",
                    flush=True,
                )
                time.sleep(delay)
        content = resp.choices[0].message.content or ""

        cost = 0.0
        hidden = getattr(resp, "_hidden_params", None)
        if isinstance(hidden, dict):
            raw_cost = hidden.get("response_cost")
            if isinstance(raw_cost, (int, float)):
                cost = float(raw_cost)

        usage = getattr(resp, "usage", None)
        prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
        completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)

        return LLMResponse(
            content=content,
            cost_usd=cost,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )


class ScriptedLLMClient:
    """Deterministic LLM double for local testing and CI verification of the agent harness."""

    def __init__(
        self,
        responses: Sequence[str],
        cost_per_call: float = 0.0,
    ) -> None:
        self._responses = list(responses)
        self._cost_per_call = cost_per_call
        self._index = 0
        self.recorded_messages: list[list[dict[str, str]]] = []

    def complete(self, messages: list[dict[str, str]]) -> LLMResponse:
        self.recorded_messages.append([dict(m) for m in messages])
        if self._index >= len(self._responses):
            raise RuntimeError(
                f"ScriptedLLMClient ran out of scripted responses after {self._index} calls."
            )
        content = self._responses[self._index]
        self._index += 1
        return LLMResponse(content=content, cost_usd=self._cost_per_call)
