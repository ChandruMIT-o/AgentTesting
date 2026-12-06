"""Pluggable LLM client abstraction (LiteLLM for production, ScriptedLLMClient for tests)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, Sequence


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

    def __init__(self, model: str, temperature: float = 0.0) -> None:
        self.model = model
        self.temperature = temperature

    def complete(self, messages: list[dict[str, str]]) -> LLMResponse:
        try:
            from litellm import completion  # type: ignore[import-not-found]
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

        resp: Any = completion(**kwargs)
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
