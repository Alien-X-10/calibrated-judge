from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict


class BackendError(Exception):
    """Base error raised when an LLM judge backend fails or returns malformed output."""


class RateLimitExhaustedError(BackendError):
    """Raised when retry attempts are exhausted after HTTP 429 rate limiting."""


class DailyQuotaExceededError(BackendError):
    """Raised when the configured daily request cap (RPD) is reached."""


class RawLLMResponse(BaseModel):
    """Unparsed JSON text and usage metadata returned by an LLM backend."""

    model_config = ConfigDict(frozen=True)

    raw_text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    backend_id: str
    model_name: str


@runtime_checkable
class JudgeBackend(Protocol):
    """Protocol implemented by all async JSON-generating LLM judge backends."""

    backend_id: str
    model_name: str

    async def generate_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        json_schema: dict[str, Any],
        temperature: float = 0.0,
    ) -> RawLLMResponse: ...

    async def aclose(self) -> None: ...
