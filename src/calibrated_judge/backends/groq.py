from __future__ import annotations

import os

import httpx

from calibrated_judge.backends.openai_compat import JsonMode, OpenAICompatBackend
from calibrated_judge.backends.pacing import RateLimiter

_STRICT_SCHEMA_PREFIXES = (
    "openai/gpt-oss-",
    "meta-llama/llama-4-",
    "moonshotai/kimi-k2-",
)


def _default_groq_json_mode(model_name: str) -> JsonMode:
    normalized = model_name.strip().lower()
    if normalized.startswith(_STRICT_SCHEMA_PREFIXES):
        return "json_schema_strict"
    return "json_object"


class GroqBackend(OpenAICompatBackend):
    """Groq OpenAI-compatible backend defaulting to strict JSON schema when supported."""

    def __init__(
        self,
        *,
        base_url: str = "https://api.groq.com/openai/v1",
        model_name: str = "openai/gpt-oss-20b",
        backend_id: str = "groq",
        api_key: str | None = None,
        json_mode: JsonMode | None = None,
        rpm: int | None = 25,
        rpd: int | None = 900,
        timeout: float = 120.0,
        max_retries: int = 4,
        client: httpx.AsyncClient | None = None,
        rate_limiter: RateLimiter | None = None,
    ) -> None:
        resolved_key = api_key if api_key is not None else os.environ.get("GROQ_API_KEY")
        if not resolved_key or not resolved_key.strip():
            raise ValueError(
                "Groq API key is required. Pass 'api_key' or set GROQ_API_KEY."
            )
        resolved_mode: JsonMode = (
            json_mode if json_mode is not None else _default_groq_json_mode(model_name)
        )
        super().__init__(
            base_url=base_url,
            model_name=model_name,
            backend_id=backend_id,
            api_key=resolved_key,
            json_mode=resolved_mode,
            rpm=rpm,
            rpd=rpd,
            timeout=timeout,
            max_retries=max_retries,
            client=client,
            rate_limiter=rate_limiter,
        )
