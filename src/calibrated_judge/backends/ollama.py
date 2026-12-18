from __future__ import annotations

import httpx

from calibrated_judge.backends.openai_compat import JsonMode, OpenAICompatBackend
from calibrated_judge.backends.pacing import RateLimiter


class OllamaBackend(OpenAICompatBackend):
    """Local Ollama OpenAI-compatible backend without API key or cloud rate limits."""

    def __init__(
        self,
        *,
        base_url: str = "http://localhost:11434/v1",
        model_name: str = "qwen2.5:3b",
        backend_id: str = "ollama",
        api_key: str | None = None,
        json_mode: JsonMode = "json_schema",
        rpm: int | None = None,
        rpd: int | None = None,
        timeout: float = 120.0,
        max_retries: int = 4,
        client: httpx.AsyncClient | None = None,
        rate_limiter: RateLimiter | None = None,
    ) -> None:
        super().__init__(
            base_url=base_url,
            model_name=model_name,
            backend_id=backend_id,
            api_key=api_key,
            json_mode=json_mode,
            rpm=rpm,
            rpd=rpd,
            timeout=timeout,
            max_retries=max_retries,
            client=client,
            rate_limiter=rate_limiter,
        )


class LlamaServerBackend(OpenAICompatBackend):
    """Local llama.cpp server OpenAI-compatible backend."""

    def __init__(
        self,
        *,
        base_url: str = "http://localhost:8080/v1",
        model_name: str = "local-gguf",
        backend_id: str = "llama-server",
        api_key: str | None = None,
        json_mode: JsonMode = "json_schema",
        rpm: int | None = None,
        rpd: int | None = None,
        timeout: float = 120.0,
        max_retries: int = 4,
        client: httpx.AsyncClient | None = None,
        rate_limiter: RateLimiter | None = None,
    ) -> None:
        super().__init__(
            base_url=base_url,
            model_name=model_name,
            backend_id=backend_id,
            api_key=api_key,
            json_mode=json_mode,
            rpm=rpm,
            rpd=rpd,
            timeout=timeout,
            max_retries=max_retries,
            client=client,
            rate_limiter=rate_limiter,
        )
