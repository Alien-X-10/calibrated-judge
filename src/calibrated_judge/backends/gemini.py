from __future__ import annotations

import os
import time
from typing import Any, Literal

import httpx

from calibrated_judge.backends.base import BackendError, RawLLMResponse
from calibrated_judge.backends.pacing import RateLimiter, request_with_retries

_GEMINI_ENDPOINT_TEMPLATE = (
    "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
)


class GeminiBackend:
    """Async Gemini REST backend using pure ``httpx`` and ``x-goog-api-key`` header."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model_name: str = "gemini-3.6-flash",
        backend_id: str = "gemini",
        rpm: int | None = 10,
        rpd: int | None = 250,
        thinking_level: Literal["LOW", "MEDIUM", "HIGH"] | None = "LOW",
        timeout: float = 60.0,
        max_retries: int = 4,
        client: httpx.AsyncClient | None = None,
        rate_limiter: RateLimiter | None = None,
    ) -> None:
        resolved_key = api_key if api_key is not None else os.environ.get("GEMINI_API_KEY")
        if not resolved_key or not resolved_key.strip():
            raise ValueError(
                "Gemini API key is required. Pass 'api_key' or set GEMINI_API_KEY."
            )

        self._api_key = resolved_key.strip()
        self.model_name = model_name
        self.backend_id = backend_id
        self.thinking_level = thinking_level
        self.timeout = timeout
        self.max_retries = max_retries
        self._owns_client = client is None
        self._client = client if client is not None else httpx.AsyncClient(timeout=timeout)
        self.rate_limiter = (
            rate_limiter
            if rate_limiter is not None
            else RateLimiter(rpm=rpm, rpd=rpd)
        )

    async def generate_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        json_schema: dict[str, Any],
        temperature: float = 0.0,
    ) -> RawLLMResponse:
        """Send a structured JSON generation request to Gemini generateContent."""
        url = _GEMINI_ENDPOINT_TEMPLATE.format(model=self.model_name)
        generation_config: dict[str, Any] = {
            "temperature": temperature,
            "responseMimeType": "application/json",
            "responseJsonSchema": json_schema,
        }
        if self.thinking_level is not None:
            generation_config["thinkingConfig"] = {"thinkingLevel": self.thinking_level}

        payload: dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": generation_config,
        }
        headers = {
            "x-goog-api-key": self._api_key,
            "Content-Type": "application/json",
        }

        t0 = time.perf_counter()
        response = await request_with_retries(
            self._client,
            url,
            rate_limiter=self.rate_limiter,
            max_retries=self.max_retries,
            headers=headers,
            json=payload,
            timeout=self.timeout,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0

        try:
            data = response.json()
        except ValueError as exc:
            raise BackendError(f"Gemini returned invalid JSON response: {exc}") from exc

        candidates = data.get("candidates")
        if not isinstance(candidates, list) or not candidates:
            raise BackendError(f"Gemini returned no candidates: {data!r}")

        parts = candidates[0].get("content", {}).get("parts")
        if not isinstance(parts, list) or not parts:
            raise BackendError(f"Gemini candidate has no content parts: {candidates[0]!r}")

        raw_text: str | None = None
        for part in parts:
            if isinstance(part, dict) and not part.get("thought") and isinstance(
                part.get("text"), str
            ):
                raw_text = part["text"]
                break
        if raw_text is None and isinstance(parts[0], dict) and isinstance(
            parts[0].get("text"), str
        ):
            raw_text = parts[0]["text"]
        if raw_text is None:
            raise BackendError(f"Gemini candidate parts lack text payload: {parts!r}")

        usage = data.get("usageMetadata") or {}
        prompt_tokens = int(usage.get("promptTokenCount") or 0)
        completion_tokens = int(usage.get("candidatesTokenCount") or 0)

        return RawLLMResponse(
            raw_text=raw_text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=latency_ms,
            backend_id=self.backend_id,
            model_name=self.model_name,
        )

    async def aclose(self) -> None:
        """Close the internal HTTPX client if owned by this backend."""
        if self._owns_client:
            await self._client.aclose()
