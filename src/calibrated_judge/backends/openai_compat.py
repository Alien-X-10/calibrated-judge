from __future__ import annotations

import time
from typing import Any, Literal

import httpx

from calibrated_judge.backends.base import BackendError, RawLLMResponse
from calibrated_judge.backends.pacing import RateLimiter, request_with_retries

JsonMode = Literal["json_schema_strict", "json_schema", "json_object"]


def _build_response_format(json_mode: JsonMode, json_schema: dict[str, Any]) -> dict[str, Any]:
    if json_mode == "json_schema_strict":
        return {
            "type": "json_schema",
            "json_schema": {
                "name": "judge_verdict",
                "strict": True,
                "schema": json_schema,
            },
        }
    if json_mode == "json_schema":
        return {
            "type": "json_schema",
            "json_schema": {
                "name": "judge_verdict",
                "strict": False,
                "schema": json_schema,
            },
        }
    if json_mode == "json_object":
        return {"type": "json_object"}
    raise ValueError(f"Unsupported json_mode: {json_mode!r}.")


class OpenAICompatBackend:
    """Async OpenAI-compatible ``/chat/completions`` backend over pure ``httpx``."""

    def __init__(
        self,
        *,
        base_url: str,
        model_name: str,
        backend_id: str,
        api_key: str | None = None,
        json_mode: JsonMode = "json_schema",
        rpm: int | None = None,
        rpd: int | None = None,
        timeout: float = 120.0,
        max_retries: int = 4,
        client: httpx.AsyncClient | None = None,
        rate_limiter: RateLimiter | None = None,
    ) -> None:
        if json_mode not in ("json_schema_strict", "json_schema", "json_object"):
            raise ValueError(f"Unsupported json_mode: {json_mode!r}.")

        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.backend_id = backend_id
        self._api_key = api_key.strip() if api_key is not None and api_key.strip() else None
        self.json_mode: JsonMode = json_mode
        self.timeout = timeout
        self.max_retries = max_retries
        self._owns_client = client is None
        self._client = client if client is not None else httpx.AsyncClient(timeout=timeout)
        if rate_limiter is not None:
            self.rate_limiter: RateLimiter | None = rate_limiter
        elif rpm is not None or rpd is not None:
            self.rate_limiter = RateLimiter(rpm=rpm, rpd=rpd)
        else:
            self.rate_limiter = None

    async def generate_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        json_schema: dict[str, Any],
        temperature: float = 0.0,
    ) -> RawLLMResponse:
        """Send a chat completion request configured for JSON output."""
        url = f"{self.base_url}/chat/completions"
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self._api_key is not None:
            headers["Authorization"] = f"Bearer {self._api_key}"

        payload: dict[str, Any] = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "response_format": _build_response_format(self.json_mode, json_schema),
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
            raise BackendError(
                f"{self.backend_id} returned invalid JSON response: {exc}"
            ) from exc

        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise BackendError(f"{self.backend_id} returned no choices: {data!r}")

        message = choices[0].get("message")
        if not isinstance(message, dict) or not isinstance(message.get("content"), str):
            raise BackendError(
                f"{self.backend_id} choice lacks string message content: {choices[0]!r}"
            )

        usage = data.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)

        return RawLLMResponse(
            raw_text=message["content"],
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
