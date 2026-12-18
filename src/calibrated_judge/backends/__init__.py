from __future__ import annotations

from typing import Any

from calibrated_judge.backends.base import (
    BackendError,
    DailyQuotaExceededError,
    JudgeBackend,
    RateLimitExhaustedError,
    RawLLMResponse,
)
from calibrated_judge.backends.gemini import GeminiBackend
from calibrated_judge.backends.groq import GroqBackend
from calibrated_judge.backends.ollama import LlamaServerBackend, OllamaBackend
from calibrated_judge.backends.openai_compat import JsonMode, OpenAICompatBackend
from calibrated_judge.backends.pacing import RateLimiter, request_with_retries

_BACKEND_REGISTRY: dict[str, type[Any]] = {
    "gemini": GeminiBackend,
    "gemini-flash": GeminiBackend,
    "groq": GroqBackend,
    "ollama": OllamaBackend,
    "llama-server": LlamaServerBackend,
}


def load_backend(name: str, **kwargs: Any) -> JudgeBackend:
    """Instantiate a configured ``JudgeBackend`` by registry name or alias."""
    key = name.strip().lower()
    backend_cls = _BACKEND_REGISTRY.get(key)
    if backend_cls is None:
        supported = ", ".join(sorted(_BACKEND_REGISTRY))
        raise ValueError(f"Unknown backend '{name}'. Supported backends: {supported}.")
    return backend_cls(**kwargs)


__all__ = [
    "BackendError",
    "DailyQuotaExceededError",
    "GeminiBackend",
    "GroqBackend",
    "JsonMode",
    "JudgeBackend",
    "LlamaServerBackend",
    "OllamaBackend",
    "OpenAICompatBackend",
    "RateLimitExhaustedError",
    "RateLimiter",
    "RawLLMResponse",
    "load_backend",
    "request_with_retries",
]
