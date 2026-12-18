from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from calibrated_judge.backends import (
    GeminiBackend,
    GroqBackend,
    JudgeBackend,
    LlamaServerBackend,
    OllamaBackend,
    OpenAICompatBackend,
    load_backend,
)

SAMPLE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"verdict": {"type": "string"}},
    "required": ["verdict"],
}


class TestGeminiBackend:
    async def test_gemini_payload_headers_and_response_parsing(self) -> None:
        captured: dict[str, Any] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured["url"] = str(request.url)
            captured["headers"] = dict(request.headers)
            captured["body"] = json.loads(request.content.decode("utf-8"))
            return httpx.Response(
                200,
                json={
                    "candidates": [
                        {
                            "content": {
                                "parts": [{"text": '{"verdict": "PASS"}'}],
                            }
                        }
                    ],
                    "usageMetadata": {
                        "promptTokenCount": 142,
                        "candidatesTokenCount": 19,
                    },
                },
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            backend = GeminiBackend(api_key="gem-secret-key", client=client)
            assert isinstance(backend, JudgeBackend)

            resp = await backend.generate_json(
                system_prompt="You are a strict judge.",
                user_prompt="Evaluate trace 1.",
                json_schema=SAMPLE_SCHEMA,
                temperature=0.0,
            )

        assert (
            captured["url"]
            == "https://generativelanguage.googleapis.com/v1beta/models/"
            "gemini-3.6-flash:generateContent"
        )
        assert "key=" not in captured["url"]
        assert captured["headers"]["x-goog-api-key"] == "gem-secret-key"

        body = captured["body"]
        assert body["systemInstruction"] == {"parts": [{"text": "You are a strict judge."}]}
        assert body["contents"] == [{"role": "user", "parts": [{"text": "Evaluate trace 1."}]}]
        assert body["generationConfig"]["responseMimeType"] == "application/json"
        assert body["generationConfig"]["responseJsonSchema"] == SAMPLE_SCHEMA
        assert body["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "LOW"}

        assert resp.raw_text == '{"verdict": "PASS"}'
        assert resp.prompt_tokens == 142
        assert resp.completion_tokens == 19
        assert resp.backend_id == "gemini"
        assert resp.model_name == "gemini-3.6-flash"

    async def test_gemini_without_thinking_config_and_env_key(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        with pytest.raises(ValueError, match="GEMINI_API_KEY"):
            GeminiBackend()

        monkeypatch.setenv("GEMINI_API_KEY", "env-gem-key")
        captured_cfg: dict[str, Any] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured_cfg["body"] = json.loads(request.content.decode("utf-8"))
            return httpx.Response(
                200,
                json={"candidates": [{"content": {"parts": [{"text": "{}"}]}}]},
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            backend = GeminiBackend(thinking_level=None, client=client)
            await backend.generate_json(
                system_prompt="sys",
                user_prompt="usr",
                json_schema=SAMPLE_SCHEMA,
            )

        assert "thinkingConfig" not in captured_cfg["body"]["generationConfig"]


class TestOpenAICompatBackends:
    async def test_groq_uses_strict_json_schema_and_bearer_auth(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.delenv("GROQ_API_KEY", raising=False)
        with pytest.raises(ValueError, match="GROQ_API_KEY"):
            GroqBackend()

        captured: dict[str, Any] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured["url"] = str(request.url)
            captured["headers"] = dict(request.headers)
            captured["body"] = json.loads(request.content.decode("utf-8"))
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": '{"verdict": "FAIL"}'}}],
                    "usage": {"prompt_tokens": 88, "completion_tokens": 12},
                },
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            backend = GroqBackend(api_key="groq-secret", client=client)
            assert isinstance(backend, JudgeBackend)
            resp = await backend.generate_json(
                system_prompt="sys",
                user_prompt="usr",
                json_schema=SAMPLE_SCHEMA,
            )

        assert captured["url"] == "https://api.groq.com/openai/v1/chat/completions"
        assert captured["headers"]["authorization"] == "Bearer groq-secret"
        assert captured["body"]["model"] == "openai/gpt-oss-20b"
        assert captured["body"]["response_format"] == {
            "type": "json_schema",
            "json_schema": {
                "name": "judge_verdict",
                "strict": True,
                "schema": SAMPLE_SCHEMA,
            },
        }
        assert resp.raw_text == '{"verdict": "FAIL"}'
        assert resp.prompt_tokens == 88
        assert resp.completion_tokens == 12
        assert resp.backend_id == "groq"

    async def test_groq_falls_back_to_json_object_for_non_strict_models(self) -> None:
        captured: dict[str, Any] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured["body"] = json.loads(request.content.decode("utf-8"))
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": '{"verdict": "PASS"}'}}]},
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            backend = GroqBackend(
                api_key="groq-secret",
                model_name="qwen/qwen3.8-27b",
                client=client,
            )
            assert backend.json_mode == "json_object"
            await backend.generate_json(
                system_prompt="sys",
                user_prompt="usr",
                json_schema=SAMPLE_SCHEMA,
            )

        assert captured["body"]["model"] == "qwen/qwen3.8-27b"
        assert captured["body"]["response_format"] == {"type": "json_object"}

    async def test_ollama_uses_json_schema_without_auth_header(self) -> None:
        captured: dict[str, Any] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured["url"] = str(request.url)
            captured["headers"] = dict(request.headers)
            captured["body"] = json.loads(request.content.decode("utf-8"))
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": '{"verdict": "PASS"}'}}]},
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            backend = OllamaBackend(client=client)
            assert isinstance(backend, JudgeBackend)
            resp = await backend.generate_json(
                system_prompt="sys",
                user_prompt="usr",
                json_schema=SAMPLE_SCHEMA,
            )

        assert captured["url"] == "http://localhost:11434/v1/chat/completions"
        assert "authorization" not in captured["headers"]
        assert captured["body"]["model"] == "qwen2.5:3b"
        assert captured["body"]["response_format"] == {
            "type": "json_schema",
            "json_schema": {
                "name": "judge_verdict",
                "strict": False,
                "schema": SAMPLE_SCHEMA,
            },
        }
        assert resp.backend_id == "ollama"
        assert resp.prompt_tokens == 0
        assert resp.completion_tokens == 0

    async def test_llama_server_and_json_object_mode(self) -> None:
        captured: list[dict[str, Any]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            captured.append(
                {
                    "url": str(request.url),
                    "headers": dict(request.headers),
                    "body": json.loads(request.content.decode("utf-8")),
                }
            )
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": '{"verdict": "TIE"}'}}]},
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            llama = LlamaServerBackend(client=client)
            await llama.generate_json(
                system_prompt="sys",
                user_prompt="usr",
                json_schema=SAMPLE_SCHEMA,
            )

            compat = OpenAICompatBackend(
                base_url="http://localhost:9000/v1/",
                model_name="custom-model",
                backend_id="custom",
                json_mode="json_object",
                client=client,
            )
            await compat.generate_json(
                system_prompt="sys",
                user_prompt="usr",
                json_schema=SAMPLE_SCHEMA,
            )

        assert captured[0]["url"] == "http://localhost:8080/v1/chat/completions"
        assert captured[0]["body"]["model"] == "local-gguf"
        assert "authorization" not in captured[0]["headers"]

        assert captured[1]["url"] == "http://localhost:9000/v1/chat/completions"
        assert captured[1]["body"]["response_format"] == {"type": "json_object"}


class TestBackendRegistry:
    async def test_load_backend_aliases_and_unknown_name(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("GEMINI_API_KEY", "g-key")
        monkeypatch.setenv("GROQ_API_KEY", "q-key")

        g1 = load_backend("gemini")
        g2 = load_backend("gemini-flash")
        q = load_backend("groq")
        o = load_backend("ollama")
        l_srv = load_backend("llama-server")

        try:
            assert isinstance(g1, GeminiBackend)
            assert isinstance(g2, GeminiBackend)
            assert isinstance(q, GroqBackend)
            assert isinstance(o, OllamaBackend)
            assert isinstance(l_srv, LlamaServerBackend)
        finally:
            await g1.aclose()
            await g2.aclose()
            await q.aclose()
            await o.aclose()
            await l_srv.aclose()

        with pytest.raises(ValueError, match="Unknown backend"):
            load_backend("nonexistent-provider")
