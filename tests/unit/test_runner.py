from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import pytest

from calibrated_judge.backends.base import BackendError, JudgeBackend, RawLLMResponse
from calibrated_judge.engine.runner import JudgeEngine, check_quote_grounded
from calibrated_judge.schemas import CriterionItem, EvalTrace, RubricSpec
from calibrated_judge.storage import VerdictCache

ResponseHandler = Callable[[str, str, dict[str, Any], float], Awaitable[RawLLMResponse]]


class FakeJudgeBackend:
    """Deterministic fake ``JudgeBackend`` for zero-network unit testing."""

    def __init__(
        self,
        responses: list[str | RawLLMResponse] | None = None,
        handler: ResponseHandler | None = None,
        *,
        backend_id: str = "fake",
        model_name: str = "fake-judge-3b",
    ) -> None:
        self.backend_id = backend_id
        self.model_name = model_name
        self._responses = list(responses or [])
        self._handler = handler
        self.calls: list[dict[str, Any]] = []
        self.in_flight = 0
        self.max_observed_concurrency = 0

    async def generate_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        json_schema: dict[str, Any],
        temperature: float = 0.0,
    ) -> RawLLMResponse:
        self.in_flight += 1
        self.max_observed_concurrency = max(self.max_observed_concurrency, self.in_flight)
        try:
            self.calls.append(
                {
                    "system_prompt": system_prompt,
                    "user_prompt": user_prompt,
                    "json_schema": json_schema,
                    "temperature": temperature,
                }
            )
            if self._handler is not None:
                return await self._handler(system_prompt, user_prompt, json_schema, temperature)
            if not self._responses:
                raise AssertionError("FakeJudgeBackend ran out of queued responses.")
            item = self._responses.pop(0)
            if isinstance(item, RawLLMResponse):
                return item
            return RawLLMResponse(
                raw_text=item,
                prompt_tokens=100,
                completion_tokens=25,
                latency_ms=12.5,
                backend_id=self.backend_id,
                model_name=self.model_name,
            )
        finally:
            self.in_flight -= 1

    async def aclose(self) -> None:
        return None


def _binary_rubric(version: str = "1.0.0") -> RubricSpec:
    return RubricSpec(
        rubric_id="omni_faith",
        version=version,
        source_app="omnirag",
        mode="pointwise_binary",
        description="Ground answer in retrieved chunks.",
        criteria=[CriterionItem(id="c1", text="No hallucinated facts.")],
        anchors={"PASS": "Grounded.", "FAIL": "Unsupported."},
        input_fields=["question", "retrieved_chunks"],
        output_fields=["final_answer"],
    )


def _scale_rubric(pass_threshold: int = 4) -> RubricSpec:
    return RubricSpec(
        rubric_id="swe_root",
        version="1.0.0",
        source_app="autoswe",
        mode="pointwise_scale",
        pass_threshold=pass_threshold,
        description="Score root cause diagnosis 1-5.",
        criteria=[CriterionItem(id="c1", text="Finds true root cause.")],
        anchors={
            "1": "Blind guess.",
            "2": "Mostly wrong.",
            "3": "Partial.",
            "4": "Solid.",
            "5": "Exact.",
        },
        input_fields=["github_issue"],
        output_fields=["agent_steps"],
    )


def _sample_trace(trace_id: str = "t_1") -> EvalTrace:
    return EvalTrace(
        trace_id=trace_id,
        source_app="omnirag",
        task_input={
            "question": "How long are audit logs retained?",
            "retrieved_chunks": [
                "Section 4.2: Audit logs are retained for   90 days by default.",
            ],
        },
        candidate_output={
            "final_answer": "Audit logs are retained for 90 days by default.",
        },
    )


class TestCheckQuoteGrounded:
    def test_quote_grounding_normalization_and_failures(self) -> None:
        payloads = [
            {
                "question": "What is the retention?",
                "retrieved_chunks": ["Section 4.2:\n  Audit logs are retained for 90 days."],
            },
            {
                "final_answer": "Retained for 90 days.",
                "nested": {"note": ["AES-256 encryption"]},
            },
        ]
        assert check_quote_grounded("audit logs are\nretained for 90 days", payloads) is True
        assert check_quote_grounded("AES-256 encryption", payloads) is True
        # Cross-leaf corpus match
        assert check_quote_grounded("90 days. aes-256", payloads) is True
        # Hallucinated or too-short quotes
        assert check_quote_grounded("retained for 365 days", payloads) is False
        assert check_quote_grounded("", payloads) is False
        assert check_quote_grounded("  ab ", payloads) is False


class TestJudgeEngine:
    async def test_cache_hit_skips_backend_and_persists_across_reopen(
        self,
        tmp_path: Path,
    ) -> None:
        db_path = tmp_path / "verdicts.db"
        trace = _sample_trace("t_cache")
        rubric_v1 = _binary_rubric(version="1.0.0")

        backend = FakeJudgeBackend(
            responses=[
                json.dumps(
                    {
                        "verdict": "PASS",
                        "score": None,
                        "evidence_quote": "retained for 90 days by default",
                        "rationale": "Exact match in chunk.",
                    }
                )
            ]
        )
        assert isinstance(backend, JudgeBackend)

        with JudgeEngine(backend=backend, cache_path=db_path) as engine:
            first = await engine.score_one(trace, rubric_v1)
            assert first.cached is False
            assert first.verdict == "PASS"
            assert first.quote_grounded is True
            assert len(backend.calls) == 1

            # Second call hits in-process cache without hitting backend
            second = await engine.score_one(trace, rubric_v1)
            assert second.cached is True
            assert second.verdict == "PASS"
            assert second.quote_grounded is True
            assert len(backend.calls) == 1

        # Reopening cache hits SQLite on disk with 0 backend calls
        backend_reopened = FakeJudgeBackend(responses=[])
        async with JudgeEngine(backend=backend_reopened, cache_path=db_path) as engine2:
            third = await engine2.score_one(trace, rubric_v1)
            assert third.cached is True
            assert third.trace_id == "t_cache"
            assert len(backend_reopened.calls) == 0

            # Changing rubric version changes rubric_hash -> cache miss
            rubric_v2 = _binary_rubric(version="1.0.1")
            backend_reopened._responses.append(
                json.dumps(
                    {
                        "verdict": "FAIL",
                        "score": None,
                        "evidence_quote": "invented quote not in trace",
                        "rationale": "Changed rubric.",
                    }
                )
            )
            fourth = await engine2.score_one(trace, rubric_v2)
            assert fourth.cached is False
            assert fourth.verdict == "FAIL"
            assert fourth.quote_grounded is False
            assert len(backend_reopened.calls) == 1

    async def test_json_repair_succeeds_and_accumulates_tokens_and_latency(self) -> None:
        trace = _sample_trace("t_repair")
        rubric = _binary_rubric()
        backend = FakeJudgeBackend(
            responses=[
                RawLLMResponse(
                    raw_text="Here is the verdict: {broken json...",
                    prompt_tokens=100,
                    completion_tokens=15,
                    latency_ms=20.0,
                    backend_id="fake",
                    model_name="fake-judge-3b",
                ),
                RawLLMResponse(
                    raw_text=(
                        "```json\n"
                        + json.dumps(
                            {
                                "verdict": "PASS",
                                "score": None,
                                "evidence_quote": "Audit logs are retained for 90 days",
                                "rationale": "Grounded.",
                            }
                        )
                        + "\n```"
                    ),
                    prompt_tokens=140,
                    completion_tokens=30,
                    latency_ms=25.5,
                    backend_id="fake",
                    model_name="fake-judge-3b",
                ),
            ]
        )
        engine = JudgeEngine(backend=backend, max_repair_retries=2)
        verdict = await engine.score_one(trace, rubric)

        assert len(backend.calls) == 2
        assert "failed strict schema validation" in backend.calls[1]["user_prompt"]
        assert "{broken json..." in backend.calls[1]["user_prompt"]
        assert verdict.verdict == "PASS"
        assert verdict.quote_grounded is True
        assert verdict.prompt_tokens == 240
        assert verdict.completion_tokens == 45
        assert verdict.latency_ms == pytest.approx(45.5)

    async def test_repair_exhaustion_raises_value_error_with_context(self) -> None:
        trace = _sample_trace("t_fail_repair")
        rubric = _binary_rubric()
        backend = FakeJudgeBackend(
            responses=[
                "not json at all",
                json.dumps({"verdict": "INVALID_VAL", "score": None, "evidence_quote": "x"}),
                json.dumps(
                    {
                        "verdict": "PASS",
                        "score": None,
                        "evidence_quote": "x",
                        "rationale": "ok",
                        "extra_field": 123,
                    }
                ),
            ]
        )
        cache = VerdictCache(":memory:")
        engine = JudgeEngine(backend=backend, cache=cache, max_repair_retries=2)

        with pytest.raises(ValueError, match="t_fail_repair") as exc_info:
            await engine.score_one(trace, rubric)

        assert "3 attempt(s)" in str(exc_info.value)
        assert "omni_faith" in str(exc_info.value)
        assert len(backend.calls) == 3
        assert cache.count() == 0
        cache.close()

    async def test_backend_error_propagates_without_json_repair(self) -> None:
        async def failing_handler(
            sys_p: str, usr_p: str, schema: dict[str, Any], temp: float
        ) -> RawLLMResponse:
            raise BackendError("Upstream 500 error")

        backend = FakeJudgeBackend(handler=failing_handler)
        engine = JudgeEngine(backend=backend, max_repair_retries=2)

        with pytest.raises(BackendError, match="Upstream 500 error"):
            await engine.score_one(_sample_trace(), _binary_rubric())
        assert len(backend.calls) == 1

    async def test_pointwise_scale_enforces_threshold_and_validates_bounds(self) -> None:
        rubric = _scale_rubric(pass_threshold=4)
        trace = EvalTrace(
            trace_id="swe_1",
            source_app="autoswe",
            task_input={"github_issue": "Fix ZeroDivisionError in avg_latency"},
            candidate_output={"agent_steps": ["Inspected src/metrics.py and found len(values)==0"]},
        )

        # LLM returns score=4 with inconsistent verdict="FAIL" -> corrected to "PASS"
        # LLM returns score=3 with inconsistent verdict="PASS" -> corrected to "FAIL"
        # Also tests repair when score=6 (out of bounds) or score=True (bool)
        backend = FakeJudgeBackend(
            responses=[
                json.dumps(
                    {
                        "verdict": "FAIL",
                        "score": 4,
                        "evidence_quote": "Inspected src/metrics.py",
                        "rationale": "Found exact root cause.",
                    }
                ),
                json.dumps(
                    {
                        "verdict": "PASS",
                        "score": 6,
                        "evidence_quote": "Inspected src/metrics.py",
                        "rationale": "Out of range score.",
                    }
                ),
                json.dumps(
                    {
                        "verdict": "PASS",
                        "score": 3,
                        "evidence_quote": "Fix ZeroDivisionError",
                        "rationale": "Below pass_threshold=4.",
                    }
                ),
            ]
        )
        engine = JudgeEngine(backend=backend, max_repair_retries=1)

        v_pass = await engine.score_one(trace, rubric)
        assert v_pass.score == 4
        assert v_pass.verdict == "PASS"
        assert v_pass.quote_grounded is True

        trace_2 = trace.model_copy(update={"trace_id": "swe_2"})
        v_fail = await engine.score_one(trace_2, rubric)
        assert v_fail.score == 3
        assert v_fail.verdict == "FAIL"
        assert len(backend.calls) == 3

    async def test_score_batch_preserves_order_and_bounds_concurrency(self) -> None:
        rubric = _binary_rubric()

        async def staggered_handler(
            sys_p: str,
            usr_p: str,
            schema: dict[str, Any],
            temp: float,
        ) -> RawLLMResponse:
            idx = len(backend.calls) - 1
            # Even-indexed questions finish slower than odd-indexed ones so completions
            # occur out-of-order, verifying gather preserves input order.
            if "question_0" in usr_p or "question_2" in usr_p or "question_4" in usr_p:
                await asyncio.sleep(0.03)
            else:
                await asyncio.sleep(0.002)
            verdict = "PASS" if "question_0" in usr_p or "question_2" in usr_p else "FAIL"
            quote = "90 days" if verdict == "PASS" else "nonexistent quote"
            return RawLLMResponse(
                raw_text=json.dumps(
                    {
                        "verdict": verdict,
                        "score": None,
                        "evidence_quote": quote,
                        "rationale": f"Evaluated {idx}.",
                    }
                ),
                prompt_tokens=50,
                completion_tokens=10,
                latency_ms=5.0,
                backend_id="fake",
                model_name="fake-judge-3b",
            )

        traces = [
            EvalTrace(
                trace_id=f"t_{i}",
                source_app="omnirag",
                task_input={
                    "question": f"question_{i}",
                    "retrieved_chunks": ["Logs retained 90 days."],
                },
                candidate_output={"final_answer": f"answer_{i}"},
            )
            for i in range(6)
        ]

        backend = FakeJudgeBackend(handler=staggered_handler)
        engine = JudgeEngine(backend=backend, max_concurrency=2)

        assert await engine.score_batch([], rubric) == []
        results = await engine.score_batch(traces, rubric)

        assert [r.trace_id for r in results] == [f"t_{i}" for i in range(6)]
        assert results[0].verdict == "PASS" and results[0].quote_grounded is True
        assert results[1].verdict == "FAIL" and results[1].quote_grounded is False
        assert results[2].verdict == "PASS" and results[2].quote_grounded is True
        assert backend.max_observed_concurrency <= 2
        assert backend.max_observed_concurrency == 2
