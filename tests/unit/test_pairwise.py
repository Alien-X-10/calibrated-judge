from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable
from typing import Any

import pytest

from calibrated_judge.backends.base import RawLLMResponse
from calibrated_judge.engine.pairwise import PairwiseEvaluator
from calibrated_judge.engine.runner import JudgeEngine
from calibrated_judge.schemas import (
    CriterionItem,
    PairwiseCandidate,
    PairwiseTrace,
    RubricSpec,
)
from calibrated_judge.stats import analyze_position_bias


class _FakePairwiseBackend:
    def __init__(
        self,
        responses: list[str] | None = None,
        handler: Callable[[str, str, dict[str, Any], float], Awaitable[RawLLMResponse]]
        | None = None,
    ) -> None:
        self.backend_id = "fake"
        self.model_name = "fake-judge-3b"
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
            return RawLLMResponse(
                raw_text=self._responses.pop(0),
                prompt_tokens=40,
                completion_tokens=10,
                latency_ms=4.0,
                backend_id=self.backend_id,
                model_name=self.model_name,
            )
        finally:
            self.in_flight -= 1

    async def aclose(self) -> None:
        return None


def _pairwise_rubric() -> RubricSpec:
    return RubricSpec(
        rubric_id="rag_pair_v1",
        version="1.0.0",
        source_app="omnirag",
        mode="pairwise",
        description="Compare two RAG answers for faithfulness and completeness.",
        criteria=[CriterionItem(id="faithfulness", text="Strictly supported by chunks.")],
        anchors={
            "A": "Response A is better.",
            "B": "Response B is better.",
            "TIE": "Responses A and B are tied.",
        },
        input_fields=["question", "retrieved_chunks"],
        output_fields=["final_answer"],
    )


def _make_pair(pair_id: str, ans_a: str, ans_b: str) -> PairwiseTrace:
    return PairwiseTrace(
        pair_id=pair_id,
        source_app="omnirag",
        task_input={
            "question": f"Question for {pair_id}",
            "retrieved_chunks": ["Fact alpha. Fact beta."],
        },
        candidate_a=PairwiseCandidate(
            system_id="sys_alpha",
            candidate_output={"final_answer": ans_a},
        ),
        candidate_b=PairwiseCandidate(
            system_id="sys_beta",
            candidate_output={"final_answer": ans_b},
        ),
    )


class TestPairwiseEvaluator:
    async def test_consistent_a_b_tie_and_bias_outcomes(self) -> None:
        rubric = _pairwise_rubric()
        pair = _make_pair("p_1", "Answer A is fact alpha.", "Answer B is fact beta.")

        # 1. Consistent A win: fwd="A", swap="B"
        backend_a = _FakePairwiseBackend(
            responses=[
                json.dumps(
                    {
                        "verdict": "A",
                        "score": None,
                        "evidence_quote": "Answer A is fact alpha",
                        "rationale": "First response better.",
                    }
                ),
                json.dumps(
                    {
                        "verdict": "B",
                        "score": None,
                        "evidence_quote": "Fact alpha",
                        "rationale": "Second response better after swap.",
                    }
                ),
            ]
        )
        res_a = await PairwiseEvaluator(JudgeEngine(backend_a)).evaluate_one(pair, rubric)
        assert res_a.final_preference == "A"
        assert res_a.is_order_consistent is True
        assert res_a.forward_verdict.verdict == "A"
        assert res_a.forward_verdict.quote_grounded is True
        assert res_a.swapped_verdict.verdict == "B"
        assert res_a.swapped_verdict.quote_grounded is True

        # 2. Consistent B win: fwd="B", swap="A"
        backend_b = _FakePairwiseBackend(
            responses=[
                json.dumps(
                    {
                        "verdict": "B",
                        "score": None,
                        "evidence_quote": "Answer B is fact beta",
                        "rationale": "B wins forward.",
                    }
                ),
                json.dumps(
                    {
                        "verdict": "A",
                        "score": None,
                        "evidence_quote": "Answer B is fact beta",
                        "rationale": "B (now Response A) wins swapped.",
                    }
                ),
            ]
        )
        res_b = await PairwiseEvaluator(JudgeEngine(backend_b)).evaluate_one(pair, rubric)
        assert res_b.final_preference == "B"
        assert res_b.is_order_consistent is True

        # 3. Consistent TIE: fwd="TIE", swap="TIE"
        backend_tie = _FakePairwiseBackend(
            responses=[
                json.dumps(
                    {
                        "verdict": "TIE",
                        "score": None,
                        "evidence_quote": "Fact alpha",
                        "rationale": "Equal.",
                    }
                ),
                json.dumps(
                    {
                        "verdict": "TIE",
                        "score": None,
                        "evidence_quote": "Fact beta",
                        "rationale": "Equal.",
                    }
                ),
            ]
        )
        res_tie = await PairwiseEvaluator(JudgeEngine(backend_tie)).evaluate_one(pair, rubric)
        assert res_tie.final_preference == "TIE"
        assert res_tie.is_order_consistent is True

        # 4. Primacy bias (always "A") -> INCONSISTENT
        backend_primacy = _FakePairwiseBackend(
            responses=[
                json.dumps(
                    {
                        "verdict": "A",
                        "score": None,
                        "evidence_quote": "Hallucinated nonexistent quote",
                        "rationale": "Pick slot 1.",
                    }
                ),
                json.dumps(
                    {
                        "verdict": "A",
                        "score": None,
                        "evidence_quote": "Fact beta",
                        "rationale": "Pick slot 1 again.",
                    }
                ),
            ]
        )
        res_inc = await PairwiseEvaluator(JudgeEngine(backend_primacy)).evaluate_one(
            pair, rubric
        )
        assert res_inc.final_preference == "INCONSISTENT"
        assert res_inc.is_order_consistent is False
        assert res_inc.forward_verdict.quote_grounded is False
        assert res_inc.swapped_verdict.quote_grounded is True

    async def test_primacy_biased_batch_feeds_analyze_position_bias_and_caches(self) -> None:
        rubric = _pairwise_rubric()
        pairs = [_make_pair(f"p_{i}", f"Ans A {i}", f"Ans B {i}") for i in range(4)]

        # Pairs 0, 1: consistent A wins; Pair 2: consistent B win; Pair 3: primacy biased ("A", "A")
        async def handler(
            sys_p: str, usr_p: str, schema: dict[str, Any], temp: float
        ) -> RawLLMResponse:
            await asyncio.sleep(0.01)
            is_swapped = usr_p.index("Ans B ") < usr_p.index("Ans A ")
            if "p_0" in usr_p or "p_1" in usr_p:
                verdict = "B" if is_swapped else "A"
            elif "p_2" in usr_p:
                verdict = "A" if is_swapped else "B"
            else:
                # Always pick slot 1 ("A")
                verdict = "A"
            return RawLLMResponse(
                raw_text=json.dumps(
                    {
                        "verdict": verdict,
                        "score": None,
                        "evidence_quote": "Fact alpha",
                        "rationale": "Batch eval.",
                    }
                ),
                prompt_tokens=40,
                completion_tokens=10,
                latency_ms=4.0,
                backend_id="fake",
                model_name="fake-judge-3b",
            )

        backend = _FakePairwiseBackend(handler=handler)
        with JudgeEngine(backend=backend, cache_path=":memory:", max_concurrency=2) as engine:
            evaluator = PairwiseEvaluator(engine)
            results = await evaluator.evaluate_batch(pairs, rubric)

            assert [r.pair_id for r in results] == ["p_0", "p_1", "p_2", "p_3"]
            assert [r.final_preference for r in results] == ["A", "A", "B", "INCONSISTENT"]
            assert len(backend.calls) == 8
            assert backend.max_observed_concurrency <= 2

            # Phase 1 position bias stats integration
            bias_report = analyze_position_bias(results)
            assert bias_report.n_pairs == 4
            assert bias_report.consistent_a == 2
            assert bias_report.consistent_b == 1
            assert bias_report.consistent_tie == 0
            assert bias_report.inconsistent == 1
            assert bias_report.flip_rate == pytest.approx(0.25)
            assert bias_report.slot1_bias_rate == pytest.approx(1.0)
            assert bias_report.slot2_bias_rate == pytest.approx(0.0)
            assert bias_report.debiased_win_rate_a_consistent_only == pytest.approx(2.0 / 3.0)
            assert bias_report.debiased_win_rate_a_conservative == pytest.approx(2.0 / 4.0)

            # Re-evaluating uses cached fwd and swap verdicts without backend calls
            cached_results = await evaluator.evaluate_batch(pairs, rubric)
            assert len(backend.calls) == 8
            assert all(
                r.forward_verdict.cached and r.swapped_verdict.cached
                for r in cached_results
            )

    async def test_rejects_non_pairwise_rubric(self) -> None:
        pointwise = RubricSpec(
            rubric_id="bin",
            version="1.0.0",
            source_app="omnirag",
            mode="pointwise_binary",
            description="Binary rubric.",
            criteria=[CriterionItem(id="c1", text="Check.")],
            anchors={"PASS": "Good", "FAIL": "Bad"},
            input_fields=["question"],
            output_fields=["final_answer"],
        )
        evaluator = PairwiseEvaluator(JudgeEngine(_FakePairwiseBackend()))
        pair = _make_pair("p_err", "A", "B")
        with pytest.raises(ValueError, match="pairwise"):
            await evaluator.evaluate_one(pair, pointwise)
        with pytest.raises(ValueError, match="pairwise"):
            await evaluator.evaluate_batch([pair], pointwise)
