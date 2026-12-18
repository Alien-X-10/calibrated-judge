from __future__ import annotations

import json
from typing import Any

import pytest

from calibrated_judge.backends.base import BackendError, RawLLMResponse
from calibrated_judge.engine import JudgeEngine
from calibrated_judge.schemas import (
    CriterionItem,
    EvalTrace,
    HumanLabel,
    JudgeVerdict,
    PairwiseCandidate,
    PairwiseTrace,
    RubricSpec,
)
from calibrated_judge.stats import (
    BenchmarkReport,
    align_human_and_verdicts,
    benchmark_judges,
    render_benchmark_markdown,
    summarize_judge_run,
)


class _BenchmarkFakeBackend:
    def __init__(
        self,
        *,
        backend_id: str,
        model_name: str,
        handler: Any,
    ) -> None:
        self.backend_id = backend_id
        self.model_name = model_name
        self._handler = handler

    async def generate_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        json_schema: dict[str, Any],
        temperature: float = 0.0,
    ) -> RawLLMResponse:
        return await self._handler(
            self.backend_id,
            self.model_name,
            system_prompt,
            user_prompt,
        )

    async def aclose(self) -> None:
        return None


def _binary_rubric() -> RubricSpec:
    return RubricSpec(
        rubric_id="omni_faith",
        version="1.0.0",
        source_app="omnirag",
        mode="pointwise_binary",
        description="Evaluate faithfulness to retrieved chunks.",
        criteria=[CriterionItem(id="grounding", text="Answer is supported by chunks.")],
        anchors={"PASS": "Supported.", "FAIL": "Unsupported."},
        input_fields=["question", "retrieved_chunks"],
        output_fields=["final_answer"],
    )


def _scale_rubric(pass_threshold: int = 4) -> RubricSpec:
    return RubricSpec(
        rubric_id="swe_scale",
        version="1.0.0",
        source_app="autoswe",
        mode="pointwise_scale",
        pass_threshold=pass_threshold,
        description="Score root-cause quality 1-5.",
        criteria=[CriterionItem(id="root", text="Identifies true cause.")],
        anchors={
            "1": "Wrong",
            "2": "Weak",
            "3": "Partial",
            "4": "Good",
            "5": "Exact",
        },
        input_fields=["github_issue"],
        output_fields=["agent_steps"],
    )


def _pairwise_rubric() -> RubricSpec:
    return RubricSpec(
        rubric_id="omni_pair",
        version="1.0.0",
        source_app="omnirag",
        mode="pairwise",
        description="Compare two answers.",
        criteria=[CriterionItem(id="faith", text="More faithful answer.")],
        anchors={"A": "A is better", "B": "B is better", "TIE": "Equal"},
        input_fields=["question", "retrieved_chunks"],
        output_fields=["final_answer"],
    )


def _make_verdict(
    trace_id: str,
    verdict: str = "PASS",
    *,
    score: int | None = None,
    quote_grounded: bool = True,
    latency_ms: float = 10.0,
) -> JudgeVerdict:
    return JudgeVerdict(
        trace_id=trace_id,
        rubric_id="omni_faith",
        rubric_hash="abc123",
        backend_id="fake",
        model_name="fake-model",
        verdict=verdict,  # type: ignore[arg-type]
        score=score,
        evidence_quote="exact snippet",
        rationale="Matches rubric.",
        quote_grounded=quote_grounded,
        latency_ms=latency_ms,
        prompt_tokens=100,
        completion_tokens=20,
    )


class TestAlignHumanAndVerdicts:
    def test_inner_join_deterministic_order_and_mismatch_error(self) -> None:
        humans = [
            HumanLabel(trace_id="t_3", rubric_id="r", label="FAIL"),
            HumanLabel(trace_id="t_1", rubric_id="r", label="PASS"),
            HumanLabel(trace_id="t_extra_human", rubric_id="r", label="PASS"),
        ]
        verdicts = [
            _make_verdict("t_3", "FAIL"),
            _make_verdict("t_extra_verdict", "PASS"),
            _make_verdict("t_1", "PASS"),
        ]

        y_true, y_pred, y_true_s, y_pred_s = align_human_and_verdicts(humans, verdicts)
        assert y_true == [1, 0]
        assert y_pred == [1, 0]
        assert y_true_s is None
        assert y_pred_s is None

        with pytest.raises(ValueError, match="No overlapping trace_ids"):
            align_human_and_verdicts(
                [HumanLabel(trace_id="a", rubric_id="r", label="PASS")],
                [_make_verdict("b", "PASS")],
            )

    def test_pointwise_scale_aligns_scores_and_threshold(self) -> None:
        rubric = _scale_rubric(pass_threshold=4)
        humans = [
            HumanLabel(trace_id="t_2", rubric_id="swe_scale", score=4),
            HumanLabel(trace_id="t_1", rubric_id="swe_scale", score=3),
        ]
        verdicts = [
            _make_verdict("t_1", "FAIL", score=2),
            _make_verdict("t_2", "PASS", score=5),
        ]
        y_true, y_pred, y_true_s, y_pred_s = align_human_and_verdicts(
            humans,
            verdicts,
            rubric=rubric,
        )
        assert y_true == [0, 1]
        assert y_pred == [0, 1]
        assert y_true_s == [3, 4]
        assert y_pred_s == [2, 5]

        # Override threshold=3 turns t_1 human score=3 into 1
        y_true_ov, y_pred_ov, _, _ = align_human_and_verdicts(
            humans,
            verdicts,
            rubric=rubric,
            pass_threshold=3,
        )
        assert y_true_ov == [1, 1]
        assert y_pred_ov == [0, 1]

        # Numeric-only HumanLabel without threshold raises ValueError
        with pytest.raises(ValueError, match="pass_threshold"):
            align_human_and_verdicts(
                [HumanLabel(trace_id="t_1", rubric_id="swe_scale", score=4)],
                [_make_verdict("t_1", "PASS", score=4)],
            )


class TestMultiJudgeBenchmark:
    async def test_benchmark_two_judges_and_render_markdown(self) -> None:
        rubric = _binary_rubric()
        pair_rubric = _pairwise_rubric()

        # 20 calibration traces: first 10 positive, next 10 negative
        cal_traces = [
            EvalTrace(
                trace_id=f"cal_{i:02d}",
                source_app="omnirag",
                task_input={
                    "question": f"Q{i}",
                    "retrieved_chunks": [f"Chunk evidence for cal_{i:02d}."],
                },
                candidate_output={"final_answer": f"Answer for cal_{i:02d}."},
            )
            for i in range(20)
        ]
        human_labels = [
            HumanLabel(
                trace_id=f"cal_{i:02d}",
                rubric_id=rubric.rubric_id,
                label="PASS" if i < 10 else "FAIL",
            )
            for i in range(20)
        ]
        target_traces = [
            EvalTrace(
                trace_id=f"tgt_{i:02d}",
                source_app="omnirag",
                task_input={
                    "question": f"TQ{i}",
                    "retrieved_chunks": [f"Target chunk tgt_{i:02d}."],
                },
                candidate_output={"final_answer": f"Target answer tgt_{i:02d}."},
            )
            for i in range(10)
        ]
        pairwise_traces = [
            PairwiseTrace(
                pair_id=f"pair_{i}",
                source_app="omnirag",
                task_input={
                    "question": f"PQ{i}",
                    "retrieved_chunks": [f"Pairwise chunk pair_{i}."],
                },
                candidate_a=PairwiseCandidate(
                    system_id="sys_a",
                    candidate_output={"final_answer": f"Alpha response pair_{i}"},
                ),
                candidate_b=PairwiseCandidate(
                    system_id="sys_b",
                    candidate_output={"final_answer": f"Beta response pair_{i}"},
                ),
            )
            for i in range(4)
        ]

        async def strong_handler(
            backend_id: str, model_name: str, sys_p: str, usr_p: str
        ) -> RawLLMResponse:
            if "Response B" in usr_p:
                is_swapped = usr_p.index("Beta response") < usr_p.index("Alpha response")
                verdict = "B" if is_swapped else "A"
                quote = "Alpha response"
            else:
                # 90% TPR, 90% TNR on cal; 7/10 PASS on target
                verdict = "PASS"
                quote = "Chunk evidence"
                for i in range(20):
                    tag = f"cal_{i:02d}"
                    if tag in usr_p:
                        if i < 10:
                            verdict = "FAIL" if i == 9 else "PASS"
                        else:
                            verdict = "PASS" if i == 19 else "FAIL"
                        quote = f"Chunk evidence for {tag}"
                        break
                for i in range(10):
                    tag = f"tgt_{i:02d}"
                    if tag in usr_p:
                        verdict = "PASS" if i < 7 else "FAIL"
                        quote = f"Target chunk {tag}"
                        break

            return RawLLMResponse(
                raw_text=json.dumps(
                    {
                        "verdict": verdict,
                        "score": None,
                        "evidence_quote": quote,
                        "rationale": "Strong judge rationale.",
                    }
                ),
                prompt_tokens=200,
                completion_tokens=40,
                latency_ms=80.0,
                backend_id=backend_id,
                model_name=model_name,
            )

        async def noisy_handler(
            backend_id: str, model_name: str, sys_p: str, usr_p: str
        ) -> RawLLMResponse:
            # Fail JSON parsing permanently on cal_18 and raise BackendError on cal_19
            if "cal_18" in usr_p:
                return RawLLMResponse(
                    raw_text="{invalid json forever",
                    prompt_tokens=50,
                    completion_tokens=10,
                    latency_ms=12.0,
                    backend_id=backend_id,
                    model_name=model_name,
                )
            if "cal_19" in usr_p:
                raise BackendError("Local Ollama connection reset")

            if "Response B" in usr_p:
                is_swapped = usr_p.index("Beta response") < usr_p.index("Alpha response")
                # Order-inconsistent primacy bias on pair_0 and pair_1 (50% flip rate)
                if "pair_0" in usr_p or "pair_1" in usr_p:
                    verdict = "A"
                else:
                    verdict = "B" if is_swapped else "A"
                quote = "nonexistent quote"
            else:
                verdict = "PASS"
                quote = "fabricated quote not present"
                for i in range(18):
                    tag = f"cal_{i:02d}"
                    if tag in usr_p:
                        if i < 10:
                            verdict = "FAIL" if i in (7, 8, 9) else "PASS"
                        else:
                            verdict = "PASS" if i in (14, 15, 16, 17) else "FAIL"
                        if i % 2 == 0:
                            quote = f"Chunk evidence for {tag}"
                        break
                for i in range(10):
                    tag = f"tgt_{i:02d}"
                    if tag in usr_p:
                        verdict = "PASS" if i < 6 else "FAIL"
                        break

            return RawLLMResponse(
                raw_text=json.dumps(
                    {
                        "verdict": verdict,
                        "score": None,
                        "evidence_quote": quote,
                        "rationale": "Noisy judge rationale.",
                    }
                ),
                prompt_tokens=100,
                completion_tokens=20,
                latency_ms=15.0,
                backend_id=backend_id,
                model_name=model_name,
            )

        strong_engine = JudgeEngine(
            backend=_BenchmarkFakeBackend(
                backend_id="gemini",
                model_name="gemini-3.8-flash",
                handler=strong_handler,
            ),
            max_concurrency=2,
            max_repair_retries=1,
        )
        noisy_engine = JudgeEngine(
            backend=_BenchmarkFakeBackend(
                backend_id="ollama",
                model_name="qwen2.5:3b",
                handler=noisy_handler,
            ),
            max_concurrency=2,
            max_repair_retries=1,
        )

        report = await benchmark_judges(
            engines={
                "gemini:gemini-3.8-flash": strong_engine,
                "ollama:qwen2.5:3b": noisy_engine,
            },
            rubric=rubric,
            cal_traces=cal_traces,
            human_labels=human_labels,
            target_traces=target_traces,
            pairwise_traces=pairwise_traces,
            pairwise_rubric=pair_rubric,
            n_boot=400,
            seed=42,
        )
        assert isinstance(report, BenchmarkReport)
        assert report.rubric_id == "omni_faith"
        assert len(report.rows) == 2

        strong_row, noisy_row = report.rows
        assert strong_row.judge_label == "gemini:gemini-3.8-flash"
        assert strong_row.n_errors == 0
        assert strong_row.error_rate == pytest.approx(0.0)
        assert strong_row.n_scored == 20 + 10 + 8
        assert strong_row.kappa is not None and strong_row.kappa == pytest.approx(0.80)
        assert strong_row.alpha is not None and strong_row.alpha > 0.75
        assert strong_row.youden_j == pytest.approx(0.80)
        assert strong_row.flip_rate == pytest.approx(0.0)
        assert strong_row.quote_grounded_rate == pytest.approx(1.0)
        assert strong_row.p50_latency_ms == pytest.approx(80.0)
        assert strong_row.total_prompt_tokens == 38 * 200
        assert strong_row.total_completion_tokens == 38 * 40

        assert noisy_row.judge_label == "ollama:qwen2.5:3b"
        assert noisy_row.n_errors == 2
        assert noisy_row.n_scored == 18 + 10 + 8
        assert noisy_row.n_total == 38
        assert noisy_row.error_rate == pytest.approx(2 / 38)
        assert noisy_row.kappa is not None and noisy_row.kappa < strong_row.kappa
        assert noisy_row.youden_j is not None and noisy_row.youden_j < strong_row.youden_j
        assert noisy_row.flip_rate == pytest.approx(0.5)
        assert noisy_row.slot1_bias_rate == pytest.approx(1.0)
        assert 0.0 < noisy_row.quote_grounded_rate < 1.0
        assert noisy_row.p50_latency_ms == pytest.approx(15.0)

        md = render_benchmark_markdown(report)
        for header in (
            "Judge",
            "Kappa (95% CI)",
            "Alpha",
            "Youden J",
            "Flip Rate",
            "Calibrated Pass Rate",
            "Quote Grounded",
            "p50 ms",
            "Tokens (in/out)",
            "Error Rate",
        ):
            assert header in md
        assert "gemini:gemini-3.8-flash" in md
        assert "ollama:qwen2.5:3b" in md

    async def test_all_failed_judge_does_not_crash_and_none_formats_as_dash(self) -> None:
        rubric = _binary_rubric()
        traces = [
            EvalTrace(
                trace_id=f"t_{i}",
                source_app="omnirag",
                task_input={"question": "Q", "retrieved_chunks": ["C"]},
                candidate_output={"final_answer": "A"},
            )
            for i in range(4)
        ]
        humans = [
            HumanLabel(trace_id=f"t_{i}", rubric_id=rubric.rubric_id, label="PASS")
            for i in range(4)
        ]

        async def broken_handler(
            backend_id: str, model_name: str, sys_p: str, usr_p: str
        ) -> RawLLMResponse:
            raise BackendError("Service unavailable")

        broken_engine = JudgeEngine(
            backend=_BenchmarkFakeBackend(
                backend_id="ollama",
                model_name="broken-3b",
                handler=broken_handler,
            )
        )
        report = await benchmark_judges(
            engines={"ollama:broken-3b": broken_engine},
            rubric=rubric,
            cal_traces=traces,
            human_labels=humans,
            n_boot=100,
        )
        row = report.rows[0]
        assert row.n_scored == 0
        assert row.n_errors == 4
        assert row.error_rate == pytest.approx(1.0)
        assert row.kappa is None
        assert row.alpha is None
        assert row.youden_j is None
        assert row.flip_rate is None
        assert row.calibrated_pass_rate is None
        assert "NO_CALIBRATION_VERDICTS" in row.warnings

        md = render_benchmark_markdown(report)
        data_line = md.splitlines()[-1]
        assert "| - |" in data_line

    def test_summarize_pointwise_scale_uses_quadratic_kappa(self) -> None:
        rubric = _scale_rubric(pass_threshold=4)
        humans = [
            HumanLabel(trace_id="t_1", rubric_id="swe_scale", score=1),
            HumanLabel(trace_id="t_2", rubric_id="swe_scale", score=2),
            HumanLabel(trace_id="t_3", rubric_id="swe_scale", score=4),
            HumanLabel(trace_id="t_4", rubric_id="swe_scale", score=5),
            HumanLabel(trace_id="t_5", rubric_id="swe_scale", score=5),
            HumanLabel(trace_id="t_6", rubric_id="swe_scale", score=2),
        ]
        verdicts = [
            _make_verdict("t_1", "FAIL", score=2),
            _make_verdict("t_2", "FAIL", score=2),
            _make_verdict("t_3", "PASS", score=4),
            _make_verdict("t_4", "PASS", score=5),
            _make_verdict("t_5", "PASS", score=4),
            _make_verdict("t_6", "FAIL", score=1),
        ]
        row = summarize_judge_run(
            judge_label="scale-judge",
            backend_id="fake",
            model_name="fake-scale",
            cal_verdicts=verdicts,
            human_labels=humans,
            rubric=rubric,
            n_boot=200,
            seed=7,
        )
        assert row.kappa is not None and row.kappa > 0.7
        assert row.alpha is not None and row.alpha > 0.7
        assert row.youden_j == pytest.approx(1.0)
