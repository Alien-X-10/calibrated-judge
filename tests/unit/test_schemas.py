from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from calibrated_judge.schemas import (
    AgreementResult,
    CalibrationReport,
    CriterionItem,
    EvalTrace,
    HumanLabel,
    JudgeVerdict,
    PairwiseCandidate,
    PairwiseResult,
    PairwiseTrace,
    PairwiseVerbosityReport,
    PositionBiasReport,
    RubricSpec,
    VerbosityBiasReport,
    estimate_tokens,
)


def _make_binary_rubric(**overrides: object) -> RubricSpec:
    data: dict[str, object] = {
        "rubric_id": "faithfulness_v1",
        "version": "1.0.0",
        "source_app": "omnirag",
        "mode": "pointwise_binary",
        "description": "Checks whether final answer is grounded in retrieved chunks.",
        "criteria": [
            CriterionItem(id="c1", text="No unsupported factual claims."),
        ],
        "anchors": {
            "PASS": "Every factual claim is supported by retrieved chunks.",
            "FAIL": "Contains unsupported or contradicted claims.",
        },
        "input_fields": ["question", "retrieved_chunks"],
        "output_fields": ["final_answer", "citations"],
    }
    data.update(overrides)
    return RubricSpec(**data)  # type: ignore[arg-type]


def _make_scale_rubric(**overrides: object) -> RubricSpec:
    data: dict[str, object] = {
        "rubric_id": "patch_quality_v1",
        "version": "1.0.0",
        "source_app": "autoswe",
        "mode": "pointwise_scale",
        "pass_threshold": 4,
        "description": "Rates generated patch correctness on a 1-5 scale.",
        "criteria": [
            CriterionItem(id="c1", text="Addresses root cause cleanly."),
            CriterionItem(id="c2", text="Avoids regressions or syntax errors."),
        ],
        "anchors": {
            "1": "Completely broken or unrelated.",
            "2": "Partially addresses issue with major bugs.",
            "3": "Mostly works with minor edge-case gaps.",
            "4": "Correct and clean fix.",
            "5": "Optimal, idiomatic fix with edge cases covered.",
        },
        "input_fields": ["github_issue"],
        "output_fields": ["generated_patch"],
    }
    data.update(overrides)
    return RubricSpec(**data)  # type: ignore[arg-type]


def _make_pairwise_rubric(**overrides: object) -> RubricSpec:
    data: dict[str, object] = {
        "rubric_id": "sql_pairwise_v1",
        "version": "1.0.0",
        "source_app": "sqldistill",
        "mode": "pairwise",
        "description": "Compares two candidate SQL queries.",
        "criteria": [
            CriterionItem(id="c1", text="Semantic equivalence to user question."),
        ],
        "anchors": {
            "A": "Candidate A is more accurate.",
            "B": "Candidate B is more accurate.",
            "TIE": "Both candidates are equally accurate.",
        },
        "input_fields": ["ddl", "question"],
        "output_fields": ["sql"],
    }
    data.update(overrides)
    return RubricSpec(**data)  # type: ignore[arg-type]


class TestTokenEstimationAndTraces:
    def test_estimate_tokens_regex_and_nested_strings(self) -> None:
        assert estimate_tokens({}) == 0
        # "Hello, world!" -> ["Hello", ",", "world", "!"] = 4 tokens
        assert estimate_tokens({"text": "Hello, world!", "num": 42, "flag": True}) == 4
        nested = {
            "final_answer": "Use RRF.",
            "citations": ["doc_1", {"note": "sec 4.2"}],
            "score": 99,
        }
        # "Use RRF." -> ["Use", "RRF", "."] (3)
        # "doc_1" -> ["doc_1"] (1)
        # "sec 4.2" -> ["sec", "4", ".", "2"] (4)
        assert estimate_tokens(nested) == 8

    def test_eval_trace_frozen_and_auto_token_count(self) -> None:
        trace = EvalTrace(
            trace_id="t_1",
            source_app="omnirag",
            task_input={"question": "Why?"},
            candidate_output={"final_answer": "Because it works."},
        )
        assert trace.output_token_count == 4
        assert trace.metadata == {}

        with pytest.raises(ValidationError):
            trace.trace_id = "mutated"  # type: ignore[misc]

    def test_eval_trace_json_round_trip_and_explicit_token_override(self) -> None:
        explicit = EvalTrace(
            trace_id="t_2",
            source_app="custom",
            task_input={},
            candidate_output={"text": "one two three"},
            output_token_count=0,
        )
        assert explicit.output_token_count == 0

        from_json = EvalTrace.model_validate_json(
            '{"trace_id":"t_3","source_app":"omnirag","task_input":{},'
            '"candidate_output":{"answer":"alpha beta!"}}'
        )
        assert from_json.output_token_count == 3

    @pytest.mark.parametrize("bad_id", ["", "   ", "\t\n"])
    def test_eval_trace_rejects_empty_trace_id(self, bad_id: str) -> None:
        with pytest.raises(ValidationError):
            EvalTrace(
                trace_id=bad_id,
                source_app="custom",
                task_input={},
                candidate_output={"a": "b"},
            )

    def test_pairwise_trace_and_candidate_token_counts(self) -> None:
        cand_a = PairwiseCandidate(
            system_id="sys_a",
            candidate_output={"sql": "SELECT 1;"},
        )
        cand_b = PairwiseCandidate(
            system_id="sys_b",
            candidate_output={"sql": "SELECT id FROM users;"},
        )
        pair = PairwiseTrace(
            pair_id="p_1",
            source_app="sqldistill",
            task_input={"question": "Get users"},
            candidate_a=cand_a,
            candidate_b=cand_b,
            human_preference="B",
        )
        assert pair.candidate_a.output_token_count == 3
        assert pair.candidate_b.output_token_count == 5
        assert pair.human_preference == "B"

        with pytest.raises(ValidationError):
            pair.pair_id = "other"  # type: ignore[misc]


class TestHumanLabel:
    def test_human_label_requires_label_or_score(self) -> None:
        with pytest.raises(ValidationError, match=r"label.*score"):
            HumanLabel(trace_id="t_1", rubric_id="r_1")

        by_label = HumanLabel(trace_id="t_1", rubric_id="r_1", label="PASS")
        assert by_label.annotator_id == "human_1"
        assert by_label.notes == ""

        by_score = HumanLabel(trace_id="t_1", rubric_id="r_1", score=4, notes="solid")
        assert by_score.score == 4

        both = HumanLabel(trace_id="t_1", rubric_id="r_1", label="FAIL", score=2)
        assert both.label == "FAIL"

        with pytest.raises(ValidationError):
            both.score = 5  # type: ignore[misc]


class TestRubricSpec:
    def test_valid_rubrics_all_modes(self) -> None:
        r_bin = _make_binary_rubric()
        r_scale = _make_scale_rubric()
        r_pair = _make_pairwise_rubric()
        assert r_bin.pass_threshold is None
        assert r_scale.pass_threshold == 4
        assert r_pair.pass_threshold is None

        with pytest.raises(ValidationError):
            r_bin.version = "2.0.0"  # type: ignore[misc]

    def test_criteria_must_be_non_empty(self) -> None:
        with pytest.raises(ValidationError):
            _make_binary_rubric(criteria=[])

    @pytest.mark.parametrize("bad_threshold", [None, 0, -1, 6])
    def test_scale_requires_threshold_between_1_and_5(
        self, bad_threshold: int | None
    ) -> None:
        with pytest.raises(ValidationError):
            _make_scale_rubric(pass_threshold=bad_threshold)

    @pytest.mark.parametrize("good_threshold", [1, 3, 5])
    def test_scale_accepts_valid_thresholds(self, good_threshold: int) -> None:
        rubric = _make_scale_rubric(pass_threshold=good_threshold)
        assert rubric.pass_threshold == good_threshold

    def test_non_scale_modes_reject_pass_threshold(self) -> None:
        with pytest.raises(ValidationError):
            _make_binary_rubric(pass_threshold=1)
        with pytest.raises(ValidationError):
            _make_pairwise_rubric(pass_threshold=3)

    def test_anchor_key_validation(self) -> None:
        with pytest.raises(ValidationError):
            _make_binary_rubric(anchors={"PASS": "good"})
        with pytest.raises(ValidationError):
            _make_binary_rubric(anchors={"PASS": "good", "FAIL": "bad", "TIE": "tie"})
        with pytest.raises(ValidationError):
            _make_scale_rubric(anchors={"1": "a", "2": "b", "3": "c", "4": "d"})
        with pytest.raises(ValidationError):
            _make_pairwise_rubric(anchors={"A": "a", "B": "b"})

    def test_rubric_hash_stability_and_sensitivity(self) -> None:
        r1 = _make_binary_rubric(
            anchors={
                "PASS": "Supported by chunks.",
                "FAIL": "Unsupported claims.",
            }
        )
        r2 = _make_binary_rubric(
            anchors={
                "FAIL": "Unsupported claims.",
                "PASS": "Supported by chunks.",
            }
        )
        assert len(r1.rubric_hash) == 64
        assert r1.rubric_hash == r2.rubric_hash

        r_changed_desc = _make_binary_rubric(
            anchors=r1.anchors,
            description="Different rubric prompt description.",
        )
        r_changed_ver = _make_binary_rubric(
            anchors=r1.anchors,
            version="1.0.1",
        )
        r_changed_crit = _make_binary_rubric(
            anchors=r1.anchors,
            criteria=[CriterionItem(id="c1", text="Modified criterion.")],
        )
        assert r_changed_desc.rubric_hash != r1.rubric_hash
        assert r_changed_ver.rubric_hash != r1.rubric_hash
        assert r_changed_crit.rubric_hash != r1.rubric_hash

    def test_from_yaml(self, tmp_path: Path) -> None:
        yaml_file = tmp_path / "rubric.yaml"
        yaml_file.write_text(
            """
rubric_id: sql_correctness
version: "1.0.0"
source_app: sqldistill
mode: pointwise_scale
pass_threshold: 4
description: Evaluate generated SQL accuracy against DDL and question.
criteria:
  - id: schema_fidelity
    text: Uses only tables and columns present in the DDL.
  - id: query_intent
    text: Correctly implements filters, joins, and aggregations.
anchors:
  "1": Invalid SQL or wrong tables.
  "2": Syntactically valid but misses core intent.
  "3": Partially correct logic with minor errors.
  "4": Correct logic with trivial formatting differences.
  "5": Exact and optimal SQL.
input_fields:
  - ddl
  - question
output_fields:
  - reasoning
  - sql
""".strip(),
            encoding="utf-8",
        )
        loaded = RubricSpec.from_yaml(yaml_file)
        assert loaded.rubric_id == "sql_correctness"
        assert loaded.pass_threshold == 4
        assert len(loaded.criteria) == 2
        assert len(loaded.rubric_hash) == 64

        bad_yaml = tmp_path / "list.yaml"
        bad_yaml.write_text("- item1\n- item2\n", encoding="utf-8")
        with pytest.raises(ValueError, match="YAML mapping"):
            RubricSpec.from_yaml(bad_yaml)


class TestVerdictAndReportSchemas:
    def test_judge_verdict_to_binary(self) -> None:
        base = {
            "trace_id": "t_1",
            "rubric_id": "r_1",
            "rubric_hash": "abc123",
            "backend_id": "openai_compat",
            "model_name": "gpt-4o-mini",
            "evidence_quote": "90 days by default",
            "rationale": "Matches retrieved chunk.",
        }
        v_pass = JudgeVerdict(**base, verdict="PASS")  # type: ignore[arg-type]
        v_fail = JudgeVerdict(**base, verdict="FAIL")  # type: ignore[arg-type]
        assert v_pass.to_binary() == 1
        assert v_fail.to_binary() == 0

        v_scale = JudgeVerdict(**base, verdict="PASS", score=4)  # type: ignore[arg-type]
        assert v_scale.to_binary(pass_threshold=4) == 1
        assert v_scale.to_binary(pass_threshold=5) == 0

        v_pair = JudgeVerdict(**base, verdict="A")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="pairwise"):
            v_pair.to_binary()

        with pytest.raises(ValueError, match="score is None"):
            v_pass.to_binary(pass_threshold=4)

    def test_pairwise_and_report_models_frozen(self) -> None:
        verdict_kw = {
            "trace_id": "p_1",
            "rubric_id": "r_pair",
            "rubric_hash": "h",
            "backend_id": "b",
            "model_name": "m",
            "verdict": "A",
            "evidence_quote": "SELECT ...",
            "rationale": "More accurate",
        }
        v_fwd = JudgeVerdict(**verdict_kw)  # type: ignore[arg-type]
        v_swp = JudgeVerdict(**{**verdict_kw, "verdict": "B"})  # type: ignore[arg-type]
        pairwise = PairwiseResult(
            pair_id="p_1",
            rubric_id="r_pair",
            forward_verdict=v_fwd,
            swapped_verdict=v_swp,
            final_preference="A",
            is_order_consistent=True,
        )
        assert pairwise.is_order_consistent is True

        agreement = AgreementResult(
            metric="cohens_kappa",
            value=0.82,
            ci_low=0.71,
            ci_high=0.91,
            n_units=100,
            ci_level=0.95,
        )
        calibration = CalibrationReport(
            raw_pass_rate=0.75,
            calibrated_pass_rate=0.72,
            ci_low=0.64,
            ci_high=0.80,
            delta_se=0.04,
            tpr=0.90,
            tnr=0.85,
            youden_j=0.75,
            tp=45,
            fn=5,
            tn=34,
            fp=6,
            n_cal=90,
            n_target=200,
        )
        pos_bias = PositionBiasReport(
            n_pairs=50,
            consistent_a=20,
            consistent_b=15,
            consistent_tie=5,
            inconsistent=10,
            flip_rate=0.20,
            slot1_bias_rate=0.14,
            slot2_bias_rate=0.06,
            debiased_win_rate_a_consistent_only=0.50,
            debiased_win_rate_a_conservative=0.40,
        )
        verb_bias = VerbosityBiasReport(
            n_samples=100,
            spearman_rho=0.18,
            spearman_p=0.07,
        )
        pair_verb_bias = PairwiseVerbosityReport(
            n_consistent_pairs=40,
            spearman_rho=0.12,
            spearman_p=0.45,
            longer_candidate_win_rate=0.55,
        )

        for model in (pairwise, agreement, calibration, pos_bias, verb_bias, pair_verb_bias):
            with pytest.raises(ValidationError):
                setattr(model, next(iter(type(model).model_fields)), None)
