from __future__ import annotations

import logging

import pytest

from calibrated_judge.engine.prompts import (
    PROMPT_VERSION,
    build_verdict_json_schema,
    extract_json_text,
    render_pairwise_prompts,
    render_pointwise_prompts,
    render_repair_prompt,
)
from calibrated_judge.schemas import (
    CriterionItem,
    EvalTrace,
    PairwiseCandidate,
    PairwiseTrace,
    RubricSpec,
)


def _binary_rubric() -> RubricSpec:
    return RubricSpec(
        rubric_id="omni_faith_test",
        version="1.0.0",
        source_app="omnirag",
        mode="pointwise_binary",
        description="Verify final_answer is grounded in retrieved_chunks.",
        criteria=[
            CriterionItem(id="grounding", text="All facts appear in retrieved_chunks."),
        ],
        anchors={
            "PASS": "Fully grounded.",
            "FAIL": "Contains unsupported claim.",
        },
        input_fields=["question", "retrieved_chunks"],
        output_fields=["final_answer", "citations"],
    )


def _scale_rubric() -> RubricSpec:
    return RubricSpec(
        rubric_id="swe_diag_test",
        version="1.0.0",
        source_app="autoswe",
        mode="pointwise_scale",
        pass_threshold=4,
        description="Rate diagnostic quality from 1 to 5.",
        criteria=[
            CriterionItem(id="diag", text="Identifies root cause."),
        ],
        anchors={
            "1": "Blind guessing.",
            "2": "Weak guess.",
            "3": "Partial.",
            "4": "Solid diagnosis.",
            "5": "Exact diagnosis.",
        },
        input_fields=["github_issue"],
        output_fields=["agent_steps"],
    )


def _pairwise_rubric() -> RubricSpec:
    return RubricSpec(
        rubric_id="sql_pair_test",
        version="1.0.0",
        source_app="sqldistill",
        mode="pairwise",
        description="Compare two candidate SQL queries against the DDL and question.",
        criteria=[
            CriterionItem(id="accuracy", text="Matches schema and question intent."),
        ],
        anchors={
            "A": "Response A is more accurate.",
            "B": "Response B is more accurate.",
            "TIE": "Both responses are equally accurate.",
        },
        input_fields=["ddl", "question"],
        output_fields=["reasoning", "sql"],
    )


class TestJsonSchemaBuilder:
    def test_prompt_version_is_v1(self) -> None:
        assert PROMPT_VERSION == "v1"

    def test_build_schema_pointwise_binary(self) -> None:
        schema = build_verdict_json_schema(_binary_rubric())
        assert schema["type"] == "object"
        assert schema["additionalProperties"] is False
        assert schema["required"] == ["verdict", "score", "evidence_quote", "rationale"]
        assert schema["properties"]["verdict"]["enum"] == ["PASS", "FAIL"]
        assert schema["properties"]["score"]["type"] == ["integer", "null"]

    def test_build_schema_pointwise_scale(self) -> None:
        schema = build_verdict_json_schema(_scale_rubric())
        assert schema["additionalProperties"] is False
        assert schema["required"] == ["verdict", "score", "evidence_quote", "rationale"]
        assert schema["properties"]["verdict"]["enum"] == ["PASS", "FAIL"]
        assert schema["properties"]["score"]["type"] == "integer"
        assert schema["properties"]["score"]["minimum"] == 1
        assert schema["properties"]["score"]["maximum"] == 5

    def test_build_schema_pairwise(self) -> None:
        schema = build_verdict_json_schema(_pairwise_rubric())
        assert schema["additionalProperties"] is False
        assert schema["required"] == ["verdict", "score", "evidence_quote", "rationale"]
        assert schema["properties"]["verdict"]["enum"] == ["A", "B", "TIE"]
        assert schema["properties"]["score"]["type"] == ["integer", "null"]


class TestPromptRendering:
    def test_render_pointwise_prompts_deterministic_and_handles_missing_optional(
        self,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        rubric = _binary_rubric()
        trace = EvalTrace(
            trace_id="omni_missing_opt",
            source_app="omnirag",
            task_input={
                "question": "What is the retention?",
                "retrieved_chunks": ["Logs are retained for 90 days."],
                "ignored_extra_input": "SHOULD_NOT_APPEAR",
            },
            candidate_output={
                "final_answer": "Logs are kept for 90 days.",
                "ignored_extra_output": "ALSO_IGNORED",
            },
        )
        with caplog.at_level(logging.WARNING):
            sys1, usr1 = render_pointwise_prompts(trace, rubric)
        sys2, usr2 = render_pointwise_prompts(trace, rubric)

        assert sys1 == sys2
        assert usr1 == usr2
        assert "verbosity" in sys1.lower() or "length" in sys1.lower()
        assert "evidence_quote" in sys1
        assert "omni_faith_test" in usr1
        assert "What is the retention?" in usr1
        assert "[0] Logs are retained for 90 days." in usr1
        assert "### citations\n[not provided]" in usr1
        assert "SHOULD_NOT_APPEAR" not in usr1
        assert "ALSO_IGNORED" not in usr1
        assert "missing configured Candidate Output field 'citations'" in caplog.text

    def test_render_pointwise_rejects_pairwise_rubric(self) -> None:
        trace = EvalTrace(
            trace_id="t1",
            source_app="sqldistill",
            task_input={"ddl": "CREATE TABLE t (id INT);", "question": "Q"},
            candidate_output={"reasoning": "R", "sql": "SELECT 1;"},
        )
        with pytest.raises(ValueError, match="pointwise_binary"):
            render_pointwise_prompts(trace, _pairwise_rubric())

    def test_render_pairwise_swaps_candidates_and_hides_system_ids(self) -> None:
        rubric = _pairwise_rubric()
        pair = PairwiseTrace(
            pair_id="pair_1",
            source_app="sqldistill",
            task_input={
                "ddl": "CREATE TABLE users (id INT, name TEXT);",
                "question": "List user names.",
            },
            candidate_a=PairwiseCandidate(
                system_id="SECRET_ALPHA_MODEL_V9",
                candidate_output={
                    "reasoning": "Select name directly from users.",
                    "sql": "SELECT name FROM users;",
                },
            ),
            candidate_b=PairwiseCandidate(
                system_id="SECRET_BETA_MODEL_X2",
                candidate_output={
                    "reasoning": "Select everything.",
                    "sql": "SELECT * FROM users;",
                },
            ),
            human_preference="A",
        )

        fwd_sys, fwd_usr = render_pairwise_prompts(pair, rubric, swap_order=False)
        swp_sys, swp_usr = render_pairwise_prompts(pair, rubric, swap_order=True)

        assert fwd_sys == swp_sys
        for text in (fwd_sys, fwd_usr, swp_sys, swp_usr):
            assert "SECRET_ALPHA_MODEL_V9" not in text
            assert "SECRET_BETA_MODEL_X2" not in text

        # Forward: Response A has candidate_a, Response B has candidate_b
        fwd_a_idx = fwd_usr.index("## Response A")
        fwd_b_idx = fwd_usr.index("## Response B")
        assert fwd_a_idx < fwd_usr.index("SELECT name FROM users;") < fwd_b_idx
        assert fwd_b_idx < fwd_usr.index("SELECT * FROM users;")

        # Swapped: Response A has candidate_b, Response B has candidate_a
        swp_a_idx = swp_usr.index("## Response A")
        swp_b_idx = swp_usr.index("## Response B")
        assert swp_a_idx < swp_usr.index("SELECT * FROM users;") < swp_b_idx
        assert swp_b_idx < swp_usr.index("SELECT name FROM users;")

    def test_render_pairwise_rejects_pointwise_rubric(self) -> None:
        pair = PairwiseTrace(
            pair_id="p1",
            source_app="omnirag",
            task_input={},
            candidate_a=PairwiseCandidate(system_id="a", candidate_output={}),
            candidate_b=PairwiseCandidate(system_id="b", candidate_output={}),
        )
        with pytest.raises(ValueError, match="pairwise"):
            render_pairwise_prompts(pair, _binary_rubric())

    def test_render_repair_prompt_contains_error_and_context(self) -> None:
        repaired = render_repair_prompt(
            "## Task Input\nQuestion",
            '{"verdict": "MAYBE"}',
            "Invalid verdict 'MAYBE'",
        )
        assert "Invalid verdict 'MAYBE'" in repaired
        assert '{"verdict": "MAYBE"}' in repaired
        assert "## Task Input\nQuestion" in repaired
        assert "ONLY a single valid JSON object" in repaired


class TestExtractJsonText:
    def test_strips_markdown_json_fence_and_prose(self) -> None:
        raw = (
            "Sure! Here is my evaluation:\n"
            "```json\n"
            '{"verdict": "PASS", "score": null, "evidence_quote": "90 days", '
            '"rationale": "Exact match."}\n'
            "```\n"
            "Let me know if you need anything else."
        )
        extracted = extract_json_text(raw)
        assert extracted.startswith("{")
        assert extracted.endswith("}")
        assert '"verdict": "PASS"' in extracted

    def test_extracts_outermost_json_with_braces_in_strings_and_leading_prose(self) -> None:
        raw = (
            "<think>Checking {incomplete brace and {foo} note</think>\n"
            'Result: {"verdict": "FAIL", "score": 2, '
            '"evidence_quote": "def f(): { return 1 }", '
            '"rationale": "Uses {braces} improperly."} trailing text'
        )
        extracted = extract_json_text(raw)
        assert extracted == (
            '{"verdict": "FAIL", "score": 2, '
            '"evidence_quote": "def f(): { return 1 }", '
            '"rationale": "Uses {braces} improperly."}'
        )

    def test_preserves_malformed_json_inside_fence_for_error_reporting(self) -> None:
        raw = '```json\n{"verdict": "PASS", \n```'
        assert extract_json_text(raw) == '{"verdict": "PASS",'
        assert extract_json_text("   ") == ""
