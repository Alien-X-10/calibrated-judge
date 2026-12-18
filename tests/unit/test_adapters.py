from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from calibrated_judge.adapters import (
    AutoSWEAdapter,
    OmniRAGAdapter,
    SQLDistillAdapter,
    TraceAdapter,
)
from calibrated_judge.adapters.base import _extract_field
from calibrated_judge.schemas import estimate_tokens

FIXTURES_DIR = Path(__file__).resolve().parents[1] / "fixtures"


class TestExtractFieldHelper:
    def test_priority_order_field_map_then_canonical_then_aliases(self) -> None:
        record = {
            "custom_q": "from_field_map",
            "question": "from_canonical",
            "query": "from_alias",
        }
        val, key = _extract_field(
            record,
            "question",
            aliases=("query",),
            field_map={"question": "custom_q"},
            required=True,
        )
        assert val == "from_field_map"
        assert key == "custom_q"

        val2, key2 = _extract_field(
            {"question": "from_canonical", "query": "from_alias"},
            "question",
            aliases=("query",),
            field_map=None,
            required=True,
        )
        assert val2 == "from_canonical"
        assert key2 == "question"

        val3, key3 = _extract_field(
            {"query": "from_alias"},
            "question",
            aliases=("query",),
            field_map=None,
            required=True,
        )
        assert val3 == "from_alias"
        assert key3 == "query"

    def test_required_and_optional_missing(self) -> None:
        with pytest.raises(ValueError, match="Missing required field 'question'"):
            _extract_field({}, "question", aliases=("query",), field_map=None, required=True)

        val, key = _extract_field(
            {}, "citations", aliases=(), field_map=None, required=False
        )
        assert val is None
        assert key is None


class TestFixtureLoading:
    def test_adapters_conform_to_protocol(self) -> None:
        assert isinstance(OmniRAGAdapter(), TraceAdapter)
        assert isinstance(AutoSWEAdapter(), TraceAdapter)
        assert isinstance(SQLDistillAdapter(), TraceAdapter)

    def test_load_omnirag_fixture(self) -> None:
        adapter = OmniRAGAdapter()
        traces = adapter.load_jsonl(FIXTURES_DIR / "omnirag_sample.jsonl")
        assert len(traces) == 3

        first = traces[0]
        assert first.trace_id == "omni_001"
        assert first.source_app == "omnirag"
        assert set(first.task_input) == {"question", "retrieved_chunks"}
        assert set(first.candidate_output) == {"final_answer", "citations"}
        assert first.metadata == {"retriever_top_k": 5, "latency_ms": 412.5}
        assert first.output_token_count == estimate_tokens(first.candidate_output)
        assert first.output_token_count > 0

        second = traces[1]
        assert second.trace_id == "omni_002"
        assert "citations" not in second.candidate_output
        assert second.metadata == {"domain": "retrieval", "split": "dev"}

        third = traces[2]
        assert third.trace_id.startswith("omnirag_")
        assert len(third.trace_id) == len("omnirag_") + 12
        assert "namespaces" in third.task_input["question"]
        assert len(third.task_input["retrieved_chunks"]) == 1
        assert third.candidate_output["final_answer"].startswith("Yes, OmniRAG")
        assert third.metadata == {"pipeline_version": "v2.3"}

    def test_load_autoswe_fixture(self) -> None:
        adapter = AutoSWEAdapter()
        traces = adapter.load_jsonl(FIXTURES_DIR / "autoswe_sample.jsonl")
        assert len(traces) == 3

        first = traces[0]
        assert first.trace_id == "swe_001"
        assert first.source_app == "autoswe"
        assert set(first.task_input) == {"github_issue", "repo_context"}
        assert set(first.candidate_output) == {"agent_steps", "generated_patch"}
        assert first.metadata == {"repo": "acme/bench", "base_commit": "a1b2c3d"}

        second = traces[1]
        assert "repo_context" not in second.task_input
        assert second.metadata == {"language": "python", "passed_local_tests": True}

        third = traces[2]
        assert third.trace_id.startswith("autoswe_")
        assert len(third.trace_id) == len("autoswe_") + 12
        assert "OAuth redirect" in third.task_input["github_issue"]
        assert len(third.candidate_output["agent_steps"]) == 1
        assert "auth/redirect.py" in third.candidate_output["generated_patch"]
        assert third.metadata == {"model": "claude-sonnet", "attempts": 2}

    def test_load_sqldistill_fixture(self) -> None:
        adapter = SQLDistillAdapter()
        traces = adapter.load_jsonl(FIXTURES_DIR / "sqldistill_sample.jsonl")
        assert len(traces) == 3

        first = traces[0]
        assert first.trace_id == "sql_001"
        assert first.source_app == "sqldistill"
        assert set(first.task_input) == {"ddl", "question"}
        assert set(first.candidate_output) == {"reasoning", "sql"}
        assert first.metadata == {"dialect": "postgres", "difficulty": "easy"}

        third = traces[2]
        assert third.trace_id.startswith("sqldistill_")
        assert len(third.trace_id) == len("sqldistill_") + 12
        assert "CREATE TABLE events" in third.task_input["ddl"]
        assert "distinct active users" in third.task_input["question"]
        assert "COUNT(DISTINCT user_id)" in third.candidate_output["reasoning"]
        assert "SELECT COUNT(DISTINCT user_id)" in third.candidate_output["sql"]
        assert third.metadata == {"execution_match": True}


class TestAdapterAliasesFieldMapAndMetadata:
    def test_all_omnirag_aliases(self) -> None:
        adapter = OmniRAGAdapter()
        trace = adapter.from_record(
            {
                "query": "Q?",
                "chunks": ["chunk 1"],
                "answer": "A.",
                "extra_tag": "v1",
            }
        )
        assert trace.task_input == {"question": "Q?", "retrieved_chunks": ["chunk 1"]}
        assert trace.candidate_output == {"final_answer": "A."}
        assert trace.metadata == {"extra_tag": "v1"}

    def test_all_autoswe_aliases(self) -> None:
        adapter = AutoSWEAdapter()
        trace = adapter.from_record(
            {
                "issue": "Fix bug",
                "steps": ["step 1"],
                "patch": "diff",
            }
        )
        assert trace.task_input == {"github_issue": "Fix bug"}
        assert trace.candidate_output == {
            "agent_steps": ["step 1"],
            "generated_patch": "diff",
        }

    def test_all_sqldistill_aliases(self) -> None:
        adapter = SQLDistillAdapter()
        trace = adapter.from_record(
            {
                "schema": "CREATE TABLE t (id INT);",
                "query": "Count rows",
                "thought": "Use COUNT(*)",
                "query_sql": "SELECT COUNT(*) FROM t;",
            }
        )
        assert trace.task_input == {
            "ddl": "CREATE TABLE t (id INT);",
            "question": "Count rows",
        }
        assert trace.candidate_output == {
            "reasoning": "Use COUNT(*)",
            "sql": "SELECT COUNT(*) FROM t;",
        }

    def test_field_map_overrides_and_metadata_preservation(self) -> None:
        adapter = OmniRAGAdapter(field_map={"question": "init_prompt"})
        record = {
            "custom_id": "override_99",
            "prompt": "Overridden question",
            "question": "Ignored canonical question",
            "docs": ["doc a"],
            "out": "Custom answer",
            "experiment": "ablation_2",
        }
        trace = adapter.from_record(
            record,
            field_map={
                "trace_id": "custom_id",
                "question": "prompt",
                "retrieved_chunks": "docs",
                "final_answer": "out",
            },
        )
        assert trace.trace_id == "override_99"
        assert trace.task_input == {
            "question": "Overridden question",
            "retrieved_chunks": ["doc a"],
        }
        assert trace.candidate_output == {"final_answer": "Custom answer"}
        # Unmapped keys including the unused canonical 'question' remain in metadata
        assert trace.metadata == {
            "question": "Ignored canonical question",
            "experiment": "ablation_2",
        }

    def test_deterministic_trace_id_matches_sha256_prefix(self) -> None:
        adapter = SQLDistillAdapter()
        rec_a = {
            "ddl": "CREATE TABLE t (x INT);",
            "question": "Get x",
            "reasoning": "Select x",
            "sql": "SELECT x FROM t;",
            "seed": 7,
        }
        rec_b = {
            "seed": 7,
            "sql": "SELECT x FROM t;",
            "reasoning": "Select x",
            "question": "Get x",
            "ddl": "CREATE TABLE t (x INT);",
        }
        trace_a = adapter.from_record(rec_a)
        trace_b = adapter.from_record(rec_b)
        expected_hex = hashlib.sha256(
            json.dumps(rec_a, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()[:12]

        assert trace_a.trace_id == f"sqldistill_{expected_hex}"
        assert trace_a.trace_id == trace_b.trace_id
        assert trace_a.metadata == {"seed": 7}

    def test_missing_required_field_raises_value_error(self) -> None:
        adapter = AutoSWEAdapter()
        with pytest.raises(ValueError, match="generated_patch"):
            adapter.from_record({"github_issue": "Bug", "agent_steps": ["s1"]})

    def test_load_jsonl_rejects_malformed_lines(self, tmp_path: Path) -> None:
        bad_json = tmp_path / "bad.jsonl"
        bad_json.write_text(
            '{"question": "Q", "retrieved_chunks": ["c"], "final_answer": "A"}\n{not json\n',
            encoding="utf-8",
        )
        adapter = OmniRAGAdapter()
        with pytest.raises(ValueError, match="Invalid JSON on line 2"):
            adapter.load_jsonl(bad_json)

        non_obj = tmp_path / "list.jsonl"
        non_obj.write_text('["not", "an", "object"]\n', encoding="utf-8")
        with pytest.raises(ValueError, match="Expected JSON object on line 1"):
            adapter.load_jsonl(non_obj)
