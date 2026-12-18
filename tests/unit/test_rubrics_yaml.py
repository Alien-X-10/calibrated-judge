from __future__ import annotations

from pathlib import Path

import pytest

import calibrated_judge
from calibrated_judge.adapters import AutoSWEAdapter, OmniRAGAdapter, SQLDistillAdapter
from calibrated_judge.engine.prompts import build_verdict_json_schema, render_pointwise_prompts
from calibrated_judge.schemas import RubricSpec

REPO_ROOT = Path(__file__).resolve().parents[2]
RUBRICS_DIR = REPO_ROOT / "rubrics"
FIXTURES_DIR = REPO_ROOT / "tests" / "fixtures"

EXPECTED_RUBRICS: dict[str, tuple[str, str, int | None]] = {
    "omnirag_faithfulness.yaml": ("omnirag", "pointwise_binary", None),
    "omnirag_citations.yaml": ("omnirag", "pointwise_binary", None),
    "autoswe_root_cause.yaml": ("autoswe", "pointwise_scale", 4),
    "autoswe_patch_cleanliness.yaml": ("autoswe", "pointwise_binary", None),
    "sqldistill_unanswerable.yaml": ("sqldistill", "pointwise_binary", None),
}


class TestInitialRubricsYaml:
    def test_all_five_rubrics_load_with_unique_ids_and_valid_schemas(self) -> None:
        yaml_files = sorted(p.name for p in RUBRICS_DIR.glob("*.yaml"))
        assert yaml_files == sorted(EXPECTED_RUBRICS)

        seen_ids: set[str] = set()
        for filename, (expected_app, expected_mode, expected_threshold) in EXPECTED_RUBRICS.items():
            rubric = RubricSpec.from_yaml(RUBRICS_DIR / filename)
            assert rubric.source_app == expected_app
            assert rubric.mode == expected_mode
            assert rubric.pass_threshold == expected_threshold
            assert rubric.description.strip()
            assert len(rubric.criteria) >= 1
            assert all(c.id.strip() and c.text.strip() for c in rubric.criteria)
            assert rubric.rubric_id not in seen_ids
            seen_ids.add(rubric.rubric_id)

            schema = build_verdict_json_schema(rubric)
            assert schema["additionalProperties"] is False
            assert schema["required"] == ["verdict", "score", "evidence_quote", "rationale"]

    @pytest.mark.parametrize(
        ("rubric_file", "fixture_file", "adapter_cls"),
        [
            ("omnirag_faithfulness.yaml", "omnirag_sample.jsonl", OmniRAGAdapter),
            ("omnirag_citations.yaml", "omnirag_sample.jsonl", OmniRAGAdapter),
            ("autoswe_root_cause.yaml", "autoswe_sample.jsonl", AutoSWEAdapter),
            ("autoswe_patch_cleanliness.yaml", "autoswe_sample.jsonl", AutoSWEAdapter),
            ("sqldistill_unanswerable.yaml", "sqldistill_sample.jsonl", SQLDistillAdapter),
        ],
    )
    def test_rubrics_render_cleanly_against_fixture_traces(
        self,
        rubric_file: str,
        fixture_file: str,
        adapter_cls: type[OmniRAGAdapter | AutoSWEAdapter | SQLDistillAdapter],
    ) -> None:
        rubric = RubricSpec.from_yaml(RUBRICS_DIR / rubric_file)
        traces = adapter_cls().load_jsonl(FIXTURES_DIR / fixture_file)
        assert len(traces) >= 1
        for trace in traces:
            sys_prompt, usr_prompt = render_pointwise_prompts(trace, rubric)
            assert rubric.rubric_id in usr_prompt
            assert sys_prompt.strip()

    def test_top_level_package_reexports(self) -> None:
        expected_symbols = [
            "JudgeEngine",
            "PairwiseEvaluator",
            "RubricSpec",
            "EvalTrace",
            "PairwiseTrace",
            "HumanLabel",
            "JudgeVerdict",
            "PairwiseResult",
            "load_backend",
            "OmniRAGAdapter",
            "AutoSWEAdapter",
            "SQLDistillAdapter",
            "calibrate_pass_rate",
            "cohens_kappa",
            "krippendorffs_alpha",
            "analyze_position_bias",
            "analyze_pointwise_verbosity",
            "analyze_pairwise_verbosity",
        ]
        for name in expected_symbols:
            assert hasattr(calibrated_judge, name), f"Missing top-level export: {name}"
