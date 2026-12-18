from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

import calibrated_judge.cli as cli_module
from calibrated_judge.backends.base import RawLLMResponse
from calibrated_judge.cli import app
from calibrated_judge.gates import assert_gate_from_file
from calibrated_judge.schemas import HumanLabel, PairwiseCandidate, PairwiseTrace

REPO_ROOT = Path(__file__).resolve().parents[2]
OMNIRAG_RUBRIC = REPO_ROOT / "rubrics" / "omnirag_faithfulness.yaml"
AUTOSWE_SCALE_RUBRIC = REPO_ROOT / "rubrics" / "autoswe_root_cause.yaml"

runner = CliRunner()


class _CLIFakeBackend:
    def __init__(
        self,
        *,
        backend_id: str,
        model_name: str,
        mode: str = "healthy",
    ) -> None:
        self.backend_id = backend_id
        self.model_name = model_name
        self.mode = mode
        self.call_count = 0

    async def generate_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        json_schema: dict[str, Any],
        temperature: float = 0.0,
    ) -> RawLLMResponse:
        self.call_count += 1
        if "Response B" in user_prompt:
            is_swapped = user_prompt.index("Beta answer") < user_prompt.index("Alpha answer")
            if self.mode == "biased_pair" and ("pair_0" in user_prompt or "pair_1" in user_prompt):
                verdict = "A"
            else:
                verdict = "B" if is_swapped else "A"
            return RawLLMResponse(
                raw_text=json.dumps(
                    {
                        "verdict": verdict,
                        "score": None,
                        "evidence_quote": "Shared chunk fact",
                        "rationale": "Pairwise verdict.",
                    }
                ),
                prompt_tokens=90,
                completion_tokens=20,
                latency_ms=10.0,
                backend_id=self.backend_id,
                model_name=self.model_name,
            )

        verdict = "FAIL"
        for idx in range(20):
            tag = f"trace_{idx:02d}"
            if tag in user_prompt:
                if self.mode == "healthy":
                    # Cal: 0..9 human PASS -> 9/10 PASS; 10..19 human FAIL -> 9/10 FAIL
                    verdict = "PASS" if (idx < 9 or idx == 19) else "FAIL"
                elif self.mode == "weak":
                    # Noisy judge: near-random agreement
                    verdict = "PASS" if idx % 2 == 0 else "FAIL"
                break
        for idx in range(10):
            tag = f"tgt_{idx:02d}"
            if tag in user_prompt:
                verdict = "PASS" if idx < 7 else "FAIL"
                break

        return RawLLMResponse(
            raw_text=json.dumps(
                {
                    "verdict": verdict,
                    "score": None,
                    "evidence_quote": "Retention is 90 days",
                    "rationale": "Grounded in retrieved chunk.",
                }
            ),
            prompt_tokens=120,
            completion_tokens=25,
            latency_ms=22.0,
            backend_id=self.backend_id,
            model_name=self.model_name,
        )

    async def aclose(self) -> None:
        return None


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n",
        encoding="utf-8",
    )


class TestCLI:
    def test_help_displays_commands(self) -> None:
        res = runner.invoke(app, ["--help"])
        assert res.exit_code == 0
        for cmd in ("run", "label", "calibrate", "benchmark", "gate"):
            assert cmd in res.output

    def test_end_to_end_run_calibrate_gate_and_benchmark(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        cal_traces_path = tmp_path / "cal_traces.jsonl"
        target_traces_path = tmp_path / "target_traces.jsonl"
        human_labels_path = tmp_path / "human_labels.jsonl"
        pair_traces_path = tmp_path / "pair_traces.jsonl"
        pair_rubric_path = tmp_path / "pair_rubric.yaml"

        cal_rows = [
            {
                "trace_id": f"trace_{i:02d}",
                "question": f"What is retention policy for trace_{i:02d}?",
                "retrieved_chunks": ["Retention is 90 days by default."],
                "final_answer": f"Retention is 90 days ({i}).",
            }
            for i in range(20)
        ]
        target_rows = [
            {
                "trace_id": f"tgt_{i:02d}",
                "question": f"Target question for tgt_{i:02d}?",
                "retrieved_chunks": ["Retention is 90 days by default."],
                "final_answer": f"Target answer {i}.",
            }
            for i in range(10)
        ]
        human_rows = [
            HumanLabel(
                trace_id=f"trace_{i:02d}",
                rubric_id="omnirag_faithfulness",
                label="PASS" if i < 10 else "FAIL",
            ).model_dump(mode="json")
            for i in range(20)
        ]
        pair_rows = [
            PairwiseTrace(
                pair_id=f"pair_{i}",
                source_app="omnirag",
                task_input={
                    "question": f"PQ {i}",
                    "retrieved_chunks": ["Shared chunk fact."],
                },
                candidate_a=PairwiseCandidate(
                    system_id="sys_a",
                    candidate_output={"final_answer": f"Alpha answer {i}"},
                ),
                candidate_b=PairwiseCandidate(
                    system_id="sys_b",
                    candidate_output={"final_answer": f"Beta answer {i}"},
                ),
            ).model_dump(mode="json")
            for i in range(4)
        ]
        pair_rubric_path.write_text(
            "\n".join(
                [
                    "rubric_id: omnirag_pairwise",
                    'version: "1.0.0"',
                    "source_app: omnirag",
                    "mode: pairwise",
                    "description: Compare two RAG answers.",
                    "criteria:",
                    "  - id: faith",
                    "    text: More grounded answer.",
                    "anchors:",
                    "  A: A is better.",
                    "  B: B is better.",
                    "  TIE: Tied.",
                    "input_fields:",
                    "  - question",
                    "  - retrieved_chunks",
                    "output_fields:",
                    "  - final_answer",
                ]
            )
            + "\n",
            encoding="utf-8",
        )

        _write_jsonl(cal_traces_path, cal_rows)
        _write_jsonl(target_traces_path, target_rows)
        _write_jsonl(human_labels_path, human_rows)
        _write_jsonl(pair_traces_path, pair_rows)

        created_backends: list[_CLIFakeBackend] = []

        def fake_build_backend(
            backend: str,
            *,
            model: str | None = None,
            rpm: int | None = None,
            rpd: int | None = None,
        ) -> _CLIFakeBackend:
            mode = "weak" if backend == "ollama" else "healthy"
            inst = _CLIFakeBackend(
                backend_id=backend,
                model_name=model or f"{backend}-fake",
                mode=mode,
            )
            created_backends.append(inst)
            return inst

        monkeypatch.setattr(cli_module, "_build_backend", fake_build_backend)

        cache_db = tmp_path / "judge_cache.db"
        cal_verdicts_path = tmp_path / "cal_verdicts.jsonl"
        target_verdicts_path = tmp_path / "target_verdicts.jsonl"
        pair_results_path = tmp_path / "pair_results.jsonl"

        # 1. cjudge run (calibration split)
        run_cal = runner.invoke(
            app,
            [
                "run",
                "--traces",
                str(cal_traces_path),
                "--rubric",
                str(OMNIRAG_RUBRIC),
                "--adapter",
                "omnirag",
                "--backend",
                "gemini",
                "--cache",
                str(cache_db),
                "--output",
                str(cal_verdicts_path),
            ],
        )
        assert run_cal.exit_code == 0, run_cal.output
        assert "Scored 20 trace(s)" in run_cal.output
        assert "cached: 0/20" in run_cal.output
        assert created_backends[-1].call_count == 20

        # Re-running hits SQLite cache with 0 backend calls
        run_cal_cached = runner.invoke(
            app,
            [
                "run",
                "--traces",
                str(cal_traces_path),
                "--rubric",
                str(OMNIRAG_RUBRIC),
                "--adapter",
                "omnirag",
                "--backend",
                "gemini",
                "--cache",
                str(cache_db),
                "--output",
                str(cal_verdicts_path),
            ],
        )
        assert run_cal_cached.exit_code == 0, run_cal_cached.output
        assert "cached: 20/20" in run_cal_cached.output
        assert created_backends[-1].call_count == 0

        # 2. cjudge run (target split) & pairwise run
        run_tgt = runner.invoke(
            app,
            [
                "run",
                "--traces",
                str(target_traces_path),
                "--rubric",
                str(OMNIRAG_RUBRIC),
                "--backend",
                "gemini",
                "--cache",
                str(cache_db),
                "--output",
                str(target_verdicts_path),
            ],
        )
        assert run_tgt.exit_code == 0, run_tgt.output
        assert "Scored 10 trace(s)" in run_tgt.output

        run_pair = runner.invoke(
            app,
            [
                "run",
                "--traces",
                str(pair_traces_path),
                "--rubric",
                str(pair_rubric_path),
                "--backend",
                "gemini",
                "--cache",
                str(cache_db),
                "--pairwise",
                "--output",
                str(pair_results_path),
            ],
        )
        assert run_pair.exit_code == 0, run_pair.output
        assert "Scored 4 pair(s)" in run_pair.output
        assert "flip rate: 0.0%" in run_pair.output

        # 3. cjudge calibrate -> report.json
        report_json_path = tmp_path / "report.json"
        cal_res = runner.invoke(
            app,
            [
                "calibrate",
                "--human-labels",
                str(human_labels_path),
                "--cal-verdicts",
                str(cal_verdicts_path),
                "--target-verdicts",
                str(target_verdicts_path),
                "--rubric",
                str(OMNIRAG_RUBRIC),
                "--pairwise-results",
                str(pair_results_path),
                "--n-boot",
                "500",
                "--seed",
                "42",
                "--output",
                str(report_json_path),
            ],
        )
        assert cal_res.exit_code == 0, cal_res.output
        assert "Calibration Summary" in cal_res.output
        assert report_json_path.is_file()

        bundle = json.loads(report_json_path.read_text(encoding="utf-8"))
        assert set(bundle.keys()) == {"calibration", "agreement", "alpha", "position_bias"}

        # Compatible with single-line pytest helper
        gate_decision = assert_gate_from_file(report_json_path, baseline_pass_rate=0.75)
        assert gate_decision.passed is True

        # 4. cjudge gate exit codes 0, 1, 2
        gate_pass = runner.invoke(
            app,
            [
                "gate",
                "--report",
                str(report_json_path),
                "--baseline-pass-rate",
                "0.75",
                "--max-regression",
                "0.05",
            ],
        )
        assert gate_pass.exit_code == 0, gate_pass.output

        gate_regress = runner.invoke(
            app,
            [
                "gate",
                "--report",
                str(report_json_path),
                "--baseline-pass-rate",
                "0.95",
                "--max-regression",
                "0.05",
            ],
        )
        assert gate_regress.exit_code == 1, gate_regress.output

        # Both app regression AND judge health fail -> exit code 2 takes precedence
        gate_health = runner.invoke(
            app,
            [
                "gate",
                "--report",
                str(report_json_path),
                "--baseline-pass-rate",
                "0.95",
                "--min-kappa",
                "0.95",
            ],
        )
        assert gate_health.exit_code == 2, gate_health.output

        # 5. cjudge benchmark (second weak judge + Markdown/JSON outputs)
        weak_cal_path = tmp_path / "weak_cal_verdicts.jsonl"
        run_weak = runner.invoke(
            app,
            [
                "run",
                "--traces",
                str(cal_traces_path),
                "--rubric",
                str(OMNIRAG_RUBRIC),
                "--backend",
                "ollama",
                "--cache",
                str(cache_db),
                "--output",
                str(weak_cal_path),
            ],
        )
        assert run_weak.exit_code == 0, run_weak.output

        bench_json = tmp_path / "benchmark.json"
        bench_md = tmp_path / "benchmark.md"
        bench_res = runner.invoke(
            app,
            [
                "benchmark",
                "--judge-run",
                f"gemini:flash={cal_verdicts_path}:{target_verdicts_path}:{pair_results_path}",
                "--judge-run",
                f"ollama:3b={weak_cal_path}",
                "--human-labels",
                str(human_labels_path),
                "--rubric",
                str(OMNIRAG_RUBRIC),
                "--n-boot",
                "400",
                "--seed",
                "42",
                "--output-json",
                str(bench_json),
                "--output-md",
                str(bench_md),
            ],
        )
        assert bench_res.exit_code == 0, bench_res.output
        assert "gemini:flash" in bench_res.output
        assert "ollama:3b" in bench_res.output
        assert bench_json.is_file()
        assert bench_md.is_file()

        bench_payload = json.loads(bench_json.read_text(encoding="utf-8"))
        assert bench_payload["rubric_id"] == "omnirag_faithfulness"
        assert len(bench_payload["rows"]) == 2
        assert "Judge" in bench_md.read_text(encoding="utf-8")

    def test_custom_adapter_flat_records(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        custom_rubric = tmp_path / "custom_rubric.yaml"
        custom_rubric.write_text(
            "\n".join(
                [
                    "rubric_id: custom_clarity",
                    'version: "1.0.0"',
                    "source_app: custom",
                    "mode: pointwise_binary",
                    "description: Check response clarity.",
                    "criteria:",
                    "  - id: clear",
                    "    text: Clear answer.",
                    "anchors:",
                    "  PASS: Clear.",
                    "  FAIL: Unclear.",
                    "input_fields:",
                    "  - prompt",
                    "output_fields:",
                    "  - reply",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        traces_path = tmp_path / "custom_traces.jsonl"
        _write_jsonl(
            traces_path,
            [
                {
                    "trace_id": "c_1",
                    "prompt": "Explain caching.",
                    "reply": "Retention is 90 days in cache.",
                }
            ],
        )

        monkeypatch.setattr(
            cli_module,
            "_build_backend",
            lambda backend, **kwargs: _CLIFakeBackend(
                backend_id=backend,
                model_name="custom-fake",
            ),
        )
        out_path = tmp_path / "custom_verdicts.jsonl"
        res = runner.invoke(
            app,
            [
                "run",
                "--traces",
                str(traces_path),
                "--rubric",
                str(custom_rubric),
                "--adapter",
                "custom",
                "--cache",
                ":memory:",
                "--output",
                str(out_path),
            ],
        )
        assert res.exit_code == 0, res.output
        assert "Scored 1 trace(s)" in res.output
        assert out_path.is_file()


class TestLabelCommand:
    def test_label_binary_omnirag_filters_fields_and_writes_utf8_no_bom(
        self,
        tmp_path: Path,
    ) -> None:
        traces_path = tmp_path / "omni_traces.jsonl"
        output_path = tmp_path / "human_labels.jsonl"
        _write_jsonl(
            traces_path,
            [
                {
                    "trace_id": "omni_01",
                    "question": "What is retention?",
                    "retrieved_chunks": ["Retention is 90 days."],
                    "final_answer": "Retention is 90 days.",
                    "citations": ["HIDDEN_CITATION_FIELD"],
                    "secret_meta": "HIDDEN_META_VALUE",
                },
                {
                    "trace_id": "omni_02",
                    "question": "Is export encrypted?",
                    "retrieved_chunks": ["Exports use AES-256."],
                    "final_answer": "Exports use RSA-4096.",
                    "citations": ["HIDDEN_CITATION_2"],
                },
                {
                    "trace_id": "omni_03",
                    "question": "Does it support SSO?",
                    "retrieved_chunks": ["SAML 2.0 is supported."],
                    "final_answer": "Yes, SAML 2.0 is supported.",
                },
            ],
        )

        # Covers: 'p' + default empty note, invalid retry + 'fail' + note, 'PASS' + note
        user_input = "p\n\ninvalid\nfail\nWrong algorithm\nPASS\nAccurate\n"
        res = runner.invoke(
            app,
            [
                "label",
                "--traces",
                str(traces_path),
                "--rubric",
                str(OMNIRAG_RUBRIC),
                "--adapter",
                "omnirag",
                "--annotator",
                "alice",
                "--output",
                str(output_path),
            ],
            input=user_input,
        )
        assert res.exit_code == 0, res.output
        assert "[1/3] omni_01" in res.output
        assert "[2/3] omni_02" in res.output
        assert "[3/3] omni_03" in res.output
        assert "Evaluate whether every factual claim" in res.output
        assert "What is retention?" in res.output
        assert "Retention is 90 days." in res.output
        assert "HIDDEN_CITATION_FIELD" not in res.output
        assert "HIDDEN_META_VALUE" not in res.output
        assert "HIDDEN_CITATION_2" not in res.output
        assert "Invalid input" in res.output

        raw_bytes = output_path.read_bytes()
        assert not raw_bytes.startswith(b"\xef\xbb\xbf")

        labels = [
            HumanLabel.model_validate_json(line)
            for line in raw_bytes.decode("utf-8").splitlines()
            if line.strip()
        ]
        assert len(labels) == 3
        actual = [
            (lbl.trace_id, lbl.label, lbl.score, lbl.notes, lbl.annotator_id)
            for lbl in labels
        ]
        assert actual == [
            ("omni_01", "PASS", None, "", "alice"),
            ("omni_02", "FAIL", None, "Wrong algorithm", "alice"),
            ("omni_03", "PASS", None, "Accurate", "alice"),
        ]
        assert all(lbl.rubric_id == "omnirag_faithfulness" for lbl in labels)

    def test_label_scale_threshold_auto_label_and_custom_default_adapter(
        self,
        tmp_path: Path,
    ) -> None:
        scale_rubric = tmp_path / "custom_scale.yaml"
        scale_rubric.write_text(
            "\n".join(
                [
                    "rubric_id: custom_scale",
                    'version: "1.0.0"',
                    "source_app: custom",
                    "mode: pointwise_scale",
                    "pass_threshold: 4",
                    "description: Score helpfulness from 1 to 5.",
                    "criteria:",
                    "  - id: helpful",
                    "    text: Directly answers prompt.",
                    "anchors:",
                    '  "1": "Useless"',
                    '  "2": "Poor"',
                    '  "3": "Borderline"',
                    '  "4": "Good"',
                    '  "5": "Excellent"',
                    "input_fields:",
                    "  - prompt",
                    "output_fields:",
                    "  - reply",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        traces_path = tmp_path / "scale_traces.jsonl"
        _write_jsonl(
            traces_path,
            [
                {"trace_id": "s_1", "prompt": "P1", "reply": "R1", "extra": "IGNORE_ME"},
                {"trace_id": "s_2", "prompt": "P2", "reply": "R2"},
                {"trace_id": "s_3", "prompt": "P3", "reply": "R3"},
            ],
        )
        output_path = tmp_path / "scale_labels.jsonl"

        # Covers: invalid 6 then 4 (>=4 => PASS), 3 (<4 => FAIL), 5 (>=4 => PASS)
        res = runner.invoke(
            app,
            [
                "label",
                "--traces",
                str(traces_path),
                "--rubric",
                str(scale_rubric),
                "--output",
                str(output_path),
            ],
            input="6\n4\nSolid\n3\nMissing detail\n5\n\n",
        )
        assert res.exit_code == 0, res.output
        assert "IGNORE_ME" not in res.output
        assert "Invalid input" in res.output

        labels = [
            HumanLabel.model_validate_json(line)
            for line in output_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert [(lbl.trace_id, lbl.score, lbl.label, lbl.annotator_id) for lbl in labels] == [
            ("s_1", 4, "PASS", "human_1"),
            ("s_2", 3, "FAIL", "human_1"),
            ("s_3", 5, "PASS", "human_1"),
        ]

        # Also check bundled pointwise_scale rubric with autoswe adapter
        swe_traces = tmp_path / "swe.jsonl"
        swe_out = tmp_path / "swe_labels.jsonl"
        _write_jsonl(
            swe_traces,
            [
                {
                    "trace_id": "swe_1",
                    "github_issue": "Fix bug",
                    "agent_steps": ["read file", "fixed root cause"],
                    "generated_patch": "HIDDEN_PATCH_DIFF",
                }
            ],
        )
        swe_res = runner.invoke(
            app,
            [
                "label",
                "--traces",
                str(swe_traces),
                "--rubric",
                str(AUTOSWE_SCALE_RUBRIC),
                "--adapter",
                "autoswe",
                "--output",
                str(swe_out),
            ],
            input="2\nGuessed blindly\n",
        )
        assert swe_res.exit_code == 0, swe_res.output
        assert "HIDDEN_PATCH_DIFF" not in swe_res.output
        swe_label = HumanLabel.model_validate_json(swe_out.read_text(encoding="utf-8").strip())
        assert swe_label.score == 2
        assert swe_label.label == "FAIL"

    def test_label_skip_and_quit_early_preserves_written_labels(
        self,
        tmp_path: Path,
    ) -> None:
        traces_path = tmp_path / "traces.jsonl"
        output_path = tmp_path / "labels.jsonl"
        _write_jsonl(
            traces_path,
            [
                {
                    "trace_id": f"t_{i}",
                    "question": f"Q{i}",
                    "retrieved_chunks": [f"Chunk {i}"],
                    "final_answer": f"Answer {i}",
                }
                for i in range(1, 5)
            ],
        )

        # Label t_1, skip t_2, quit at t_3 (t_4 never shown)
        res = runner.invoke(
            app,
            [
                "label",
                "--traces",
                str(traces_path),
                "--rubric",
                str(OMNIRAG_RUBRIC),
                "--adapter",
                "omnirag",
                "--output",
                str(output_path),
            ],
            input="p\nFirst item\ns\nq\n",
        )
        assert res.exit_code == 0, res.output
        assert "[1/4] t_1" in res.output
        assert "[2/4] t_2" in res.output
        assert "[3/4] t_3" in res.output
        assert "t_4" not in res.output
        assert "Stopped early" in res.output

        lines = [
            HumanLabel.model_validate_json(line)
            for line in output_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert len(lines) == 1
        assert lines[0].trace_id == "t_1"
        assert lines[0].label == "PASS"
        assert lines[0].notes == "First item"

    def test_label_resume_skips_already_labeled_ids(
        self,
        tmp_path: Path,
    ) -> None:
        traces_path = tmp_path / "traces.jsonl"
        output_path = tmp_path / "labels.jsonl"
        _write_jsonl(
            traces_path,
            [
                {
                    "trace_id": f"t_{i}",
                    "question": f"Q{i}",
                    "retrieved_chunks": [f"Chunk {i}"],
                    "final_answer": f"Answer {i}",
                }
                for i in range(1, 5)
            ],
        )
        # Pre-seed t_1 and t_3 WITHOUT a trailing newline to test safe append
        existing_1 = HumanLabel(
            trace_id="t_1",
            rubric_id="omnirag_faithfulness",
            label="PASS",
            notes="Pre-existing 1",
        ).model_dump_json()
        existing_3 = HumanLabel(
            trace_id="t_3",
            rubric_id="omnirag_faithfulness",
            label="FAIL",
            notes="Pre-existing 3",
        ).model_dump_json()
        output_path.write_text(f"{existing_1}\n{existing_3}", encoding="utf-8")

        res = runner.invoke(
            app,
            [
                "label",
                "--traces",
                str(traces_path),
                "--rubric",
                str(OMNIRAG_RUBRIC),
                "--adapter",
                "omnirag",
                "--output",
                str(output_path),
            ],
            input="f\nBad t_2\np\nGood t_4\n",
        )
        assert res.exit_code == 0, res.output
        assert "skipping 2 already-labeled trace(s)" in res.output
        assert "[1/2] t_2" in res.output
        assert "[2/2] t_4" in res.output
        assert "[1/2] t_1" not in res.output
        assert "t_3" not in res.output

        labels = [
            HumanLabel.model_validate_json(line)
            for line in output_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert [(lbl.trace_id, lbl.label, lbl.notes) for lbl in labels] == [
            ("t_1", "PASS", "Pre-existing 1"),
            ("t_3", "FAIL", "Pre-existing 3"),
            ("t_2", "FAIL", "Bad t_2"),
            ("t_4", "PASS", "Good t_4"),
        ]

        # Running again when all traces are labeled exits cleanly without prompting
        res_done = runner.invoke(
            app,
            [
                "label",
                "--traces",
                str(traces_path),
                "--rubric",
                str(OMNIRAG_RUBRIC),
                "--adapter",
                "omnirag",
                "--output",
                str(output_path),
            ],
        )
        assert res_done.exit_code == 0, res_done.output
        assert "already labeled" in res_done.output

    def test_label_rejects_pairwise_rubric(self, tmp_path: Path) -> None:
        pair_rubric = tmp_path / "pair.yaml"
        pair_rubric.write_text(
            "\n".join(
                [
                    "rubric_id: pair_r",
                    'version: "1.0.0"',
                    "source_app: custom",
                    "mode: pairwise",
                    "description: Pairwise.",
                    "criteria:",
                    "  - id: c1",
                    "    text: Better.",
                    "anchors:",
                    "  A: A",
                    "  B: B",
                    "  TIE: Tie",
                    "input_fields: [q]",
                    "output_fields: [a]",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        traces_path = tmp_path / "t.jsonl"
        _write_jsonl(traces_path, [{"trace_id": "x", "q": "Q", "a": "A"}])
        res = runner.invoke(
            app,
            [
                "label",
                "--traces",
                str(traces_path),
                "--rubric",
                str(pair_rubric),
                "--output",
                str(tmp_path / "out.jsonl"),
            ],
        )
        assert res.exit_code != 0
        assert "pointwise_binary or pointwise_scale" in res.output
