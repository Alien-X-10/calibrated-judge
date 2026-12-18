from __future__ import annotations

import asyncio
import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Annotated, Any, Literal, TypeVar

import numpy as np
import typer
from pydantic import BaseModel, ValidationError

from calibrated_judge.adapters import AutoSWEAdapter, OmniRAGAdapter, SQLDistillAdapter
from calibrated_judge.adapters.base import _deterministic_trace_id
from calibrated_judge.backends import JudgeBackend, load_backend
from calibrated_judge.engine import JudgeEngine, PairwiseEvaluator
from calibrated_judge.engine.prompts import _format_field_value
from calibrated_judge.gates import (
    GatePolicy,
    evaluate_gate,
    load_calibration_bundle,
)
from calibrated_judge.schemas import (
    EvalTrace,
    HumanLabel,
    JudgeVerdict,
    PairwiseResult,
    PairwiseTrace,
    RubricSpec,
    SourceApp,
)
from calibrated_judge.stats import (
    BenchmarkReport,
    JudgeBenchmarkRow,
    align_human_and_verdicts,
    analyze_position_bias,
    calibrate_pass_rate,
    cohens_kappa,
    krippendorffs_alpha,
    render_benchmark_markdown,
    summarize_judge_run,
)

app = typer.Typer(
    name="cjudge",
    help="Calibrated LLM-as-Judge evaluation CLI.",
    no_args_is_help=True,
)

AdapterName = Literal["omnirag", "autoswe", "sqldistill", "custom"]
BackendName = Literal["gemini", "gemini-flash", "groq", "ollama", "llama-server"]

ModelT = TypeVar("ModelT", bound=BaseModel)


def _load_jsonl_dicts(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise typer.BadParameter(
                    f"Invalid JSON on line {line_no} of '{path}': {exc}"
                ) from exc
            if not isinstance(parsed, dict):
                raise typer.BadParameter(
                    f"Expected JSON object on line {line_no} of '{path}', "
                    f"got {type(parsed).__name__}."
                )
            records.append(parsed)
    return records


def _load_jsonl_models(path: Path, model_cls: type[ModelT]) -> list[ModelT]:
    items: list[ModelT] = []
    for idx, record in enumerate(_load_jsonl_dicts(path), start=1):
        try:
            items.append(model_cls.model_validate(record))
        except ValidationError as exc:
            raise typer.BadParameter(
                f"Invalid {model_cls.__name__} record #{idx} in '{path}': {exc}"
            ) from exc
    return items


def _load_traces(
    path: Path,
    *,
    adapter_name: AdapterName,
    rubric: RubricSpec,
) -> list[EvalTrace]:
    if adapter_name == "omnirag":
        return OmniRAGAdapter().load_jsonl(path)
    if adapter_name == "autoswe":
        return AutoSWEAdapter().load_jsonl(path)
    if adapter_name == "sqldistill":
        return SQLDistillAdapter().load_jsonl(path)

    traces: list[EvalTrace] = []
    for idx, record in enumerate(_load_jsonl_dicts(path), start=1):
        if "task_input" in record and "candidate_output" in record:
            normalized = dict(record)
            normalized.setdefault("source_app", "custom")
            raw_id = normalized.get("trace_id")
            if not isinstance(raw_id, str) or not raw_id.strip():
                normalized["trace_id"] = _deterministic_trace_id("custom", record)
            try:
                traces.append(EvalTrace.model_validate(normalized))
            except ValidationError as exc:
                raise typer.BadParameter(
                    f"Invalid EvalTrace record #{idx} in '{path}': {exc}"
                ) from exc
            continue

        raw_id = record.get("trace_id")
        trace_id = (
            str(raw_id)
            if raw_id is not None and str(raw_id).strip()
            else _deterministic_trace_id("custom", record)
        )
        task_input = {key: record[key] for key in rubric.input_fields if key in record}
        candidate_output = {key: record[key] for key in rubric.output_fields if key in record}
        consumed = {"trace_id", *task_input.keys(), *candidate_output.keys()}
        metadata = {key: value for key, value in record.items() if key not in consumed}
        traces.append(
            EvalTrace(
                trace_id=trace_id,
                source_app="custom",
                task_input=task_input,
                candidate_output=candidate_output,
                metadata=metadata,
            )
        )
    return traces


def _load_pairwise_traces(
    path: Path,
    *,
    default_source_app: SourceApp,
) -> list[PairwiseTrace]:
    pairs: list[PairwiseTrace] = []
    for idx, record in enumerate(_load_jsonl_dicts(path), start=1):
        normalized = dict(record)
        normalized.setdefault("source_app", default_source_app)
        try:
            pairs.append(PairwiseTrace.model_validate(normalized))
        except ValidationError as exc:
            raise typer.BadParameter(
                f"Invalid PairwiseTrace record #{idx} in '{path}': {exc}"
            ) from exc
    return pairs


def _write_jsonl(path: Path, models: Sequence[BaseModel]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    content = "\n".join(item.model_dump_json() for item in models)
    if content:
        content += "\n"
    path.write_text(content, encoding="utf-8")


def _build_backend(
    backend: BackendName,
    *,
    model: str | None = None,
    rpm: int | None = None,
    rpd: int | None = None,
) -> JudgeBackend:
    """Construct the requested judge backend (injectable seam for tests)."""
    kwargs: dict[str, Any] = {}
    if model is not None:
        kwargs["model_name"] = model
    if rpm is not None:
        kwargs["rpm"] = rpm
    if rpd is not None:
        kwargs["rpd"] = rpd
    return load_backend(backend, **kwargs)


def _split_colon_paths(paths_part: str) -> list[str]:
    """Split colon-separated paths while preserving Windows drive prefixes (e.g. C:\\)."""
    parts: list[str] = []
    start = 0
    idx = 0
    length = len(paths_part)
    while idx < length:
        if paths_part[idx] == ":":
            is_drive_colon = (
                idx - start == 1
                and paths_part[start].isalpha()
                and idx + 1 < length
                and paths_part[idx + 1] in ("/", "\\")
            )
            if not is_drive_colon:
                parts.append(paths_part[start:idx])
                start = idx + 1
        idx += 1
    parts.append(paths_part[start:])
    return parts


def _parse_judge_run_spec(
    spec: str,
) -> tuple[str, Path, Path | None, Path | None]:
    label, sep, paths_part = spec.partition("=")
    if not sep or not label.strip() or not paths_part.strip():
        raise typer.BadParameter(
            f"Invalid --judge-run '{spec}'. Expected "
            "LABEL=CAL_VERDICTS_JSONL[:TARGET_VERDICTS_JSONL[:PAIRWISE_JSONL]]."
        )
    parts = _split_colon_paths(paths_part)
    if not (1 <= len(parts) <= 3) or not parts[0].strip():
        raise typer.BadParameter(
            f"Invalid --judge-run '{spec}'. Expected 1 to 3 colon-separated file paths."
        )
    cal_path = Path(parts[0].strip())
    target_path = Path(parts[1].strip()) if len(parts) >= 2 and parts[1].strip() else None
    pairwise_path = Path(parts[2].strip()) if len(parts) >= 3 and parts[2].strip() else None
    return label.strip(), cal_path, target_path, pairwise_path


async def _execute_pointwise_run(
    *,
    backend: JudgeBackend,
    traces: Sequence[EvalTrace],
    rubric: RubricSpec,
    cache_target: str | Path,
    concurrency: int,
) -> list[JudgeVerdict]:
    try:
        with JudgeEngine(
            backend=backend,
            cache_path=cache_target,
            max_concurrency=concurrency,
        ) as engine:
            return await engine.score_batch(traces, rubric)
    finally:
        await backend.aclose()


async def _execute_pairwise_run(
    *,
    backend: JudgeBackend,
    pairs: Sequence[PairwiseTrace],
    rubric: RubricSpec,
    cache_target: str | Path,
    concurrency: int,
) -> list[PairwiseResult]:
    try:
        with JudgeEngine(
            backend=backend,
            cache_path=cache_target,
            max_concurrency=concurrency,
        ) as engine:
            evaluator = PairwiseEvaluator(engine)
            return await evaluator.evaluate_batch(pairs, rubric)
    finally:
        await backend.aclose()


@app.command("run")
def run_command(
    traces: Annotated[
        Path,
        typer.Option("--traces", exists=True, dir_okay=False, help="Input JSONL traces path."),
    ],
    rubric: Annotated[
        Path,
        typer.Option("--rubric", exists=True, dir_okay=False, help="Rubric YAML file path."),
    ],
    adapter: Annotated[
        AdapterName | None,
        typer.Option(
            "--adapter",
            help="Trace adapter (defaults to rubric.source_app).",
        ),
    ] = None,
    backend: Annotated[
        BackendName,
        typer.Option("--backend", help="Judge LLM backend."),
    ] = "gemini",
    model: Annotated[
        str | None,
        typer.Option("--model", help="Optional model name override for the backend."),
    ] = None,
    cache: Annotated[
        str,
        typer.Option("--cache", help="SQLite verdict cache path (or ':memory:')."),
    ] = "eval_cache.db",
    rpm: Annotated[
        int | None,
        typer.Option("--rpm", min=1, help="Optional requests-per-minute cap."),
    ] = None,
    rpd: Annotated[
        int | None,
        typer.Option("--rpd", min=0, help="Optional requests-per-day cap."),
    ] = None,
    concurrency: Annotated[
        int,
        typer.Option("--concurrency", min=1, help="Maximum concurrent judge requests."),
    ] = 4,
    pairwise: Annotated[
        bool,
        typer.Option("--pairwise/--no-pairwise", help="Run dual-order pairwise evaluation."),
    ] = False,
    output: Annotated[
        Path | None,
        typer.Option("--output", help="Optional JSONL path to write verdicts or pairwise results."),
    ] = None,
) -> None:
    """Score pointwise or pairwise evaluation traces against a rubric."""
    rubric_spec = RubricSpec.from_yaml(rubric)
    resolved_adapter: AdapterName = adapter if adapter is not None else rubric_spec.source_app

    if pairwise and rubric_spec.mode != "pairwise":
        raise typer.BadParameter(
            f"--pairwise requires a rubric with mode='pairwise', got {rubric_spec.mode!r}."
        )
    if not pairwise and rubric_spec.mode == "pairwise":
        raise typer.BadParameter(
            "Rubric has mode='pairwise'; pass --pairwise to run pairwise evaluation."
        )

    cache_target: str | Path = ":memory:" if cache == ":memory:" else Path(cache)
    backend_obj = _build_backend(backend, model=model, rpm=rpm, rpd=rpd)

    if pairwise:
        pair_items = _load_pairwise_traces(traces, default_source_app=resolved_adapter)
        results = asyncio.run(
            _execute_pairwise_run(
                backend=backend_obj,
                pairs=pair_items,
                rubric=rubric_spec,
                cache_target=cache_target,
                concurrency=concurrency,
            )
        )
        if output is not None:
            _write_jsonl(output, results)

        all_verdicts = [v for r in results for v in (r.forward_verdict, r.swapped_verdict)]
        cached_count = sum(1 for v in all_verdicts if v.cached)
        p50_ms = (
            float(np.percentile([v.latency_ms for v in all_verdicts], 50))
            if all_verdicts
            else 0.0
        )
        flip_rate = analyze_position_bias(results).flip_rate if results else 0.0
        typer.echo(
            f"Scored {len(results)} pair(s) | cached verdicts: {cached_count}/{len(all_verdicts)} "
            f"| p50 latency: {p50_ms:.1f} ms | flip rate: {flip_rate:.1%}"
        )
        if output is not None:
            typer.echo(f"Wrote pairwise results to {output}")
        return

    trace_items = _load_traces(traces, adapter_name=resolved_adapter, rubric=rubric_spec)
    verdicts = asyncio.run(
        _execute_pointwise_run(
            backend=backend_obj,
            traces=trace_items,
            rubric=rubric_spec,
            cache_target=cache_target,
            concurrency=concurrency,
        )
    )
    if output is not None:
        _write_jsonl(output, verdicts)

    cached_count = sum(1 for v in verdicts if v.cached)
    p50_ms = (
        float(np.percentile([v.latency_ms for v in verdicts], 50))
        if verdicts
        else 0.0
    )
    pass_rate = (
        sum(v.to_binary(rubric_spec.pass_threshold) for v in verdicts) / len(verdicts)
        if verdicts
        else 0.0
    )
    typer.echo(
        f"Scored {len(verdicts)} trace(s) | cached: {cached_count}/{len(verdicts)} "
        f"| p50 latency: {p50_ms:.1f} ms | raw pass rate: {pass_rate:.1%}"
    )
    if output is not None:
        typer.echo(f"Wrote verdicts to {output}")


@app.command("calibrate")
def calibrate_command(
    human_labels: Annotated[
        Path,
        typer.Option(
            "--human-labels",
            exists=True,
            dir_okay=False,
            help="HumanLabel JSONL path.",
        ),
    ],
    cal_verdicts: Annotated[
        Path,
        typer.Option(
            "--cal-verdicts",
            exists=True,
            dir_okay=False,
            help="Calibration JudgeVerdict JSONL path.",
        ),
    ],
    target_verdicts: Annotated[
        Path | None,
        typer.Option(
            "--target-verdicts",
            exists=True,
            dir_okay=False,
            help="Optional target JudgeVerdict JSONL path (defaults to --cal-verdicts).",
        ),
    ] = None,
    rubric: Annotated[
        Path | None,
        typer.Option("--rubric", exists=True, dir_okay=False, help="Optional rubric YAML path."),
    ] = None,
    pass_threshold: Annotated[
        int | None,
        typer.Option("--pass-threshold", help="Optional integer score pass threshold."),
    ] = None,
    pairwise_results: Annotated[
        Path | None,
        typer.Option(
            "--pairwise-results",
            exists=True,
            dir_okay=False,
            help="Optional PairwiseResult JSONL path for position bias analysis.",
        ),
    ] = None,
    n_boot: Annotated[
        int,
        typer.Option("--n-boot", min=1, help="Bootstrap resamples for CIs."),
    ] = 3000,
    seed: Annotated[
        int,
        typer.Option("--seed", help="Random seed for bootstrap reproducibility."),
    ] = 42,
    output: Annotated[
        Path | None,
        typer.Option("--output", help="Optional output JSON bundle path for cjudge gate."),
    ] = None,
) -> None:
    """Calibrate judge pass rates against human labels and compute agreement/bias stats."""
    rubric_spec = RubricSpec.from_yaml(rubric) if rubric is not None else None
    human_items = _load_jsonl_models(human_labels, HumanLabel)
    cal_items = _load_jsonl_models(cal_verdicts, JudgeVerdict)
    if not cal_items:
        raise typer.BadParameter(f"No verdicts found in '{cal_verdicts}'.")

    target_items = (
        _load_jsonl_models(target_verdicts, JudgeVerdict)
        if target_verdicts is not None
        else cal_items
    )
    if not target_items:
        raise typer.BadParameter(f"No verdicts found in '{target_verdicts}'.")

    pair_items = (
        _load_jsonl_models(pairwise_results, PairwiseResult)
        if pairwise_results is not None
        else None
    )
    if pair_items is not None and not pair_items:
        raise typer.BadParameter(f"No pairwise results found in '{pairwise_results}'.")

    try:
        y_true_bin, y_pred_bin, y_true_scores, y_pred_scores = align_human_and_verdicts(
            human_items,
            cal_items,
            rubric=rubric_spec,
            pass_threshold=pass_threshold,
        )
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc

    threshold = (
        pass_threshold
        if pass_threshold is not None
        else (rubric_spec.pass_threshold if rubric_spec is not None else None)
    )
    target_bin = [v.to_binary(threshold) for v in target_items]

    use_scale = (
        rubric_spec is not None
        and rubric_spec.mode == "pointwise_scale"
        and y_true_scores is not None
        and y_pred_scores is not None
    )
    if use_scale:
        assert y_true_scores is not None and y_pred_scores is not None
        agreement = cohens_kappa(
            y_true_scores,
            y_pred_scores,
            weights="quadratic",
            n_boot=n_boot,
            seed=seed,
        )
        alpha = krippendorffs_alpha(
            [y_true_scores, y_pred_scores],
            level="ordinal",
            n_boot=n_boot,
            seed=seed,
        )
    else:
        agreement = cohens_kappa(
            y_true_bin,
            y_pred_bin,
            weights="none",
            n_boot=n_boot,
            seed=seed,
        )
        alpha = krippendorffs_alpha(
            [y_true_bin, y_pred_bin],
            level="nominal",
            n_boot=n_boot,
            seed=seed,
        )

    cal_report = calibrate_pass_rate(
        y_true_bin,
        y_pred_bin,
        target_bin,
        n_boot=n_boot,
        seed=seed,
    )
    bias_report = analyze_position_bias(pair_items) if pair_items is not None else None

    cal_str = (
        f"{cal_report.calibrated_pass_rate:.1%}"
        if cal_report.calibrated_pass_rate is not None
        else "None"
    )
    ci_str = (
        f"[{cal_report.ci_low:.1%}, {cal_report.ci_high:.1%}]"
        if cal_report.ci_low is not None and cal_report.ci_high is not None
        else "None"
    )
    kappa_str = f"{agreement.value:.3f}" if agreement.value is not None else "None"
    alpha_str = f"{alpha.value:.3f}" if alpha.value is not None else "None"
    tpr_str = f"{cal_report.tpr:.3f}" if cal_report.tpr is not None else "None"
    tnr_str = f"{cal_report.tnr:.3f}" if cal_report.tnr is not None else "None"
    j_str = f"{cal_report.youden_j:.3f}" if cal_report.youden_j is not None else "None"

    lines = [
        f"Calibration Summary (n_cal={cal_report.n_cal}, n_target={cal_report.n_target})",
        f"  Raw Pass Rate       : {cal_report.raw_pass_rate:.1%}",
        f"  Calibrated Pass Rate: {cal_str} (95% CI: {ci_str})",
        f"  TPR / TNR / Youden J: {tpr_str} / {tnr_str} / {j_str}",
        f"  {agreement.metric}  : {kappa_str}",
        f"  {alpha.metric}: {alpha_str}",
    ]
    if bias_report is not None:
        lines.append(
            f"  Position Flip Rate  : {bias_report.flip_rate:.1%} "
            f"(slot1_bias={bias_report.slot1_bias_rate:.1%}, n_pairs={bias_report.n_pairs})"
        )
    if cal_report.warnings:
        lines.append(f"  Warnings            : {', '.join(cal_report.warnings)}")
    typer.echo("\n".join(lines))

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        bundle = {
            "calibration": cal_report.model_dump(mode="json"),
            "agreement": agreement.model_dump(mode="json"),
            "alpha": alpha.model_dump(mode="json"),
            "position_bias": (
                bias_report.model_dump(mode="json") if bias_report is not None else None
            ),
        }
        output.write_text(json.dumps(bundle, indent=2) + "\n", encoding="utf-8")
        typer.echo(f"Wrote calibration bundle to {output}")


@app.command("benchmark")
def benchmark_command(
    judge_run: Annotated[
        list[str],
        typer.Option(
            "--judge-run",
            help="LABEL=CAL_VERDICTS_JSONL[:TARGET_VERDICTS_JSONL[:PAIRWISE_JSONL]]",
        ),
    ],
    human_labels: Annotated[
        Path,
        typer.Option(
            "--human-labels",
            exists=True,
            dir_okay=False,
            help="HumanLabel JSONL path.",
        ),
    ],
    rubric: Annotated[
        Path | None,
        typer.Option("--rubric", exists=True, dir_okay=False, help="Optional rubric YAML path."),
    ] = None,
    n_boot: Annotated[
        int,
        typer.Option("--n-boot", min=1, help="Bootstrap resamples for CIs."),
    ] = 3000,
    seed: Annotated[
        int,
        typer.Option("--seed", help="Random seed for bootstrap reproducibility."),
    ] = 42,
    output_json: Annotated[
        Path | None,
        typer.Option("--output-json", help="Optional path to save BenchmarkReport JSON."),
    ] = None,
    output_md: Annotated[
        Path | None,
        typer.Option("--output-md", help="Optional path to save Markdown comparison table."),
    ] = None,
) -> None:
    """Aggregate pre-scored verdict files across multiple judges into a comparison report."""
    if not judge_run:
        raise typer.BadParameter("At least one --judge-run option is required.")

    rubric_spec = RubricSpec.from_yaml(rubric) if rubric is not None else None
    human_items = _load_jsonl_models(human_labels, HumanLabel)

    rows: list[JudgeBenchmarkRow] = []
    inferred_rubric_id: str | None = rubric_spec.rubric_id if rubric_spec is not None else None

    for spec in judge_run:
        label, cal_path, target_path, pairwise_path = _parse_judge_run_spec(spec)
        if not cal_path.is_file():
            raise typer.BadParameter(f"Calibration verdicts file not found: '{cal_path}'.")
        cal_items = _load_jsonl_models(cal_path, JudgeVerdict)
        if not cal_items:
            raise typer.BadParameter(f"No calibration verdicts found in '{cal_path}'.")

        if inferred_rubric_id is None:
            inferred_rubric_id = cal_items[0].rubric_id

        target_items = None
        if target_path is not None:
            if not target_path.is_file():
                raise typer.BadParameter(f"Target verdicts file not found: '{target_path}'.")
            target_items = _load_jsonl_models(target_path, JudgeVerdict)

        pair_items = None
        if pairwise_path is not None:
            if not pairwise_path.is_file():
                raise typer.BadParameter(f"Pairwise results file not found: '{pairwise_path}'.")
            pair_items = _load_jsonl_models(pairwise_path, PairwiseResult)

        row = summarize_judge_run(
            judge_label=label,
            backend_id=cal_items[0].backend_id,
            model_name=cal_items[0].model_name,
            cal_verdicts=cal_items,
            human_labels=human_items,
            target_verdicts=target_items,
            pairwise_results=pair_items,
            rubric=rubric_spec,
            n_boot=n_boot,
            seed=seed,
        )
        rows.append(row)

    report = BenchmarkReport(
        rubric_id=inferred_rubric_id or (human_items[0].rubric_id if human_items else "unknown"),
        rows=rows,
    )
    markdown = render_benchmark_markdown(report)
    typer.echo(markdown)

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
        typer.echo(f"Wrote benchmark JSON to {output_json}")

    if output_md is not None:
        output_md.parent.mkdir(parents=True, exist_ok=True)
        output_md.write_text(markdown + "\n", encoding="utf-8")
        typer.echo(f"Wrote benchmark Markdown to {output_md}")


@app.command("gate")
def gate_command(
    report: Annotated[
        Path,
        typer.Option(
            "--report",
            exists=True,
            dir_okay=False,
            help="Calibration JSON bundle produced by 'cjudge calibrate'.",
        ),
    ],
    baseline_pass_rate: Annotated[
        float | None,
        typer.Option("--baseline-pass-rate", help="Baseline calibrated pass rate to compare."),
    ] = None,
    min_kappa: Annotated[
        float,
        typer.Option("--min-kappa", help="Minimum required judge-human Cohen's kappa."),
    ] = 0.60,
    min_youden_j: Annotated[
        float,
        typer.Option("--min-youden-j", help="Minimum required Youden's J (TPR + TNR - 1)."),
    ] = 0.30,
    max_flip_rate: Annotated[
        float | None,
        typer.Option("--max-flip-rate", help="Maximum allowed pairwise order flip rate."),
    ] = 0.15,
    max_regression: Annotated[
        float,
        typer.Option(
            "--max-regression",
            help="Maximum allowed drop below --baseline-pass-rate.",
        ),
    ] = 0.05,
    min_pass_rate: Annotated[
        float | None,
        typer.Option("--min-pass-rate", help="Optional absolute calibrated pass-rate floor."),
    ] = None,
    use_ci_upper: Annotated[
        bool,
        typer.Option(
            "--use-ci-upper/--no-use-ci-upper",
            help="Compare 95% CI upper bound against baseline - max_regression.",
        ),
    ] = False,
) -> None:
    """Enforce judge health and calibrated app regression gates (exits 0, 1, or 2)."""
    try:
        cal_report, agreement, position_bias = load_calibration_bundle(report)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc

    policy = GatePolicy(
        min_kappa=min_kappa,
        min_youden_j=min_youden_j,
        max_flip_rate=max_flip_rate,
        max_regression=max_regression,
        min_pass_rate=min_pass_rate,
        use_ci_upper_for_regression=use_ci_upper,
    )
    decision = evaluate_gate(
        report=cal_report,
        policy=policy,
        agreement=agreement,
        position_bias=position_bias,
        baseline_pass_rate=baseline_pass_rate,
    )
    typer.echo(decision.failure_summary)
    raise typer.Exit(code=decision.exit_code)


def _format_label_fields(
    payload: Mapping[str, Any],
    fields: Sequence[str],
    *,
    section_title: str,
) -> list[str]:
    lines = [f"{section_title}:"]
    if not fields:
        lines.append("  (none)")
        return lines
    for field in fields:
        rendered = (
            _format_field_value(payload[field])
            if field in payload
            else "[not provided]"
        )
        lines.append(f"  {field}:")
        for subline in rendered.splitlines() or [""]:
            lines.append(f"    {subline}")
    return lines


def _render_trace_for_labeling(
    trace: EvalTrace,
    rubric: RubricSpec,
    *,
    index: int,
    total: int,
) -> str:
    separator = "=" * 60
    divider = "-" * 60
    lines = [
        separator,
        f"[{index}/{total}] {trace.trace_id}",
        f"Rubric ({rubric.rubric_id}): {rubric.description.strip()}",
    ]
    if rubric.mode == "pointwise_scale" and rubric.pass_threshold is not None:
        lines.append(f"Scale: 1-5 (PASS >= {rubric.pass_threshold})")
    lines.append(divider)
    lines.extend(
        _format_label_fields(
            trace.task_input,
            rubric.input_fields,
            section_title="Input",
        )
    )
    lines.extend(
        _format_label_fields(
            trace.candidate_output,
            rubric.output_fields,
            section_title="Output",
        )
    )
    lines.append(divider)
    return "\n".join(lines)


def _prompt_for_human_decision(
    rubric: RubricSpec,
) -> tuple[Literal["PASS", "FAIL"] | None, int | None, Literal["label", "skip", "quit"]]:
    if rubric.mode == "pointwise_binary":
        while True:
            choice = (
                typer.prompt("Verdict ([p]ass / [f]ail / [s]kip / [q]uit)")
                .strip()
                .lower()
            )
            if choice in ("p", "pass"):
                return "PASS", None, "label"
            if choice in ("f", "fail"):
                return "FAIL", None, "label"
            if choice == "s":
                return None, None, "skip"
            if choice == "q":
                return None, None, "quit"
            typer.echo("Invalid input. Enter p/pass, f/fail, s (skip), or q (quit).")

    assert rubric.pass_threshold is not None
    while True:
        choice = (
            typer.prompt(f"Score (1-5, pass>={rubric.pass_threshold} / [s]kip / [q]uit)")
            .strip()
            .lower()
        )
        if choice == "s":
            return None, None, "skip"
        if choice == "q":
            return None, None, "quit"
        if choice in ("1", "2", "3", "4", "5"):
            score = int(choice)
            derived_label: Literal["PASS", "FAIL"] = (
                "PASS" if score >= rubric.pass_threshold else "FAIL"
            )
            return derived_label, score, "label"
        typer.echo("Invalid input. Enter an integer 1-5, s (skip), or q (quit).")


@app.command("label")
def label_command(
    traces: Annotated[
        Path,
        typer.Option("--traces", exists=True, dir_okay=False, help="Input JSONL traces path."),
    ],
    rubric: Annotated[
        Path,
        typer.Option("--rubric", exists=True, dir_okay=False, help="Rubric YAML file path."),
    ],
    output: Annotated[
        Path,
        typer.Option(
            "--output",
            dir_okay=False,
            help="Output JSONL path for HumanLabel records.",
        ),
    ],
    adapter: Annotated[
        AdapterName,
        typer.Option(
            "--adapter",
            help="Trace adapter (omnirag, autoswe, sqldistill, or custom).",
        ),
    ] = "custom",
    annotator: Annotated[
        str,
        typer.Option("--annotator", help="Annotator ID recorded on HumanLabel records."),
    ] = "human_1",
) -> None:
    """Interactively label evaluation traces and append HumanLabel records to JSONL."""
    if not annotator.strip():
        raise typer.BadParameter("--annotator must be non-empty.")

    try:
        rubric_spec = RubricSpec.from_yaml(rubric)
    except (ValueError, ValidationError) as exc:
        raise typer.BadParameter(str(exc)) from exc

    if rubric_spec.mode not in ("pointwise_binary", "pointwise_scale"):
        raise typer.BadParameter(
            f"'cjudge label' supports pointwise_binary or pointwise_scale rubrics, "
            f"got {rubric_spec.mode!r}."
        )

    try:
        trace_items = _load_traces(traces, adapter_name=adapter, rubric=rubric_spec)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc

    if not trace_items:
        typer.echo(f"No traces found in {traces}.")
        return

    labeled_ids: set[str] = set()
    needs_leading_newline = False
    if output.exists():
        existing_labels = _load_jsonl_models(output, HumanLabel)
        labeled_ids = {item.trace_id for item in existing_labels}
        if output.stat().st_size > 0:
            with output.open("rb") as check_fh:
                check_fh.seek(-1, os.SEEK_END)
                needs_leading_newline = check_fh.read(1) != b"\n"

    remaining_traces = [trace for trace in trace_items if trace.trace_id not in labeled_ids]
    if not remaining_traces:
        typer.echo(
            f"All {len(trace_items)} trace(s) already labeled in {output}; nothing to do."
        )
        return

    skipped_existing = len(trace_items) - len(remaining_traces)
    if skipped_existing > 0:
        typer.echo(
            f"Resuming: skipping {skipped_existing} already-labeled trace(s) from {output}."
        )

    labeled_count = 0
    skipped_count = 0
    quit_early = False
    out_fh = None
    try:
        total = len(remaining_traces)
        for idx, trace in enumerate(remaining_traces, start=1):
            typer.echo(
                _render_trace_for_labeling(trace, rubric_spec, index=idx, total=total)
            )
            label_val, score_val, action = _prompt_for_human_decision(rubric_spec)
            if action == "quit":
                quit_early = True
                break
            if action == "skip":
                skipped_count += 1
                continue

            notes = typer.prompt("Notes (optional)", default="", show_default=False).strip()
            human_label = HumanLabel(
                trace_id=trace.trace_id,
                rubric_id=rubric_spec.rubric_id,
                annotator_id=annotator,
                label=label_val,
                score=score_val,
                notes=notes,
            )
            if out_fh is None:
                output.parent.mkdir(parents=True, exist_ok=True)
                out_fh = output.open("a", encoding="utf-8", newline="\n")
                if needs_leading_newline:
                    out_fh.write("\n")
                    needs_leading_newline = False
            out_fh.write(human_label.model_dump_json() + "\n")
            out_fh.flush()
            labeled_count += 1
    finally:
        if out_fh is not None:
            out_fh.close()

    status = "Stopped early" if quit_early else "Completed labeling"
    typer.echo(
        f"{status}: labeled {labeled_count}, skipped {skipped_count}, "
        f"previously labeled {skipped_existing} -> {output}"
    )


def main() -> None:
    """CLI entry point."""
    app()
