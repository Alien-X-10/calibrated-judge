from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from calibrated_judge.backends.base import BackendError
from calibrated_judge.engine.pairwise import PairwiseEvaluator
from calibrated_judge.engine.runner import JudgeEngine
from calibrated_judge.schemas.rubric import RubricSpec
from calibrated_judge.schemas.trace import EvalTrace, HumanLabel, PairwiseTrace
from calibrated_judge.schemas.verdict import JudgeVerdict, PairwiseResult
from calibrated_judge.stats.agreement import cohens_kappa, krippendorffs_alpha
from calibrated_judge.stats.bias import analyze_position_bias
from calibrated_judge.stats.calibration import calibrate_pass_rate


class JudgeBenchmarkRow(BaseModel):
    """Benchmark metrics summary for a single judge backend/model configuration."""

    model_config = ConfigDict(frozen=True)

    judge_label: str
    backend_id: str
    model_name: str
    n_total: int
    n_scored: int
    n_errors: int
    error_rate: float
    kappa: float | None = None
    kappa_ci_low: float | None = None
    kappa_ci_high: float | None = None
    alpha: float | None = None
    tpr: float | None = None
    tnr: float | None = None
    youden_j: float | None = None
    raw_pass_rate: float | None = None
    calibrated_pass_rate: float | None = None
    calibrated_ci_low: float | None = None
    calibrated_ci_high: float | None = None
    flip_rate: float | None = None
    slot1_bias_rate: float | None = None
    quote_grounded_rate: float
    p50_latency_ms: float
    p95_latency_ms: float
    total_prompt_tokens: int
    total_completion_tokens: int
    warnings: list[str] = Field(default_factory=list)


class BenchmarkReport(BaseModel):
    """Multi-judge comparison report for a single evaluation rubric."""

    model_config = ConfigDict(frozen=True)

    rubric_id: str
    rows: list[JudgeBenchmarkRow]


def _human_label_to_binary(human_label: HumanLabel, pass_threshold: int | None) -> int:
    if pass_threshold is not None:
        if human_label.score is not None:
            return 1 if human_label.score >= pass_threshold else 0
        if human_label.label is not None:
            return 1 if human_label.label == "PASS" else 0
        raise ValueError(f"HumanLabel {human_label.trace_id!r} lacks both score and label.")
    if human_label.label is not None:
        return 1 if human_label.label == "PASS" else 0
    raise ValueError(
        f"HumanLabel {human_label.trace_id!r} has only numeric score={human_label.score}; "
        "pass_threshold or a pointwise_scale rubric is required to binarize."
    )


def align_human_and_verdicts(
    human_labels: Sequence[HumanLabel],
    verdicts: Sequence[JudgeVerdict],
    *,
    rubric: RubricSpec | None = None,
    pass_threshold: int | None = None,
) -> tuple[list[int], list[int], list[int] | None, list[int] | None]:
    """Inner-join human labels and judge verdicts by ``trace_id`` in sorted order."""
    human_by_id = {label.trace_id: label for label in human_labels}
    verdict_by_id = {verdict.trace_id: verdict for verdict in verdicts}
    overlapping_ids = sorted(human_by_id.keys() & verdict_by_id.keys())
    if not overlapping_ids:
        raise ValueError("No overlapping trace_ids between human_labels and verdicts.")

    threshold = (
        pass_threshold
        if pass_threshold is not None
        else (rubric.pass_threshold if rubric is not None else None)
    )

    paired = [(human_by_id[tid], verdict_by_id[tid]) for tid in overlapping_ids]
    y_true_bin = [_human_label_to_binary(human, threshold) for human, _ in paired]
    y_pred_bin = [verdict.to_binary(threshold) for _, verdict in paired]

    y_true_scores: list[int] | None = None
    if all(human.score is not None for human, _ in paired):
        y_true_scores = [int(human.score) for human, _ in paired if human.score is not None]

    y_pred_scores: list[int] | None = None
    if all(verdict.score is not None for _, verdict in paired):
        y_pred_scores = [
            int(verdict.score) for _, verdict in paired if verdict.score is not None
        ]

    return y_true_bin, y_pred_bin, y_true_scores, y_pred_scores


def summarize_judge_run(
    *,
    judge_label: str,
    backend_id: str,
    model_name: str,
    cal_verdicts: Sequence[JudgeVerdict],
    human_labels: Sequence[HumanLabel],
    target_verdicts: Sequence[JudgeVerdict] | None = None,
    pairwise_results: Sequence[PairwiseResult] | None = None,
    rubric: RubricSpec | None = None,
    n_errors: int = 0,
    n_boot: int = 3000,
    seed: int = 42,
) -> JudgeBenchmarkRow:
    """Compute agreement, calibration, bias, grounding, latency, and token metrics for one judge."""
    if n_errors < 0:
        raise ValueError(f"n_errors must be >= 0, got {n_errors}.")

    all_verdicts: list[JudgeVerdict] = list(cal_verdicts)
    if target_verdicts is not None:
        all_verdicts.extend(target_verdicts)
    if pairwise_results is not None:
        for pair_res in pairwise_results:
            all_verdicts.append(pair_res.forward_verdict)
            all_verdicts.append(pair_res.swapped_verdict)

    n_scored = len(all_verdicts)
    n_total = n_scored + n_errors
    error_rate = (n_errors / n_total) if n_total > 0 else 0.0

    if n_scored > 0:
        latencies = np.asarray([v.latency_ms for v in all_verdicts], dtype=np.float64)
        p50_latency_ms = float(np.percentile(latencies, 50))
        p95_latency_ms = float(np.percentile(latencies, 95))
        quote_grounded_rate = sum(1 for v in all_verdicts if v.quote_grounded) / n_scored
        total_prompt_tokens = sum(v.prompt_tokens for v in all_verdicts)
        total_completion_tokens = sum(v.completion_tokens for v in all_verdicts)
    else:
        p50_latency_ms = 0.0
        p95_latency_ms = 0.0
        quote_grounded_rate = 0.0
        total_prompt_tokens = 0
        total_completion_tokens = 0

    warnings: list[str] = []

    kappa: float | None = None
    kappa_ci_low: float | None = None
    kappa_ci_high: float | None = None
    alpha: float | None = None
    tpr: float | None = None
    tnr: float | None = None
    youden_j: float | None = None
    raw_pass_rate: float | None = None
    calibrated_pass_rate: float | None = None
    calibrated_ci_low: float | None = None
    calibrated_ci_high: float | None = None

    if len(cal_verdicts) == 0:
        if n_errors == 0:
            raise ValueError("cal_verdicts must be non-empty when n_errors == 0.")
        warnings.append("NO_CALIBRATION_VERDICTS")
    else:
        y_true_bin, y_pred_bin, y_true_scores, y_pred_scores = align_human_and_verdicts(
            human_labels,
            cal_verdicts,
            rubric=rubric,
        )

        use_scale = (
            rubric is not None
            and rubric.mode == "pointwise_scale"
            and y_true_scores is not None
            and y_pred_scores is not None
        )
        if use_scale:
            assert y_true_scores is not None and y_pred_scores is not None
            kappa_res = cohens_kappa(
                y_true_scores,
                y_pred_scores,
                weights="quadratic",
                n_boot=n_boot,
                seed=seed,
            )
            alpha_res = krippendorffs_alpha(
                [y_true_scores, y_pred_scores],
                level="ordinal",
                n_boot=n_boot,
                seed=seed,
            )
        else:
            kappa_res = cohens_kappa(
                y_true_bin,
                y_pred_bin,
                weights="none",
                n_boot=n_boot,
                seed=seed,
            )
            alpha_res = krippendorffs_alpha(
                [y_true_bin, y_pred_bin],
                level="nominal",
                n_boot=n_boot,
                seed=seed,
            )

        kappa = kappa_res.value
        kappa_ci_low = kappa_res.ci_low
        kappa_ci_high = kappa_res.ci_high
        alpha = alpha_res.value
        warnings.extend(kappa_res.warnings)
        warnings.extend(alpha_res.warnings)

        threshold = rubric.pass_threshold if rubric is not None else None
        if target_verdicts is not None:
            if len(target_verdicts) == 0:
                warnings.append("NO_TARGET_VERDICTS")
                target_bin: list[int] | None = None
            else:
                target_bin = [v.to_binary(threshold) for v in target_verdicts]
        else:
            target_bin = [v.to_binary(threshold) for v in cal_verdicts]

        if target_bin is not None:
            cal_report = calibrate_pass_rate(
                y_true_bin,
                y_pred_bin,
                target_bin,
                n_boot=n_boot,
                seed=seed,
            )
            tpr = cal_report.tpr
            tnr = cal_report.tnr
            youden_j = cal_report.youden_j
            raw_pass_rate = cal_report.raw_pass_rate
            calibrated_pass_rate = cal_report.calibrated_pass_rate
            calibrated_ci_low = cal_report.ci_low
            calibrated_ci_high = cal_report.ci_high
            warnings.extend(cal_report.warnings)

    flip_rate: float | None = None
    slot1_bias_rate: float | None = None
    if pairwise_results is not None:
        if len(pairwise_results) > 0:
            bias_report = analyze_position_bias(pairwise_results)
            flip_rate = bias_report.flip_rate
            slot1_bias_rate = bias_report.slot1_bias_rate
        else:
            warnings.append("NO_PAIRWISE_RESULTS")

    dedup_warnings = list(dict.fromkeys(warnings))
    return JudgeBenchmarkRow(
        judge_label=judge_label,
        backend_id=backend_id,
        model_name=model_name,
        n_total=n_total,
        n_scored=n_scored,
        n_errors=n_errors,
        error_rate=error_rate,
        kappa=kappa,
        kappa_ci_low=kappa_ci_low,
        kappa_ci_high=kappa_ci_high,
        alpha=alpha,
        tpr=tpr,
        tnr=tnr,
        youden_j=youden_j,
        raw_pass_rate=raw_pass_rate,
        calibrated_pass_rate=calibrated_pass_rate,
        calibrated_ci_low=calibrated_ci_low,
        calibrated_ci_high=calibrated_ci_high,
        flip_rate=flip_rate,
        slot1_bias_rate=slot1_bias_rate,
        quote_grounded_rate=quote_grounded_rate,
        p50_latency_ms=p50_latency_ms,
        p95_latency_ms=p95_latency_ms,
        total_prompt_tokens=total_prompt_tokens,
        total_completion_tokens=total_completion_tokens,
        warnings=dedup_warnings,
    )


async def _score_pointwise_fault_tolerant(
    engine: JudgeEngine,
    traces: Sequence[EvalTrace],
    rubric: RubricSpec,
) -> tuple[list[JudgeVerdict], int]:
    if not traces:
        return [], 0

    semaphore = asyncio.Semaphore(engine.max_concurrency)
    slots: list[JudgeVerdict | None] = [None] * len(traces)
    error_flags: list[bool] = [False] * len(traces)

    async def _run(idx: int, trace: EvalTrace) -> None:
        async with semaphore:
            try:
                slots[idx] = await engine.score_one(trace, rubric)
            except (ValueError, BackendError):
                error_flags[idx] = True

    await asyncio.gather(*(_run(idx, trace) for idx, trace in enumerate(traces)))
    verdicts = [item for item in slots if item is not None]
    return verdicts, sum(1 for failed in error_flags if failed)


async def _score_pairwise_fault_tolerant(
    engine: JudgeEngine,
    pairs: Sequence[PairwiseTrace],
    pairwise_rubric: RubricSpec,
) -> tuple[list[PairwiseResult], int]:
    if not pairs:
        return [], 0

    evaluator = PairwiseEvaluator(engine)
    semaphore = asyncio.Semaphore(engine.max_concurrency)
    slots: list[PairwiseResult | None] = [None] * len(pairs)
    error_flags: list[bool] = [False] * len(pairs)

    async def _run(idx: int, pair: PairwiseTrace) -> None:
        async with semaphore:
            try:
                slots[idx] = await evaluator.evaluate_one(pair, pairwise_rubric)
            except (ValueError, BackendError):
                error_flags[idx] = True

    await asyncio.gather(*(_run(idx, pair) for idx, pair in enumerate(pairs)))
    results = [item for item in slots if item is not None]
    return results, sum(1 for failed in error_flags if failed)


async def benchmark_judges(
    *,
    engines: Mapping[str, JudgeEngine],
    rubric: RubricSpec,
    cal_traces: Sequence[EvalTrace],
    human_labels: Sequence[HumanLabel],
    target_traces: Sequence[EvalTrace] | None = None,
    pairwise_traces: Sequence[PairwiseTrace] | None = None,
    pairwise_rubric: RubricSpec | None = None,
    n_boot: int = 3000,
    seed: int = 42,
) -> BenchmarkReport:
    """Benchmark multiple judge engines sequentially with per-trace error isolation."""
    if not engines:
        raise ValueError("engines must be non-empty.")
    if not cal_traces:
        raise ValueError("cal_traces must be non-empty.")
    if rubric.mode not in ("pointwise_binary", "pointwise_scale"):
        raise ValueError(
            "benchmark_judges requires a pointwise rubric ('pointwise_binary' or "
            f"'pointwise_scale'), got {rubric.mode!r}."
        )
    if pairwise_traces is not None and len(pairwise_traces) > 0:
        if pairwise_rubric is None:
            raise ValueError("pairwise_rubric is required when pairwise_traces is provided.")
        if pairwise_rubric.mode != "pairwise":
            raise ValueError(
                "pairwise_rubric.mode must be 'pairwise', "
                f"got {pairwise_rubric.mode!r}."
            )

    rows: list[JudgeBenchmarkRow] = []
    for judge_label, engine in engines.items():
        cal_verdicts, cal_errors = await _score_pointwise_fault_tolerant(
            engine, cal_traces, rubric
        )
        total_errors = cal_errors

        target_verdicts: list[JudgeVerdict] | None = None
        if target_traces is not None and len(target_traces) > 0:
            target_verdicts, target_errors = await _score_pointwise_fault_tolerant(
                engine, target_traces, rubric
            )
            total_errors += target_errors

        pairwise_results: list[PairwiseResult] | None = None
        if pairwise_traces is not None and len(pairwise_traces) > 0:
            assert pairwise_rubric is not None
            pairwise_results, pair_errors = await _score_pairwise_fault_tolerant(
                engine, pairwise_traces, pairwise_rubric
            )
            total_errors += pair_errors

        row = summarize_judge_run(
            judge_label=judge_label,
            backend_id=engine.backend.backend_id,
            model_name=engine.backend.model_name,
            cal_verdicts=cal_verdicts,
            human_labels=human_labels,
            target_verdicts=target_verdicts,
            pairwise_results=pairwise_results,
            rubric=rubric,
            n_errors=total_errors,
            n_boot=n_boot,
            seed=seed,
        )
        rows.append(row)

    return BenchmarkReport(rubric_id=rubric.rubric_id, rows=rows)


def _fmt_float(value: float | None, decimals: int = 3) -> str:
    if value is None:
        return "-"
    return f"{value:.{decimals}f}"


def _fmt_pct(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{value:.1%}"


def _fmt_kappa(row: JudgeBenchmarkRow) -> str:
    if row.kappa is None:
        return "-"
    if row.kappa_ci_low is not None and row.kappa_ci_high is not None:
        return f"{row.kappa:.3f} [{row.kappa_ci_low:.3f}, {row.kappa_ci_high:.3f}]"
    return f"{row.kappa:.3f}"


def _fmt_calibrated_pass_rate(row: JudgeBenchmarkRow) -> str:
    if row.calibrated_pass_rate is None:
        return "-"
    if row.calibrated_ci_low is not None and row.calibrated_ci_high is not None:
        return (
            f"{row.calibrated_pass_rate:.1%} "
            f"[{row.calibrated_ci_low:.1%}, {row.calibrated_ci_high:.1%}]"
        )
    return f"{row.calibrated_pass_rate:.1%}"


def render_benchmark_markdown(report: BenchmarkReport) -> str:
    """Render a GitHub-flavored Markdown comparison table for a ``BenchmarkReport``."""
    headers = (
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
    )
    lines = [
        f"### Benchmark Report: `{report.rubric_id}`",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]

    for row in report.rows:
        escaped_label = row.judge_label.replace("|", "\\|")
        cells = (
            escaped_label,
            _fmt_kappa(row),
            _fmt_float(row.alpha),
            _fmt_float(row.youden_j),
            _fmt_pct(row.flip_rate),
            _fmt_calibrated_pass_rate(row),
            _fmt_pct(row.quote_grounded_rate),
            f"{row.p50_latency_ms:.1f}",
            f"{row.total_prompt_tokens}/{row.total_completion_tokens}",
            _fmt_pct(row.error_rate),
        )
        lines.append("| " + " | ".join(cells) + " |")

    return "\n".join(lines)
