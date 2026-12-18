from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from calibrated_judge.schemas.verdict import (
    AgreementResult,
    CalibrationReport,
    PositionBiasReport,
)

EXIT_PASS: Literal[0] = 0
EXIT_APP_REGRESSION: Literal[1] = 1
EXIT_JUDGE_HEALTH_FAIL: Literal[2] = 2

_FLOAT_TOL = 1e-12


class GatePolicy(BaseModel):
    """Thresholds governing judge instrument health and calibrated app regression gates."""

    model_config = ConfigDict(frozen=True)

    min_kappa: float = 0.60
    min_youden_j: float = 0.30
    max_flip_rate: float | None = 0.15
    max_regression: float = 0.05
    min_pass_rate: float | None = None
    use_ci_upper_for_regression: bool = False
    max_unstable_boot_fraction: float = 0.05


class GateDecision(BaseModel):
    """Structured pass/fail outcome and exit code from evaluating a calibration gate."""

    model_config = ConfigDict(frozen=True)

    passed: bool
    exit_code: Literal[0, 1, 2]
    judge_healthy: bool
    app_passed: bool
    judge_failures: list[str] = Field(default_factory=list)
    app_failures: list[str] = Field(default_factory=list)
    failure_summary: str


def _fmt_rate(val: float | None) -> str:
    return f"{val:.3f}" if val is not None else "None"


def _build_diagnostics_line(
    report: CalibrationReport,
    agreement: AgreementResult | None,
    position_bias: PositionBiasReport | None,
) -> str:
    ci_str = (
        f"[{report.ci_low:.3f}, {report.ci_high:.3f}]"
        if report.ci_low is not None and report.ci_high is not None
        else "None"
    )
    parts = [
        f"raw_pass_rate={report.raw_pass_rate:.3f}",
        f"calibrated_pass_rate={_fmt_rate(report.calibrated_pass_rate)}",
        f"ci95={ci_str}",
        f"TPR={_fmt_rate(report.tpr)}",
        f"TNR={_fmt_rate(report.tnr)}",
        f"youden_j={_fmt_rate(report.youden_j)}",
        f"unstable_boot={report.unstable_boot_fraction:.3f}",
    ]
    if agreement is not None:
        parts.append(f"kappa={_fmt_rate(agreement.value)}")
    if position_bias is not None:
        parts.append(f"flip_rate={position_bias.flip_rate:.3f}")
    return "Diagnostics: " + ", ".join(parts)


def evaluate_gate(
    *,
    report: CalibrationReport,
    policy: GatePolicy | None = None,
    agreement: AgreementResult | None = None,
    position_bias: PositionBiasReport | None = None,
    baseline_pass_rate: float | None = None,
) -> GateDecision:
    """Evaluate judge instrument health first, then app pass-rate quality gate."""
    cfg = policy if policy is not None else GatePolicy()

    judge_failures: list[str] = []
    if "MISSING_CALIBRATION_CLASS" in report.warnings:
        judge_failures.append(
            "Calibration split is missing positive or negative human labels "
            "(MISSING_CALIBRATION_CLASS)."
        )
    if "UNIDENTIFIABLE_JUDGE" in report.warnings:
        judge_failures.append(
            "Judge is unidentifiable "
            f"(UNIDENTIFIABLE_JUDGE; youden_j={_fmt_rate(report.youden_j)})."
        )
    if report.calibrated_pass_rate is None and not (
        "MISSING_CALIBRATION_CLASS" in report.warnings
        or "UNIDENTIFIABLE_JUDGE" in report.warnings
    ):
        judge_failures.append("Calibrated pass rate is undefined (None).")

    if report.youden_j is None:
        if "MISSING_CALIBRATION_CLASS" not in report.warnings:
            judge_failures.append(
                f"Youden's J is None (required >= {cfg.min_youden_j:.3f})."
            )
    elif report.youden_j < cfg.min_youden_j - _FLOAT_TOL:
        judge_failures.append(
            f"Youden's J {report.youden_j:.3f} is below min_youden_j={cfg.min_youden_j:.3f}."
        )

    if report.unstable_boot_fraction > cfg.max_unstable_boot_fraction + _FLOAT_TOL:
        judge_failures.append(
            f"Unstable bootstrap fraction {report.unstable_boot_fraction:.3f} exceeds "
            f"max_unstable_boot_fraction={cfg.max_unstable_boot_fraction:.3f}."
        )

    if agreement is not None:
        if agreement.value is None:
            judge_failures.append(
                f"Agreement '{agreement.metric}' is None "
                f"(required >= {cfg.min_kappa:.3f}; warnings={agreement.warnings})."
            )
        elif agreement.value < cfg.min_kappa - _FLOAT_TOL:
            judge_failures.append(
                f"Agreement '{agreement.metric}' {agreement.value:.3f} is below "
                f"min_kappa={cfg.min_kappa:.3f}."
            )

    if (
        position_bias is not None
        and cfg.max_flip_rate is not None
        and position_bias.flip_rate > cfg.max_flip_rate + _FLOAT_TOL
    ):
        judge_failures.append(
            f"Pairwise position flip_rate {position_bias.flip_rate:.3f} exceeds "
            f"max_flip_rate={cfg.max_flip_rate:.3f}."
        )

    judge_healthy = len(judge_failures) == 0

    app_failures: list[str] = []
    if report.calibrated_pass_rate is not None:
        cal_rate = report.calibrated_pass_rate
        if baseline_pass_rate is not None:
            floor = baseline_pass_rate - cfg.max_regression
            if cfg.use_ci_upper_for_regression and report.ci_high is not None:
                if report.ci_high < floor - _FLOAT_TOL:
                    app_failures.append(
                        f"Calibrated 95% CI upper bound {report.ci_high:.3f} dropped below "
                        f"baseline - max_regression ({baseline_pass_rate:.3f} - "
                        f"{cfg.max_regression:.3f} = {floor:.3f})."
                    )
            elif cal_rate < floor - _FLOAT_TOL:
                app_failures.append(
                    f"Calibrated pass rate {cal_rate:.3f} dropped below "
                    f"baseline - max_regression ({baseline_pass_rate:.3f} - "
                    f"{cfg.max_regression:.3f} = {floor:.3f})."
                )

        if cfg.min_pass_rate is not None and cal_rate < cfg.min_pass_rate - _FLOAT_TOL:
            app_failures.append(
                f"Calibrated pass rate {cal_rate:.3f} is below "
                f"min_pass_rate={cfg.min_pass_rate:.3f}."
            )

    app_passed = (report.calibrated_pass_rate is not None) and (len(app_failures) == 0)

    if not judge_healthy:
        exit_code: Literal[0, 1, 2] = EXIT_JUDGE_HEALTH_FAIL
        passed = False
    elif not app_passed:
        exit_code = EXIT_APP_REGRESSION
        passed = False
    else:
        exit_code = EXIT_PASS
        passed = True

    diag_line = _build_diagnostics_line(report, agreement, position_bias)
    if passed:
        summary = (
            f"PASS (exit_code={EXIT_PASS}): judge health and app gates satisfied.\n"
            f"{diag_line}"
        )
    else:
        reason = "JUDGE_HEALTH_FAIL" if exit_code == EXIT_JUDGE_HEALTH_FAIL else "APP_REGRESSION"
        lines = [f"FAIL (exit_code={exit_code}: {reason})"]
        if judge_failures:
            lines.append("Judge health failures:")
            lines.extend(f"  - {msg}" for msg in judge_failures)
        if app_failures:
            lines.append("App quality failures:")
            lines.extend(f"  - {msg}" for msg in app_failures)
        lines.append(diag_line)
        summary = "\n".join(lines)

    return GateDecision(
        passed=passed,
        exit_code=exit_code,
        judge_healthy=judge_healthy,
        app_passed=app_passed,
        judge_failures=judge_failures,
        app_failures=app_failures,
        failure_summary=summary,
    )
