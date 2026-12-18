from __future__ import annotations

import json
from pathlib import Path

from calibrated_judge.gates.policy import GateDecision, GatePolicy, evaluate_gate
from calibrated_judge.schemas.verdict import (
    AgreementResult,
    CalibrationReport,
    PositionBiasReport,
)


def assert_calibrated_gate(
    *,
    report: CalibrationReport,
    policy: GatePolicy | None = None,
    agreement: AgreementResult | None = None,
    position_bias: PositionBiasReport | None = None,
    baseline_pass_rate: float | None = None,
) -> GateDecision:
    """Assert that a calibrated evaluation satisfies ``policy`` or raise ``AssertionError``."""
    decision = evaluate_gate(
        report=report,
        policy=policy,
        agreement=agreement,
        position_bias=position_bias,
        baseline_pass_rate=baseline_pass_rate,
    )
    if not decision.passed:
        ci_str = (
            f"[{report.ci_low:.3f}, {report.ci_high:.3f}]"
            if report.ci_low is not None and report.ci_high is not None
            else "None"
        )
        cal_str = (
            f"{report.calibrated_pass_rate:.3f}"
            if report.calibrated_pass_rate is not None
            else "None"
        )
        tpr_str = f"{report.tpr:.3f}" if report.tpr is not None else "None"
        tnr_str = f"{report.tnr:.3f}" if report.tnr is not None else "None"
        j_str = f"{report.youden_j:.3f}" if report.youden_j is not None else "None"
        kappa_str = (
            f"{agreement.value:.3f}"
            if agreement is not None and agreement.value is not None
            else "None"
        )
        raise AssertionError(
            f"{decision.failure_summary}\n"
            f"Summary: raw={report.raw_pass_rate:.3f}, calibrated={cal_str}, "
            f"ci_95={ci_str}, tpr={tpr_str}, tnr={tnr_str}, youden_j={j_str}, "
            f"kappa={kappa_str}"
        )
    return decision


def load_calibration_bundle(
    path: str | Path,
) -> tuple[CalibrationReport, AgreementResult | None, PositionBiasReport | None]:
    """Load a calibration JSON bundle emitted by ``cjudge calibrate``."""
    bundle_path = Path(path)
    raw_text = bundle_path.read_text(encoding="utf-8")
    try:
        payload = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in calibration bundle '{bundle_path}': {exc}") from exc

    if not isinstance(payload, dict) or "calibration" not in payload:
        raise ValueError(
            f"Calibration bundle '{bundle_path}' must be a JSON object with a 'calibration' key."
        )

    calibration = CalibrationReport.model_validate(payload["calibration"])
    raw_agreement = payload.get("agreement")
    agreement = (
        AgreementResult.model_validate(raw_agreement) if raw_agreement is not None else None
    )
    raw_bias = payload.get("position_bias")
    position_bias = (
        PositionBiasReport.model_validate(raw_bias) if raw_bias is not None else None
    )
    return calibration, agreement, position_bias


def assert_gate_from_file(
    path: str | Path,
    *,
    baseline_pass_rate: float | None = None,
    policy: GatePolicy | None = None,
) -> GateDecision:
    """Load a ``cjudge calibrate`` JSON artifact and enforce the calibrated gate inside pytest."""
    report, agreement, position_bias = load_calibration_bundle(path)
    return assert_calibrated_gate(
        report=report,
        policy=policy,
        agreement=agreement,
        position_bias=position_bias,
        baseline_pass_rate=baseline_pass_rate,
    )
