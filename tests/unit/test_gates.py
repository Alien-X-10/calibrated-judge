from __future__ import annotations

import json
from pathlib import Path

import pytest

from calibrated_judge.gates import (
    EXIT_APP_REGRESSION,
    EXIT_JUDGE_HEALTH_FAIL,
    EXIT_PASS,
    GatePolicy,
    assert_calibrated_gate,
    assert_gate_from_file,
    evaluate_gate,
    load_calibration_bundle,
)
from calibrated_judge.schemas import AgreementResult, CalibrationReport, PositionBiasReport


def _healthy_report(
    *,
    raw_pass_rate: float = 0.80,
    calibrated_pass_rate: float | None = 0.78,
    ci_low: float | None = 0.71,
    ci_high: float | None = 0.85,
    tpr: float | None = 0.90,
    tnr: float | None = 0.85,
    youden_j: float | None = 0.75,
    unstable_boot_fraction: float = 0.0,
    warnings: list[str] | None = None,
) -> CalibrationReport:
    return CalibrationReport(
        raw_pass_rate=raw_pass_rate,
        calibrated_pass_rate=calibrated_pass_rate,
        ci_low=ci_low,
        ci_high=ci_high,
        delta_se=0.035 if calibrated_pass_rate is not None else None,
        tpr=tpr,
        tnr=tnr,
        youden_j=youden_j,
        tp=18,
        fn=2,
        tn=17,
        fp=3,
        n_cal=40,
        n_target=100,
        unstable_boot_fraction=unstable_boot_fraction,
        warnings=warnings or [],
    )


def _agreement(value: float | None = 0.75) -> AgreementResult:
    return AgreementResult(
        metric="cohens_kappa",
        value=value,
        ci_low=(value - 0.1) if value is not None else None,
        ci_high=(value + 0.1) if value is not None else None,
        n_units=40,
        ci_level=0.95,
    )


def _bias(flip_rate: float = 0.05) -> PositionBiasReport:
    return PositionBiasReport(
        n_pairs=20,
        consistent_a=10,
        consistent_b=8,
        consistent_tie=1,
        inconsistent=round(flip_rate * 20),
        flip_rate=flip_rate,
        slot1_bias_rate=1.0 if flip_rate > 0 else 0.0,
        slot2_bias_rate=0.0,
        debiased_win_rate_a_consistent_only=0.52,
        debiased_win_rate_a_conservative=0.50,
    )


class TestEvaluateGate:
    def test_healthy_passing_run_returns_exit_zero(self) -> None:
        decision = evaluate_gate(
            report=_healthy_report(calibrated_pass_rate=0.76),
            policy=GatePolicy(min_kappa=0.60, min_youden_j=0.30, max_flip_rate=0.15),
            agreement=_agreement(0.75),
            position_bias=_bias(0.05),
            baseline_pass_rate=0.80,
        )
        assert decision.passed is True
        assert decision.exit_code == EXIT_PASS == 0
        assert decision.judge_healthy is True
        assert decision.app_passed is True
        assert decision.judge_failures == []
        assert decision.app_failures == []

        # Exact boundary: 0.80 - 0.05 = 0.75 should still pass without float precision error
        boundary = evaluate_gate(
            report=_healthy_report(calibrated_pass_rate=0.75),
            policy=GatePolicy(max_regression=0.05),
            agreement=_agreement(0.60),
            position_bias=_bias(0.15),
            baseline_pass_rate=0.80,
        )
        assert boundary.passed is True
        assert boundary.exit_code == EXIT_PASS

    def test_app_regression_returns_exit_one_and_respects_ci_upper(self) -> None:
        # Calibrated pass rate 0.70 < baseline 0.80 - 0.05 = 0.75 -> EXIT_APP_REGRESSION (1)
        report = _healthy_report(
            calibrated_pass_rate=0.70,
            ci_low=0.62,
            ci_high=0.78,
        )
        decision = evaluate_gate(
            report=report,
            policy=GatePolicy(max_regression=0.05, use_ci_upper_for_regression=False),
            agreement=_agreement(0.75),
            baseline_pass_rate=0.80,
        )
        assert decision.passed is False
        assert decision.exit_code == EXIT_APP_REGRESSION == 1
        assert decision.judge_healthy is True
        assert decision.app_passed is False
        assert len(decision.app_failures) == 1

        # With use_ci_upper_for_regression=True, ci_high=0.78 >= 0.75 overlaps -> PASS (0)
        ci_overlap_decision = evaluate_gate(
            report=report,
            policy=GatePolicy(max_regression=0.05, use_ci_upper_for_regression=True),
            agreement=_agreement(0.75),
            baseline_pass_rate=0.80,
        )
        assert ci_overlap_decision.passed is True
        assert ci_overlap_decision.exit_code == EXIT_PASS

        # When ci_high=0.72 < 0.75 even with use_ci_upper_for_regression=True -> FAIL (1)
        clear_drop_report = _healthy_report(
            calibrated_pass_rate=0.64,
            ci_low=0.56,
            ci_high=0.72,
        )
        ci_fail_decision = evaluate_gate(
            report=clear_drop_report,
            policy=GatePolicy(max_regression=0.05, use_ci_upper_for_regression=True),
            agreement=_agreement(0.75),
            baseline_pass_rate=0.80,
        )
        assert ci_fail_decision.passed is False
        assert ci_fail_decision.exit_code == EXIT_APP_REGRESSION

        # Absolute min_pass_rate floor also returns exit code 1
        floor_fail = evaluate_gate(
            report=_healthy_report(calibrated_pass_rate=0.68),
            policy=GatePolicy(min_pass_rate=0.70),
            agreement=_agreement(0.75),
        )
        assert floor_fail.exit_code == EXIT_APP_REGRESSION

    def test_judge_health_failures_return_exit_two_and_override_exit_one(self) -> None:
        # 1. Low kappa
        low_kappa = evaluate_gate(
            report=_healthy_report(),
            agreement=_agreement(0.45),
            policy=GatePolicy(min_kappa=0.60),
        )
        assert low_kappa.exit_code == EXIT_JUDGE_HEALTH_FAIL == 2
        assert low_kappa.judge_healthy is False

        # 2. Low Youden's J
        low_j = evaluate_gate(
            report=_healthy_report(youden_j=0.20, tpr=0.60, tnr=0.60),
            policy=GatePolicy(min_youden_j=0.30),
        )
        assert low_j.exit_code == EXIT_JUDGE_HEALTH_FAIL

        # 3. High pairwise flip rate
        high_flip = evaluate_gate(
            report=_healthy_report(),
            position_bias=_bias(flip_rate=0.25),
            policy=GatePolicy(max_flip_rate=0.15),
        )
        assert high_flip.exit_code == EXIT_JUDGE_HEALTH_FAIL

        # 4. Unidentifiable judge
        unidentifiable = evaluate_gate(
            report=_healthy_report(
                calibrated_pass_rate=None,
                ci_low=None,
                ci_high=None,
                youden_j=0.0,
                warnings=["LOW_CALIBRATION_POWER", "UNIDENTIFIABLE_JUDGE"],
            ),
        )
        assert unidentifiable.exit_code == EXIT_JUDGE_HEALTH_FAIL
        assert "UNIDENTIFIABLE_JUDGE" in unidentifiable.failure_summary

        # 5. Unstable bootstrap fraction
        unstable = evaluate_gate(
            report=_healthy_report(unstable_boot_fraction=0.12),
            policy=GatePolicy(max_unstable_boot_fraction=0.05),
        )
        assert unstable.exit_code == EXIT_JUDGE_HEALTH_FAIL

        # 6. Precedence: both judge health and app regression fail -> exit code 2 wins
        both_fail = evaluate_gate(
            report=_healthy_report(calibrated_pass_rate=0.50),
            agreement=_agreement(0.40),
            policy=GatePolicy(min_kappa=0.60, max_regression=0.05),
            baseline_pass_rate=0.80,
        )
        assert both_fail.passed is False
        assert both_fail.judge_healthy is False
        assert both_fail.app_passed is False
        assert len(both_fail.judge_failures) >= 1
        assert len(both_fail.app_failures) >= 1
        assert both_fail.exit_code == EXIT_JUDGE_HEALTH_FAIL


class TestPytestGateHelpers:
    def test_assert_calibrated_gate_and_from_file(self, tmp_path: Path) -> None:
        report = _healthy_report(calibrated_pass_rate=0.79)
        agreement = _agreement(0.82)
        bias = _bias(0.05)

        passed = assert_calibrated_gate(
            report=report,
            agreement=agreement,
            position_bias=bias,
            baseline_pass_rate=0.80,
        )
        assert passed.exit_code == EXIT_PASS

        with pytest.raises(AssertionError) as exc_info:
            assert_calibrated_gate(
                report=report,
                agreement=agreement,
                position_bias=bias,
                baseline_pass_rate=0.90,
            )
        msg = str(exc_info.value)
        assert "raw=0.800" in msg
        assert "calibrated=0.790" in msg
        assert "tpr=0.900" in msg
        assert "tnr=0.850" in msg
        assert "youden_j=0.750" in msg
        assert "kappa=0.820" in msg

        bundle_path = tmp_path / "cal_bundle.json"
        bundle_path.write_text(
            json.dumps(
                {
                    "calibration": report.model_dump(mode="json"),
                    "agreement": agreement.model_dump(mode="json"),
                    "alpha": None,
                    "position_bias": bias.model_dump(mode="json"),
                }
            ),
            encoding="utf-8",
        )
        loaded_cal, loaded_agr, loaded_bias = load_calibration_bundle(bundle_path)
        assert loaded_cal == report
        assert loaded_agr == agreement
        assert loaded_bias == bias

        file_decision = assert_gate_from_file(bundle_path, baseline_pass_rate=0.80)
        assert file_decision.passed is True

        with pytest.raises(AssertionError, match="App quality failures"):
            assert_gate_from_file(bundle_path, baseline_pass_rate=0.90)
