from __future__ import annotations

import numpy as np
import pytest

from calibrated_judge.stats import calibrate_pass_rate


class TestCalibrationRecoveryAndDeltaMethod:
    def test_monte_carlo_recovery_and_coverage(self) -> None:
        rng = np.random.default_rng(2025)
        true_theta = 0.70
        tpr_true = 0.90
        tnr_true = 0.50
        n_cal = 60
        n_target = 300
        n_trials = 100

        raw_rates: list[float] = []
        cal_rates: list[float] = []
        covered = 0

        for trial in range(n_trials):
            # Fix balanced calibration split near 0.70 prevalence (42 pos, 18 neg)
            h_cal = np.array([1] * 42 + [0] * 18, dtype=np.int64)
            c_cal = np.empty(n_cal, dtype=np.int64)
            c_cal[:42] = rng.binomial(1, tpr_true, size=42)
            c_cal[42:] = rng.binomial(1, 1.0 - tnr_true, size=18)

            h_target = rng.binomial(1, true_theta, size=n_target)
            t_verdicts = np.where(
                h_target == 1,
                rng.binomial(1, tpr_true, size=n_target),
                rng.binomial(1, 1.0 - tnr_true, size=n_target),
            )

            report = calibrate_pass_rate(
                h_cal.tolist(),
                c_cal.tolist(),
                t_verdicts.tolist(),
                n_boot=1000,
                seed=trial,
            )
            assert report.calibrated_pass_rate is not None
            assert report.ci_low is not None and report.ci_high is not None

            raw_rates.append(report.raw_pass_rate)
            cal_rates.append(report.calibrated_pass_rate)
            if report.ci_low <= true_theta <= report.ci_high:
                covered += 1

        mean_raw = float(np.mean(raw_rates))
        mean_cal = float(np.mean(cal_rates))
        coverage = covered / n_trials

        # Expected raw rate is 0.70*0.90 + 0.30*0.50 = 0.78 (upwardly biased)
        assert abs(mean_raw - 0.78) < 0.02
        assert abs(mean_cal - true_theta) < 0.02
        assert 0.88 <= coverage <= 0.99

    def test_delta_method_se_matches_bootstrap_half_width(self) -> None:
        # Exact counts matching n_cal=500, n_target=1000, theta=0.65, TPR=0.85, TNR=0.80
        # n_pos=325 -> tp=276 (TPR=0.8492), n_neg=175 -> tn=140 (TNR=0.80)
        # raw_pass_rate ~ 0.65*0.85 + 0.35*0.20 = 0.6225 -> 622 passes in 1000
        h_cal = [1] * 325 + [0] * 175
        c_cal = ([1] * 276 + [0] * 49) + ([0] * 140 + [1] * 35)
        target = [1] * 622 + [0] * 378

        report = calibrate_pass_rate(h_cal, c_cal, target, n_boot=3000, seed=42)
        assert report.delta_se is not None
        assert report.ci_low is not None and report.ci_high is not None

        boot_half_width = 0.5 * (report.ci_high - report.ci_low)
        delta_half_width = 1.96 * report.delta_se
        rel_diff = abs(boot_half_width - delta_half_width) / delta_half_width
        assert rel_diff < 0.15


class TestCalibrationEdgeCases:
    def test_unidentifiable_judge_guard(self) -> None:
        # TPR = 10/20 = 0.50, TNR = 10/20 = 0.50 -> Youden J = 0.0 <= 0.05
        h_cal = [1] * 20 + [0] * 20
        c_cal = ([1] * 10 + [0] * 10) + ([0] * 10 + [1] * 10)
        target = [1] * 50 + [0] * 50

        report = calibrate_pass_rate(h_cal, c_cal, target, n_boot=500, seed=42)
        assert report.youden_j == pytest.approx(0.0, abs=1e-12)
        assert report.calibrated_pass_rate is None
        assert report.ci_low is None
        assert report.ci_high is None
        assert report.delta_se is None
        assert "UNIDENTIFIABLE_JUDGE" in report.warnings
        assert "LOW_CALIBRATION_POWER" in report.warnings

    def test_missing_calibration_class_guard(self) -> None:
        report = calibrate_pass_rate(
            human_labels=[1] * 20,
            cal_verdicts=[1] * 18 + [0] * 2,
            target_verdicts=[1] * 30 + [0] * 10,
        )
        assert report.calibrated_pass_rate is None
        assert report.ci_low is None
        assert report.ci_high is None
        assert report.delta_se is None
        assert report.tpr == pytest.approx(0.90)
        assert report.tnr is None
        assert report.youden_j is None
        assert report.warnings == ["MISSING_CALIBRATION_CLASS"]

    def test_low_class_count_and_low_power_warnings(self) -> None:
        # n_pos=8 (<10), TPR=5/8=0.625, n_neg=12, TNR=6/12=0.50 -> J=0.125 (<0.20, >0.05)
        h_cal = [1] * 8 + [0] * 12
        c_cal = ([1] * 5 + [0] * 3) + ([0] * 6 + [1] * 6)
        target = [1] * 40 + [0] * 40
        report = calibrate_pass_rate(h_cal, c_cal, target, n_boot=500, seed=42)
        assert "LOW_CLASS_COUNT" in report.warnings
        assert "LOW_CALIBRATION_POWER" in report.warnings
        assert "UNSTABLE_BOOTSTRAP" in report.warnings
        assert report.unstable_boot_fraction > 0.05
        assert report.calibrated_pass_rate is not None

    def test_clipping_to_unit_interval(self) -> None:
        # TPR=0.80, TNR=0.80, J=0.60
        h_cal = [1] * 25 + [0] * 25
        c_cal = ([1] * 20 + [0] * 5) + ([0] * 20 + [1] * 5)

        # Very low raw pass rate 0.05 -> (0.05 + 0.80 - 1.0)/0.60 = -0.25 -> clipped to 0.0
        low_report = calibrate_pass_rate(h_cal, c_cal, [1] * 5 + [0] * 95, n_boot=500, seed=42)
        assert low_report.calibrated_pass_rate == 0.0

        # Very high raw pass rate 0.95 -> (0.95 + 0.80 - 1.0)/0.60 = 1.25 -> clipped to 1.0
        high_report = calibrate_pass_rate(h_cal, c_cal, [1] * 95 + [0] * 5, n_boot=500, seed=42)
        assert high_report.calibrated_pass_rate == 1.0

    def test_input_validation(self) -> None:
        with pytest.raises(ValueError):
            calibrate_pass_rate([], [], [1, 0])
        with pytest.raises(ValueError):
            calibrate_pass_rate([1, 0], [1], [1, 0])
        with pytest.raises(ValueError):
            calibrate_pass_rate([1, 2], [1, 0], [1, 0])
        with pytest.raises(ValueError):
            calibrate_pass_rate([1, 0], [1, 0], [])
