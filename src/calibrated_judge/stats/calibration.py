from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from calibrated_judge.schemas.verdict import CalibrationReport

_UNSTABLE_BOOT_THRESHOLD = 0.05


def _validate_binary_array(values: Sequence[int], name: str) -> np.ndarray:
    if len(values) == 0:
        raise ValueError(f"{name} must be non-empty.")
    cleaned: list[int] = []
    for item in values:
        if isinstance(item, bool) or not isinstance(item, (int, np.integer)):
            raise ValueError(f"{name} must contain only binary integer values {{0, 1}}.")
        ival = int(item)
        if ival not in (0, 1):
            raise ValueError(
                f"{name} must contain only binary values {{0, 1}}, got {ival}."
            )
        cleaned.append(ival)
    return np.asarray(cleaned, dtype=np.int64)


def calibrate_pass_rate(
    human_labels: Sequence[int],
    cal_verdicts: Sequence[int],
    target_verdicts: Sequence[int],
    *,
    n_boot: int = 3000,
    seed: int = 42,
    ci_level: float = 0.95,
    min_youden_j: float = 0.20,
    boot_j_eps: float = 0.05,
) -> CalibrationReport:
    """Apply Rogan-Gladen prevalence calibration with delta-method SE and bootstrap CI."""
    if n_boot < 1:
        raise ValueError(f"n_boot must be >= 1, got {n_boot}.")
    if not (0.0 < ci_level < 1.0):
        raise ValueError(f"ci_level must be in (0, 1), got {ci_level}.")
    if boot_j_eps < 0.0:
        raise ValueError(f"boot_j_eps must be >= 0, got {boot_j_eps}.")

    h_arr = _validate_binary_array(human_labels, "human_labels")
    c_arr = _validate_binary_array(cal_verdicts, "cal_verdicts")
    t_arr = _validate_binary_array(target_verdicts, "target_verdicts")

    if len(h_arr) != len(c_arr):
        raise ValueError(
            "human_labels and cal_verdicts must have equal length "
            f"({len(h_arr)} != {len(c_arr)})."
        )

    tp = int(np.sum((h_arr == 1) & (c_arr == 1)))
    fn = int(np.sum((h_arr == 1) & (c_arr == 0)))
    tn = int(np.sum((h_arr == 0) & (c_arr == 0)))
    fp = int(np.sum((h_arr == 0) & (c_arr == 1)))

    n_pos = tp + fn
    n_neg = tn + fp
    n_cal = len(h_arr)
    n_target = len(t_arr)
    raw_pass_rate = float(np.mean(t_arr))

    if n_pos == 0 or n_neg == 0:
        return CalibrationReport(
            raw_pass_rate=raw_pass_rate,
            calibrated_pass_rate=None,
            ci_low=None,
            ci_high=None,
            delta_se=None,
            tpr=(tp / n_pos) if n_pos > 0 else None,
            tnr=(tn / n_neg) if n_neg > 0 else None,
            youden_j=None,
            tp=tp,
            fn=fn,
            tn=tn,
            fp=fp,
            n_cal=n_cal,
            n_target=n_target,
            warnings=["MISSING_CALIBRATION_CLASS"],
        )

    tpr = tp / n_pos
    tnr = tn / n_neg
    youden_j = tpr + tnr - 1.0

    warnings: list[str] = []
    if n_pos < 10 or n_neg < 10:
        warnings.append("LOW_CLASS_COUNT")
    if youden_j < min_youden_j:
        warnings.append("LOW_CALIBRATION_POWER")

    if youden_j <= boot_j_eps:
        warnings.append("UNIDENTIFIABLE_JUDGE")
        return CalibrationReport(
            raw_pass_rate=raw_pass_rate,
            calibrated_pass_rate=None,
            ci_low=None,
            ci_high=None,
            delta_se=None,
            tpr=tpr,
            tnr=tnr,
            youden_j=youden_j,
            tp=tp,
            fn=fn,
            tn=tn,
            fp=fp,
            n_cal=n_cal,
            n_target=n_target,
            warnings=warnings,
        )

    unclipped = (raw_pass_rate + tnr - 1.0) / youden_j
    calibrated_pass_rate = float(np.clip(unclipped, 0.0, 1.0))

    var = (1.0 / (youden_j ** 2)) * (
        (raw_pass_rate * (1.0 - raw_pass_rate) / n_target)
        + ((unclipped ** 2) * tpr * (1.0 - tpr) / n_pos)
        + (((1.0 - unclipped) ** 2) * tnr * (1.0 - tnr) / n_neg)
    )
    delta_se = float(np.sqrt(max(var, 0.0)))

    rng = np.random.default_rng(seed)
    q1_b = rng.binomial(n_pos, tpr, size=n_boot) / n_pos
    q0_b = rng.binomial(n_neg, tnr, size=n_boot) / n_neg
    p_b = rng.binomial(n_target, raw_pass_rate, size=n_boot) / n_target
    j_b = q1_b + q0_b - 1.0

    valid = j_b > boot_j_eps
    unstable_boot_fraction = float(1.0 - np.mean(valid))
    if unstable_boot_fraction > _UNSTABLE_BOOT_THRESHOLD:
        warnings.append("UNSTABLE_BOOTSTRAP")

    if np.any(valid):
        theta_b = np.clip((p_b[valid] + q0_b[valid] - 1.0) / j_b[valid], 0.0, 1.0)
        alpha = 1.0 - ci_level
        ci_low = float(np.quantile(theta_b, alpha / 2.0))
        ci_high = float(np.quantile(theta_b, 1.0 - alpha / 2.0))
    else:
        ci_low = None
        ci_high = None

    return CalibrationReport(
        raw_pass_rate=raw_pass_rate,
        calibrated_pass_rate=calibrated_pass_rate,
        ci_low=ci_low,
        ci_high=ci_high,
        delta_se=delta_se,
        tpr=tpr,
        tnr=tnr,
        youden_j=youden_j,
        tp=tp,
        fn=fn,
        tn=tn,
        fp=fp,
        n_cal=n_cal,
        n_target=n_target,
        unstable_boot_fraction=unstable_boot_fraction,
        warnings=warnings,
    )
