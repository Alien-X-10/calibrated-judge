from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal

import numpy as np

from calibrated_judge.schemas.verdict import AgreementResult

_DEGENERATE_EPS = 1e-12
_UNSTABLE_BOOT_THRESHOLD = 0.05


def _validate_ci_and_boot(n_boot: int, ci_level: float) -> None:
    if n_boot < 1:
        raise ValueError(f"n_boot must be >= 1, got {n_boot}.")
    if not (0.0 < ci_level < 1.0):
        raise ValueError(f"ci_level must be in (0, 1), got {ci_level}.")


def _bootstrap_percentile_ci(
    valid_draws: np.ndarray,
    n_boot: int,
    ci_level: float,
    warnings: list[str],
) -> tuple[float | None, float | None]:
    dropped_fraction = 1.0 - (len(valid_draws) / n_boot)
    if dropped_fraction > _UNSTABLE_BOOT_THRESHOLD:
        warnings.append("UNSTABLE_BOOTSTRAP")
    if len(valid_draws) == 0:
        return None, None
    alpha = 1.0 - ci_level
    ci_low = float(np.quantile(valid_draws, alpha / 2.0))
    ci_high = float(np.quantile(valid_draws, 1.0 - alpha / 2.0))
    return ci_low, ci_high


def cohens_kappa(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    *,
    weights: Literal["none", "quadratic"] = "none",
    n_boot: int = 3000,
    seed: int = 42,
    ci_level: float = 0.95,
) -> AgreementResult:
    """Compute unweighted or quadratic-weighted Cohen's kappa with percentile bootstrap CI."""
    if len(y_true) == 0 or len(y_true) != len(y_pred):
        raise ValueError(
            "y_true and y_pred must be non-empty sequences of equal length."
        )
    if weights not in ("none", "quadratic"):
        raise ValueError(f"Unsupported weights '{weights}'; expected 'none' or 'quadratic'.")
    _validate_ci_and_boot(n_boot, ci_level)

    arr_true = np.asarray(y_true)
    arr_pred = np.asarray(y_pred)
    n_units = len(arr_true)
    metric = "cohens_kappa" if weights == "none" else "cohens_kappa_quadratic"

    categories = np.unique(np.concatenate([arr_true, arr_pred]))
    n_cats = len(categories)
    if n_cats <= 1:
        return AgreementResult(
            metric=metric,
            value=None,
            ci_low=None,
            ci_high=None,
            n_units=n_units,
            ci_level=ci_level,
            warnings=["DEGENERATE_PREVALENCE"],
        )

    idx_true = np.searchsorted(categories, arr_true)
    idx_pred = np.searchsorted(categories, arr_pred)

    if weights == "none":
        weight_matrix = np.ones((n_cats, n_cats), dtype=np.float64)
        np.fill_diagonal(weight_matrix, 0.0)
    else:
        grid = np.arange(n_cats, dtype=np.float64)
        weight_matrix = ((grid[:, None] - grid[None, :]) ** 2) / ((n_cats - 1) ** 2)

    pair_weights = weight_matrix[idx_true, idx_pred]
    row_counts = np.bincount(idx_true, minlength=n_cats).astype(np.float64)
    col_counts = np.bincount(idx_pred, minlength=n_cats).astype(np.float64)
    w_o = float(np.mean(pair_weights))
    w_e = float(np.einsum("i,ij,j->", row_counts / n_units, weight_matrix, col_counts / n_units))

    if w_e <= _DEGENERATE_EPS:
        return AgreementResult(
            metric=metric,
            value=None,
            ci_low=None,
            ci_high=None,
            n_units=n_units,
            ci_level=ci_level,
            warnings=["DEGENERATE_PREVALENCE"],
        )

    point_kappa = float(1.0 - (w_o / w_e))

    rng = np.random.default_rng(seed)
    batch_size = max(1, min(n_boot, 2_000_000 // max(n_units, 1)))
    valid_kappas: list[np.ndarray] = []

    for start in range(0, n_boot, batch_size):
        cur_batch = min(batch_size, n_boot - start)
        sample_idx = rng.integers(0, n_units, size=(cur_batch, n_units))
        offsets = (np.arange(cur_batch, dtype=np.int64) * n_cats)[:, None]

        r_batch = np.bincount(
            (idx_true[sample_idx] + offsets).ravel(),
            minlength=cur_batch * n_cats,
        ).reshape(cur_batch, n_cats) / float(n_units)
        c_batch = np.bincount(
            (idx_pred[sample_idx] + offsets).ravel(),
            minlength=cur_batch * n_cats,
        ).reshape(cur_batch, n_cats) / float(n_units)

        w_o_batch = np.mean(pair_weights[sample_idx], axis=1)
        w_e_batch = np.einsum("bi,ij,bj->b", r_batch, weight_matrix, c_batch)

        valid_mask = w_e_batch > _DEGENERATE_EPS
        if np.any(valid_mask):
            valid_kappas.append(1.0 - (w_o_batch[valid_mask] / w_e_batch[valid_mask]))

    all_valid = np.concatenate(valid_kappas) if valid_kappas else np.empty(0, dtype=np.float64)
    warnings: list[str] = []
    ci_low, ci_high = _bootstrap_percentile_ci(all_valid, n_boot, ci_level, warnings)

    return AgreementResult(
        metric=metric,
        value=point_kappa,
        ci_low=ci_low,
        ci_high=ci_high,
        n_units=n_units,
        ci_level=ci_level,
        warnings=warnings,
    )


def _is_missing_rating(val: float | int | None) -> bool:
    if val is None:
        return True
    fval = float(val)
    if math.isnan(fval):
        return True
    if math.isinf(fval):
        raise ValueError(f"Rating value must be finite, got {val!r}.")
    return False


def krippendorffs_alpha(
    ratings: Sequence[Sequence[float | int | None]],
    *,
    level: Literal["nominal", "ordinal", "interval"] = "nominal",
    n_boot: int = 3000,
    seed: int = 42,
    ci_level: float = 0.95,
) -> AgreementResult:
    """Compute coincidence-matrix Krippendorff's alpha with unit-level bootstrap CI."""
    if len(ratings) < 2:
        raise ValueError("ratings must have at least 2 raters (rows).")
    n_units = len(ratings[0])
    if n_units == 0:
        raise ValueError("ratings must contain at least 1 unit (column).")
    if any(len(row) != n_units for row in ratings):
        raise ValueError("All rater rows in ratings must have equal length.")
    if level not in ("nominal", "ordinal", "interval"):
        raise ValueError(
            f"Unsupported level '{level}'; expected 'nominal', 'ordinal', or 'interval'."
        )
    _validate_ci_and_boot(n_boot, ci_level)

    metric = f"krippendorffs_alpha_{level}"

    pairable_unit_values: list[list[float]] = []
    n_pairable_units = 0
    for u in range(n_units):
        vals = [
            float(ratings[r][u])  # type: ignore[arg-type]
            for r in range(len(ratings))
            if not _is_missing_rating(ratings[r][u])
        ]
        if len(vals) >= 2:
            pairable_unit_values.append(vals)
            n_pairable_units += 1
        else:
            pairable_unit_values.append([])

    if n_pairable_units < 2:
        return AgreementResult(
            metric=metric,
            value=None,
            ci_low=None,
            ci_high=None,
            n_units=n_units,
            ci_level=ci_level,
            warnings=["DEGENERATE_PREVALENCE"],
        )

    categories = np.array(
        sorted({val for vals in pairable_unit_values for val in vals}),
        dtype=np.float64,
    )
    n_cats = len(categories)
    if n_cats < 2:
        return AgreementResult(
            metric=metric,
            value=None,
            ci_low=None,
            ci_high=None,
            n_units=n_units,
            ci_level=ci_level,
            warnings=["DEGENERATE_PREVALENCE"],
        )

    cat_to_idx = {val: idx for idx, val in enumerate(categories.tolist())}
    h_units = np.zeros((n_units, n_cats), dtype=np.float64)
    m_units = np.zeros(n_units, dtype=np.float64)
    pairable_flag = np.zeros(n_units, dtype=np.float64)

    for u, vals in enumerate(pairable_unit_values):
        if len(vals) >= 2:
            pairable_flag[u] = 1.0
            m_units[u] = float(len(vals))
            for val in vals:
                h_units[u, cat_to_idx[val]] += 1.0

    # Precompute unit-level terms for fast, exact weighted/bootstrap coincidence sums.
    denom_u = np.where(m_units >= 2.0, m_units - 1.0, 1.0)
    if level == "nominal":
        d_o_units = np.where(
            m_units >= 2.0,
            (m_units ** 2 - np.sum(h_units ** 2, axis=1)) / denom_u,
            0.0,
        )
    elif level == "interval":
        cat_sq = categories ** 2
        s1_u = h_units @ categories
        s2_u = h_units @ cat_sq
        d_o_units = np.where(
            m_units >= 2.0,
            (2.0 * m_units * s2_u - 2.0 * (s1_u ** 2)) / denom_u,
            0.0,
        )
    else:
        # Ordinal metric uses sample-dependent midpoint ranks M_c = cumsum(n_c) - n_c / 2.
        a_units = np.where(
            pairable_flag[:, None] > 0.0,
            (m_units / denom_u)[:, None] * h_units,
            0.0,
        )
        b_units = np.where(
            pairable_flag[:, None] > 0.0,
            h_units / np.sqrt(denom_u)[:, None],
            0.0,
        )

    def _compute_batch_alpha(unit_weights: np.ndarray) -> np.ndarray:
        """Compute alpha for a batch of unit weight vectors of shape (B, n_units)."""
        pairable_count = unit_weights @ pairable_flag
        n_total = unit_weights @ m_units
        h_total = unit_weights @ h_units

        if level == "nominal":
            d_o = np.divide(
                unit_weights @ d_o_units,
                n_total,
                out=np.zeros_like(n_total),
                where=n_total > 0.0,
            )
            e_num = (n_total ** 2) - np.sum(h_total ** 2, axis=1)
        elif level == "interval":
            d_o = np.divide(
                unit_weights @ d_o_units,
                n_total,
                out=np.zeros_like(n_total),
                where=n_total > 0.0,
            )
            s1 = h_total @ categories
            s2 = h_total @ (categories ** 2)
            e_num = 2.0 * n_total * s2 - 2.0 * (s1 ** 2)
        else:
            mid_ranks = np.cumsum(h_total, axis=1) - 0.5 * h_total
            a_sum = unit_weights @ a_units
            term1 = 2.0 * np.sum(a_sum * (mid_ranks ** 2), axis=1)
            # b_proj[u, b] = sum_c b_units[u, c] * mid_ranks[b, c]
            b_proj = b_units @ mid_ranks.T
            term2 = 2.0 * np.einsum("bu,ub->b", unit_weights, b_proj ** 2)
            d_o = np.divide(
                term1 - term2,
                n_total,
                out=np.zeros_like(n_total),
                where=n_total > 0.0,
            )
            s1_m = np.sum(h_total * mid_ranks, axis=1)
            s2_m = np.sum(h_total * (mid_ranks ** 2), axis=1)
            e_num = 2.0 * n_total * s2_m - 2.0 * (s1_m ** 2)

        e_den = n_total * (n_total - 1.0)
        d_e = np.divide(e_num, e_den, out=np.zeros_like(n_total), where=e_den > 0.0)
        valid = (pairable_count >= 2.0) & (n_total >= 2.0) & (d_e > _DEGENERATE_EPS)
        alphas = np.full(len(n_total), np.nan, dtype=np.float64)
        alphas[valid] = 1.0 - (d_o[valid] / d_e[valid])
        return alphas

    point_alpha = float(_compute_batch_alpha(np.ones((1, n_units), dtype=np.float64))[0])
    if math.isnan(point_alpha):
        return AgreementResult(
            metric=metric,
            value=None,
            ci_low=None,
            ci_high=None,
            n_units=n_units,
            ci_level=ci_level,
            warnings=["DEGENERATE_PREVALENCE"],
        )

    rng = np.random.default_rng(seed)
    batch_size = max(1, min(n_boot, 2_000_000 // max(n_units, 1)))
    valid_alphas: list[np.ndarray] = []

    for start in range(0, n_boot, batch_size):
        cur_batch = min(batch_size, n_boot - start)
        sample_idx = rng.integers(0, n_units, size=(cur_batch, n_units))
        offsets = (np.arange(cur_batch, dtype=np.int64) * n_units)[:, None]
        unit_weights = (
            np.bincount(
                (sample_idx + offsets).ravel(),
                minlength=cur_batch * n_units,
            )
            .reshape(cur_batch, n_units)
            .astype(np.float64)
        )
        batch_alphas = _compute_batch_alpha(unit_weights)
        valid_mask = ~np.isnan(batch_alphas)
        if np.any(valid_mask):
            valid_alphas.append(batch_alphas[valid_mask])

    all_valid = np.concatenate(valid_alphas) if valid_alphas else np.empty(0, dtype=np.float64)
    warnings: list[str] = []
    ci_low, ci_high = _bootstrap_percentile_ci(all_valid, n_boot, ci_level, warnings)

    return AgreementResult(
        metric=metric,
        value=point_alpha,
        ci_low=ci_low,
        ci_high=ci_high,
        n_units=n_units,
        ci_level=ci_level,
        warnings=warnings,
    )
