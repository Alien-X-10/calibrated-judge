from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import pytest

from calibrated_judge.stats import cohens_kappa, krippendorffs_alpha


def _reference_krippendorff_alpha(
    ratings: Sequence[Sequence[float | int | None]],
    level: str,
) -> float:
    """Naive textbook coincidence-matrix implementation used to verify vectorized code."""
    n_units = len(ratings[0])
    pairable_units: list[list[float]] = []
    for u in range(n_units):
        vals = [
            float(ratings[r][u])  # type: ignore[arg-type]
            for r in range(len(ratings))
            if ratings[r][u] is not None and not math.isnan(float(ratings[r][u]))  # type: ignore[arg-type]
        ]
        if len(vals) >= 2:
            pairable_units.append(vals)

    cats = sorted({v for vals in pairable_units for v in vals})
    k = len(cats)
    idx_map = {c: i for i, c in enumerate(cats)}
    o_mat = np.zeros((k, k), dtype=np.float64)

    for vals in pairable_units:
        m_u = len(vals)
        for a in range(m_u):
            for b in range(m_u):
                if a != b:
                    o_mat[idx_map[vals[a]], idx_map[vals[b]]] += 1.0 / (m_u - 1)

    n_c = o_mat.sum(axis=1)
    n_tot = float(n_c.sum())
    delta_sq = np.zeros((k, k), dtype=np.float64)
    for i in range(k):
        for j in range(k):
            if level == "nominal":
                delta_sq[i, j] = 0.0 if i == j else 1.0
            elif level == "interval":
                delta_sq[i, j] = (cats[i] - cats[j]) ** 2
            elif level == "ordinal":
                lo, hi = min(i, j), max(i, j)
                delta_sq[i, j] = (n_c[lo : hi + 1].sum() - 0.5 * (n_c[lo] + n_c[hi])) ** 2

    d_o = float(np.sum(o_mat * delta_sq) / n_tot)
    d_e = float(np.sum(np.outer(n_c, n_c) * delta_sq) / (n_tot * (n_tot - 1.0)))
    return 1.0 - (d_o / d_e)


class TestCohensKappa:
    def test_hand_calculated_binary_kappa(self) -> None:
        # N=10: TP=5, FN=1, FP=2, TN=2 -> p_o = 0.70
        # p_true_1 = 0.6, p_pred_1 = 0.7 -> p_e = 0.6*0.7 + 0.4*0.3 = 0.54
        # kappa = (0.70 - 0.54) / (1 - 0.54) = 0.16 / 0.46 = 8/23
        y_true = [1, 1, 1, 1, 1, 1, 0, 0, 0, 0]
        y_pred = [1, 1, 1, 1, 1, 0, 1, 1, 0, 0]
        res = cohens_kappa(y_true, y_pred, weights="none", n_boot=500, seed=42)

        assert res.metric == "cohens_kappa"
        assert res.n_units == 10
        assert res.value == pytest.approx(8.0 / 23.0, abs=1e-12)
        assert res.ci_low is not None and res.ci_high is not None
        assert -1.0 <= res.ci_low <= res.value <= res.ci_high <= 1.0

    def test_hand_calculated_quadratic_weighted_kappa(self) -> None:
        y_true = [1, 2, 3, 4, 5, 1, 2, 3, 4, 5]
        y_pred = [1, 2, 4, 4, 5, 2, 2, 3, 5, 4]
        cats = [1, 2, 3, 4, 5]
        k = len(cats)
        o_mat = np.zeros((k, k), dtype=np.float64)
        for yt, yp in zip(y_true, y_pred, strict=True):
            o_mat[yt - 1, yp - 1] += 1.0
        e_mat = np.outer(o_mat.sum(axis=1), o_mat.sum(axis=0)) / len(y_true)
        grid = np.arange(k, dtype=np.float64)
        w_mat = ((grid[:, None] - grid[None, :]) ** 2) / ((k - 1) ** 2)
        expected_qwk = 1.0 - float(np.sum(w_mat * o_mat) / np.sum(w_mat * e_mat))

        res = cohens_kappa(y_true, y_pred, weights="quadratic", n_boot=500, seed=7)
        assert res.metric == "cohens_kappa_quadratic"
        assert res.value == pytest.approx(expected_qwk, abs=1e-12)
        assert res.ci_low is not None and res.ci_high is not None
        assert res.ci_low <= res.value <= res.ci_high

    def test_degenerate_single_class_returns_none_and_warning(self) -> None:
        res = cohens_kappa([1, 1, 1, 1], [1, 1, 1, 1], n_boot=200, seed=42)
        assert res.value is None
        assert res.ci_low is None
        assert res.ci_high is None
        assert res.warnings == ["DEGENERATE_PREVALENCE"]

    def test_unstable_bootstrap_warning_when_many_draws_degenerate(self) -> None:
        # 19 identical (1, 1) pairs and 1 (0, 0) pair -> (1-1/20)^20 ~ 35.8% draws all (1, 1)
        y_true = [1] * 19 + [0]
        y_pred = [1] * 19 + [0]
        res = cohens_kappa(y_true, y_pred, n_boot=1000, seed=42)
        assert res.value == pytest.approx(1.0, abs=1e-12)
        assert "UNSTABLE_BOOTSTRAP" in res.warnings

    def test_seed_reproducibility_and_validation(self) -> None:
        y_true = [1, 0, 1, 1, 0, 0, 1, 0, 1, 1]
        y_pred = [1, 0, 0, 1, 0, 1, 1, 0, 1, 0]
        r1 = cohens_kappa(y_true, y_pred, n_boot=500, seed=99)
        r2 = cohens_kappa(y_true, y_pred, n_boot=500, seed=99)
        assert r1 == r2

        with pytest.raises(ValueError):
            cohens_kappa([], [])
        with pytest.raises(ValueError):
            cohens_kappa([1, 0], [1])


class TestKrippendorffsAlpha:
    def test_hand_calculated_nominal_alpha(self) -> None:
        # 2 raters, 4 units -> O_00=2, O_01=O_10=1, O_11=4, n=8 -> D_o=0.25, D_e=15/28, alpha=8/15
        ratings = [
            [0, 0, 1, 1],
            [0, 1, 1, 1],
        ]
        res = krippendorffs_alpha(ratings, level="nominal", n_boot=500, seed=42)
        assert res.metric == "krippendorffs_alpha_nominal"
        assert res.n_units == 4
        assert res.value == pytest.approx(8.0 / 15.0, abs=1e-12)
        assert res.ci_low is not None and res.ci_high is not None

    @pytest.mark.parametrize("level", ["nominal", "ordinal", "interval"])
    def test_three_raters_with_missing_matches_reference(
        self,
        level: str,
    ) -> None:
        # Includes None, np.nan, and one non-pairable unit (last column has only 1 valid rating)
        ratings: list[list[float | int | None]] = [
            [1, 2, 3, None, 4, 5, 2, 1, 3, 5, 2],
            [1, 2, None, 3, 4, 4, 2, 2, 3, float("nan"), None],
            [2, 2, 3, 3, 5, 5, float("nan"), 1, 4, 5, None],
        ]
        res = krippendorffs_alpha(
            ratings,
            level=level,  # type: ignore[arg-type]
            n_boot=500,
            seed=42,
        )
        expected = _reference_krippendorff_alpha(ratings, level)
        assert res.value == pytest.approx(expected, abs=1e-12)
        assert res.n_units == 11
        assert res.ci_low is not None and res.ci_high is not None
        assert res.ci_low <= res.value <= res.ci_high

    def test_degenerate_and_non_pairable_guards(self) -> None:
        all_same = [
            [2, 2, 2, 2],
            [2, 2, 2, 2],
        ]
        res_same = krippendorffs_alpha(all_same, level="ordinal", n_boot=200, seed=42)
        assert res_same.value is None
        assert res_same.ci_low is None
        assert res_same.ci_high is None
        assert res_same.warnings == ["DEGENERATE_PREVALENCE"]

        # Only 1 pairable unit (column 0 has 2 ratings; columns 1 and 2 have <=1 rating)
        few_pairable: list[list[int | None]] = [
            [0, 1, None],
            [1, None, 0],
            [None, None, None],
        ]
        res_few = krippendorffs_alpha(few_pairable, level="nominal", n_boot=200, seed=42)
        assert res_few.value is None
        assert res_few.warnings == ["DEGENERATE_PREVALENCE"]

    def test_seed_reproducibility(self) -> None:
        ratings: list[list[int | None]] = [
            [1, 2, 3, 4, 5, 1, 3, 2],
            [1, 3, 3, 4, 4, 2, 3, 2],
            [2, 2, None, 4, 5, 1, 4, 3],
        ]
        r1 = krippendorffs_alpha(ratings, level="ordinal", n_boot=400, seed=123)
        r2 = krippendorffs_alpha(ratings, level="ordinal", n_boot=400, seed=123)
        assert r1 == r2
