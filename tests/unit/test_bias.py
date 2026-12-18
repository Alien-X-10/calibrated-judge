from __future__ import annotations

from typing import Literal

import numpy as np
import pytest

from calibrated_judge.schemas import JudgeVerdict, PairwiseResult
from calibrated_judge.stats import (
    analyze_pairwise_verbosity,
    analyze_pointwise_verbosity,
    analyze_position_bias,
)


def _make_verdict(pair_id: str, verdict: Literal["A", "B", "TIE"]) -> JudgeVerdict:
    return JudgeVerdict(
        trace_id=pair_id,
        rubric_id="r_pair",
        rubric_hash="h_pair",
        backend_id="mock",
        model_name="mock-judge",
        verdict=verdict,
        evidence_quote="quote",
        rationale="rationale",
    )


def _make_pairwise_result(
    pair_id: str,
    fwd: Literal["A", "B", "TIE"],
    swp: Literal["A", "B", "TIE"],
    final_pref: Literal["A", "B", "TIE", "INCONSISTENT"],
    consistent: bool,
) -> PairwiseResult:
    return PairwiseResult(
        pair_id=pair_id,
        rubric_id="r_pair",
        forward_verdict=_make_verdict(pair_id, fwd),
        swapped_verdict=_make_verdict(pair_id, swp),
        final_preference=final_pref,
        is_order_consistent=consistent,
    )


class TestPositionBias:
    def test_slot1_primacy_judge(self) -> None:
        # Judge always picks slot 1 ("A" in forward, "A" in swapped)
        results = [
            _make_pairwise_result(f"p_{i}", "A", "A", "INCONSISTENT", False)
            for i in range(10)
        ]
        report = analyze_position_bias(results)
        assert report.n_pairs == 10
        assert report.consistent_a == 0
        assert report.consistent_b == 0
        assert report.consistent_tie == 0
        assert report.inconsistent == 10
        assert report.flip_rate == pytest.approx(1.0)
        assert report.slot1_bias_rate == pytest.approx(1.0)
        assert report.slot2_bias_rate == pytest.approx(0.0)
        assert report.debiased_win_rate_a_consistent_only == pytest.approx(0.0)
        assert report.debiased_win_rate_a_conservative == pytest.approx(0.0)

    def test_mixed_consistent_and_slot_bias_counts(self) -> None:
        results = [
            _make_pairwise_result("p1", "A", "B", "A", True),
            _make_pairwise_result("p2", "A", "B", "A", True),
            _make_pairwise_result("p3", "B", "A", "B", True),
            _make_pairwise_result("p4", "TIE", "TIE", "TIE", True),
            _make_pairwise_result("p5", "A", "A", "INCONSISTENT", False),
            _make_pairwise_result("p6", "B", "B", "INCONSISTENT", False),
        ]
        report = analyze_position_bias(results)
        assert report.n_pairs == 6
        assert report.consistent_a == 2
        assert report.consistent_b == 1
        assert report.consistent_tie == 1
        assert report.inconsistent == 2
        assert report.flip_rate == pytest.approx(2.0 / 6.0)
        assert report.slot1_bias_rate == pytest.approx(0.5)
        assert report.slot2_bias_rate == pytest.approx(0.5)
        assert report.debiased_win_rate_a_consistent_only == pytest.approx(2.0 / 4.0)
        assert report.debiased_win_rate_a_conservative == pytest.approx(2.0 / 6.0)

    def test_empty_input_raises(self) -> None:
        with pytest.raises(ValueError):
            analyze_position_bias([])


class TestPointwiseVerbosity:
    def test_synthetic_verbosity_biased_judge(self) -> None:
        rng = np.random.default_rng(42)
        n = 40
        token_counts = np.linspace(50, 500, n, dtype=int).tolist()
        human_scores = rng.uniform(1.0, 5.0, size=n)
        # Judge adds strong positive bias with length on top of human quality
        length_bonus = 0.01 * np.asarray(token_counts, dtype=float)
        judge_scores = (human_scores + length_bonus).tolist()

        report = analyze_pointwise_verbosity(
            token_counts,
            judge_scores,
            human_scores.tolist(),
        )
        assert report.n_samples == n
        assert report.spearman_rho is not None and report.spearman_rho > 0.5
        assert report.spearman_p is not None and report.spearman_p < 0.05
        assert report.excess_verbosity_rho is not None
        assert report.excess_verbosity_rho > 0.5
        assert report.excess_verbosity_p is not None
        assert report.excess_verbosity_p < 0.05
        assert report.warnings == []

    def test_constant_input_returns_none_never_nan(self) -> None:
        res_const_judge = analyze_pointwise_verbosity(
            token_counts=[10, 20, 30, 40],
            judge_scores=[4.0, 4.0, 4.0, 4.0],
        )
        assert res_const_judge.spearman_rho is None
        assert res_const_judge.spearman_p is None
        assert res_const_judge.excess_verbosity_rho is None
        assert res_const_judge.excess_verbosity_p is None
        assert res_const_judge.warnings == ["CONSTANT_INPUT"]

        res_const_residual = analyze_pointwise_verbosity(
            token_counts=[10, 20, 30, 40],
            judge_scores=[1.0, 2.0, 3.0, 4.0],
            human_scores=[1.0, 2.0, 3.0, 4.0],
        )
        assert res_const_residual.spearman_rho == pytest.approx(1.0)
        assert res_const_residual.excess_verbosity_rho is None
        assert res_const_residual.excess_verbosity_p is None
        assert res_const_residual.warnings == ["CONSTANT_INPUT"]


class TestPairwiseVerbosity:
    def test_longer_candidate_wins_and_inconsistent_excluded(self) -> None:
        token_diffs = [50, -40, 25, -10, 0, 100, -80]
        outcomes: list[Literal["A", "B", "TIE", "INCONSISTENT"]] = [
            "A",             # longer wins (diff > 0, A)
            "B",             # longer wins (diff < 0, B)
            "A",             # longer wins (diff > 0, A)
            "A",             # shorter wins (diff < 0, A)
            "TIE",           # tie excluded from longer_candidate_win_rate
            "INCONSISTENT",  # excluded completely
            "B",             # longer wins (diff < 0, B)
        ]
        report = analyze_pairwise_verbosity(token_diffs, outcomes)
        assert report.n_consistent_pairs == 6
        # Decisive non-zero-diff pairs: first 4 + last 1 = 5 pairs; 4 longer wins -> 0.8
        assert report.longer_candidate_win_rate == pytest.approx(0.8)
        assert report.spearman_rho is not None and report.spearman_rho > 0.5
        assert report.spearman_p is not None
        assert report.warnings == []

    def test_constant_and_insufficient_consistent_pairs_guards(self) -> None:
        # Constant outcome ("A", "A", "A")
        const_report = analyze_pairwise_verbosity([10, 20, -5], ["A", "A", "A"])
        assert const_report.n_consistent_pairs == 3
        assert const_report.spearman_rho is None
        assert const_report.spearman_p is None
        assert const_report.longer_candidate_win_rate == pytest.approx(2.0 / 3.0)
        assert const_report.warnings == ["CONSTANT_INPUT"]

        # Only ties / zero diffs -> longer_candidate_win_rate is None
        ties_report = analyze_pairwise_verbosity([0, 15, -10], ["TIE", "TIE", "INCONSISTENT"])
        assert ties_report.n_consistent_pairs == 2
        assert ties_report.spearman_rho is None
        assert ties_report.spearman_p is None
        assert ties_report.longer_candidate_win_rate is None
        assert ties_report.warnings == ["CONSTANT_INPUT"]

        # Fewer than 2 consistent pairs
        small_report = analyze_pairwise_verbosity([10, -20], ["A", "INCONSISTENT"])
        assert small_report.n_consistent_pairs == 1
        assert small_report.spearman_rho is None
        assert small_report.spearman_p is None
        assert small_report.longer_candidate_win_rate == pytest.approx(1.0)
        assert small_report.warnings == ["INSUFFICIENT_CONSISTENT_PAIRS"]
