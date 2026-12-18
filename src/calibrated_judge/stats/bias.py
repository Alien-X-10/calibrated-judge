from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal

import numpy as np
from scipy import stats

from calibrated_judge.schemas.verdict import (
    PairwiseResult,
    PairwiseVerbosityReport,
    PositionBiasReport,
    VerbosityBiasReport,
)

_OUTCOME_SCORE_MAP: dict[str, int] = {
    "A": 1,
    "TIE": 0,
    "B": -1,
}


def _safe_spearmanr(
    x: np.ndarray,
    y: np.ndarray,
) -> tuple[float | None, float | None, str | None]:
    """Run Spearman rank correlation, returning ``(None, None, warning)`` on degenerate input."""
    if len(x) < 2:
        return None, None, "INSUFFICIENT_SAMPLES"
    if np.all(x == x[0]) or np.all(y == y[0]):
        return None, None, "CONSTANT_INPUT"

    res = stats.spearmanr(x, y)
    rho = float(res.statistic)
    pval = float(res.pvalue)
    if math.isnan(rho) or math.isnan(pval):
        return None, None, "CONSTANT_INPUT"
    return rho, pval, None


def analyze_position_bias(results: Sequence[PairwiseResult]) -> PositionBiasReport:
    """Summarize order consistency, slot primacy/recency bias, and debiased A win rates."""
    if len(results) == 0:
        raise ValueError("results must be non-empty.")

    n_pairs = len(results)
    consistent_a = 0
    consistent_b = 0
    consistent_tie = 0
    inconsistent = 0
    slot1_bias_count = 0
    slot2_bias_count = 0

    for item in results:
        if not item.is_order_consistent or item.final_preference == "INCONSISTENT":
            inconsistent += 1
            fwd = item.forward_verdict.verdict
            swp = item.swapped_verdict.verdict
            if fwd == "A" and swp == "A":
                slot1_bias_count += 1
            elif fwd == "B" and swp == "B":
                slot2_bias_count += 1
        elif item.final_preference == "A":
            consistent_a += 1
        elif item.final_preference == "B":
            consistent_b += 1
        elif item.final_preference == "TIE":
            consistent_tie += 1
        else:
            raise ValueError(f"Unexpected final_preference: {item.final_preference!r}.")

    flip_rate = inconsistent / n_pairs
    slot1_bias_rate = (slot1_bias_count / inconsistent) if inconsistent > 0 else 0.0
    slot2_bias_rate = (slot2_bias_count / inconsistent) if inconsistent > 0 else 0.0
    n_consistent = consistent_a + consistent_b + consistent_tie
    debiased_win_rate_a_consistent_only = consistent_a / max(1, n_consistent)
    debiased_win_rate_a_conservative = consistent_a / n_pairs

    return PositionBiasReport(
        n_pairs=n_pairs,
        consistent_a=consistent_a,
        consistent_b=consistent_b,
        consistent_tie=consistent_tie,
        inconsistent=inconsistent,
        flip_rate=flip_rate,
        slot1_bias_rate=slot1_bias_rate,
        slot2_bias_rate=slot2_bias_rate,
        debiased_win_rate_a_consistent_only=debiased_win_rate_a_consistent_only,
        debiased_win_rate_a_conservative=debiased_win_rate_a_conservative,
    )


def analyze_pointwise_verbosity(
    token_counts: Sequence[int],
    judge_scores: Sequence[float],
    human_scores: Sequence[float] | None = None,
) -> VerbosityBiasReport:
    """Measure Spearman correlation between output token count and judge scores/residuals."""
    if len(token_counts) == 0 or len(token_counts) != len(judge_scores):
        raise ValueError(
            "token_counts and judge_scores must be non-empty sequences of equal length."
        )
    if human_scores is not None and len(human_scores) != len(token_counts):
        raise ValueError(
            "human_scores must have the same length as token_counts and judge_scores."
        )

    tokens_arr = np.asarray(token_counts, dtype=np.float64)
    judge_arr = np.asarray(judge_scores, dtype=np.float64)
    warnings: list[str] = []

    spearman_rho, spearman_p, warn = _safe_spearmanr(tokens_arr, judge_arr)
    if warn is not None:
        warnings.append(warn)

    excess_rho: float | None = None
    excess_p: float | None = None
    if human_scores is not None:
        human_arr = np.asarray(human_scores, dtype=np.float64)
        residual = judge_arr - human_arr
        excess_rho, excess_p, res_warn = _safe_spearmanr(tokens_arr, residual)
        if res_warn is not None and res_warn not in warnings:
            warnings.append(res_warn)

    return VerbosityBiasReport(
        n_samples=len(token_counts),
        spearman_rho=spearman_rho,
        spearman_p=spearman_p,
        excess_verbosity_rho=excess_rho,
        excess_verbosity_p=excess_p,
        warnings=warnings,
    )


def analyze_pairwise_verbosity(
    token_diffs: Sequence[int],
    outcomes: Sequence[Literal["A", "B", "TIE", "INCONSISTENT"]],
) -> PairwiseVerbosityReport:
    """Measure Spearman correlation between length differences and consistent pairwise winners."""
    if len(token_diffs) != len(outcomes):
        raise ValueError(
            "token_diffs and outcomes must have equal length "
            f"({len(token_diffs)} != {len(outcomes)})."
        )

    consistent_diffs: list[int] = []
    consistent_outcomes: list[Literal["A", "B", "TIE"]] = []
    for diff, outcome in zip(token_diffs, outcomes, strict=True):
        if outcome == "INCONSISTENT":
            continue
        if outcome not in _OUTCOME_SCORE_MAP:
            raise ValueError(f"Unsupported pairwise outcome: {outcome!r}.")
        consistent_diffs.append(diff)
        consistent_outcomes.append(outcome)

    n_consistent = len(consistent_diffs)
    warnings: list[str] = []

    if n_consistent < 2:
        spearman_rho: float | None = None
        spearman_p: float | None = None
        warnings.append("INSUFFICIENT_CONSISTENT_PAIRS")
    else:
        diffs_arr = np.asarray(consistent_diffs, dtype=np.float64)
        scores_arr = np.asarray(
            [_OUTCOME_SCORE_MAP[o] for o in consistent_outcomes],
            dtype=np.float64,
        )
        spearman_rho, spearman_p, warn = _safe_spearmanr(diffs_arr, scores_arr)
        if warn is not None:
            warnings.append(warn)

    decisive_pairs = [
        (diff, outcome)
        for diff, outcome in zip(consistent_diffs, consistent_outcomes, strict=True)
        if outcome in ("A", "B") and diff != 0
    ]
    if not decisive_pairs:
        longer_win_rate: float | None = None
    else:
        longer_wins = sum(
            1
            for diff, outcome in decisive_pairs
            if (diff > 0 and outcome == "A") or (diff < 0 and outcome == "B")
        )
        longer_win_rate = longer_wins / len(decisive_pairs)

    return PairwiseVerbosityReport(
        n_consistent_pairs=n_consistent,
        spearman_rho=spearman_rho,
        spearman_p=spearman_p,
        longer_candidate_win_rate=longer_win_rate,
        warnings=warnings,
    )
