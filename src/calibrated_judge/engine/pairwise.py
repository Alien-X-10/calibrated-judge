from __future__ import annotations

import asyncio
from collections.abc import Sequence
from typing import Literal

from calibrated_judge.engine.prompts import render_pairwise_prompts
from calibrated_judge.engine.runner import JudgeEngine
from calibrated_judge.schemas.rubric import RubricSpec
from calibrated_judge.schemas.trace import PairwiseTrace
from calibrated_judge.schemas.verdict import PairwiseResult


def _resolve_pairwise_consistency(
    forward_choice: str,
    swapped_choice: str,
) -> tuple[Literal["A", "B", "TIE", "INCONSISTENT"], bool]:
    if forward_choice == "A" and swapped_choice == "B":
        return "A", True
    if forward_choice == "B" and swapped_choice == "A":
        return "B", True
    if forward_choice == "TIE" and swapped_choice == "TIE":
        return "TIE", True
    return "INCONSISTENT", False


class PairwiseEvaluator:
    """Dual-order ``(A, B)`` / ``(B, A)`` pairwise evaluator detecting position bias."""

    def __init__(self, engine: JudgeEngine) -> None:
        self.engine = engine

    async def evaluate_one(
        self,
        pair: PairwiseTrace,
        rubric: RubricSpec,
    ) -> PairwiseResult:
        """Evaluate a single ``PairwiseTrace`` in both candidate orders."""
        if rubric.mode != "pairwise":
            raise ValueError(
                "PairwiseEvaluator.evaluate_one requires rubric.mode == 'pairwise', "
                f"got {rubric.mode!r}."
            )

        grounding_payloads = [
            pair.task_input,
            pair.candidate_a.candidate_output,
            pair.candidate_b.candidate_output,
        ]

        fwd_sys, fwd_usr = render_pairwise_prompts(pair, rubric, swap_order=False)
        forward_verdict = await self.engine._score_raw_prompt(
            trace_id=pair.pair_id,
            rubric=rubric,
            system_prompt=fwd_sys,
            user_prompt=fwd_usr,
            grounding_payloads=grounding_payloads,
            pair_order="fwd",
        )

        swp_sys, swp_usr = render_pairwise_prompts(pair, rubric, swap_order=True)
        swapped_verdict = await self.engine._score_raw_prompt(
            trace_id=pair.pair_id,
            rubric=rubric,
            system_prompt=swp_sys,
            user_prompt=swp_usr,
            grounding_payloads=grounding_payloads,
            pair_order="swap",
        )

        final_preference, is_order_consistent = _resolve_pairwise_consistency(
            forward_verdict.verdict,
            swapped_verdict.verdict,
        )
        return PairwiseResult(
            pair_id=pair.pair_id,
            rubric_id=rubric.rubric_id,
            forward_verdict=forward_verdict,
            swapped_verdict=swapped_verdict,
            final_preference=final_preference,
            is_order_consistent=is_order_consistent,
        )

    async def evaluate_batch(
        self,
        pairs: Sequence[PairwiseTrace],
        rubric: RubricSpec,
    ) -> list[PairwiseResult]:
        """Evaluate a sequence of ``PairwiseTrace`` pairs with bounded concurrency."""
        if rubric.mode != "pairwise":
            raise ValueError(
                "PairwiseEvaluator.evaluate_batch requires rubric.mode == 'pairwise', "
                f"got {rubric.mode!r}."
            )
        if not pairs:
            return []

        semaphore = asyncio.Semaphore(self.engine.max_concurrency)

        async def _run(pair: PairwiseTrace) -> PairwiseResult:
            async with semaphore:
                return await self.evaluate_one(pair, rubric)

        return list(await asyncio.gather(*(_run(pair) for pair in pairs)))
