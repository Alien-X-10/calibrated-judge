from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class JudgeVerdict(BaseModel):
    """Structured LLM-as-judge decision for a single evaluation call."""

    model_config = ConfigDict(frozen=True)

    trace_id: str
    rubric_id: str
    rubric_hash: str
    backend_id: str
    model_name: str
    verdict: Literal["PASS", "FAIL", "A", "B", "TIE"]
    score: int | None = None
    evidence_quote: str
    rationale: str
    quote_grounded: bool = False
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached: bool = False

    def to_binary(self, pass_threshold: int | None = None) -> int:
        """Convert pointwise verdict or score into a binary ``1``/``0`` outcome."""
        if pass_threshold is not None:
            if self.score is None:
                raise ValueError("Cannot apply pass_threshold when score is None.")
            return 1 if self.score >= pass_threshold else 0
        if self.verdict == "PASS":
            return 1
        if self.verdict == "FAIL":
            return 0
        raise ValueError(f"Cannot convert pairwise verdict '{self.verdict}' to binary.")


class PairwiseResult(BaseModel):
    """Position-swapped pairwise judgment result combining forward and swapped runs."""

    model_config = ConfigDict(frozen=True)

    pair_id: str
    rubric_id: str
    forward_verdict: JudgeVerdict
    swapped_verdict: JudgeVerdict
    final_preference: Literal["A", "B", "TIE", "INCONSISTENT"]
    is_order_consistent: bool


class AgreementResult(BaseModel):
    """Inter-annotator or judge-human agreement metric summary."""

    model_config = ConfigDict(frozen=True)

    metric: str
    value: float | None
    ci_low: float | None
    ci_high: float | None
    n_units: int
    ci_level: float
    warnings: list[str] = Field(default_factory=list)


class CalibrationReport(BaseModel):
    """Rogan-Gladen prevalence calibration and judge sensitivity/specificity summary."""

    model_config = ConfigDict(frozen=True)

    raw_pass_rate: float
    calibrated_pass_rate: float | None
    ci_low: float | None
    ci_high: float | None
    delta_se: float | None
    tpr: float | None
    tnr: float | None
    youden_j: float | None
    tp: int
    fn: int
    tn: int
    fp: int
    n_cal: int
    n_target: int
    unstable_boot_fraction: float = 0.0
    warnings: list[str] = Field(default_factory=list)


class PositionBiasReport(BaseModel):
    """Pairwise slot-position bias diagnostics across forward and swapped evaluations."""

    model_config = ConfigDict(frozen=True)

    n_pairs: int
    consistent_a: int
    consistent_b: int
    consistent_tie: int
    inconsistent: int
    flip_rate: float
    slot1_bias_rate: float
    slot2_bias_rate: float
    debiased_win_rate_a_consistent_only: float
    debiased_win_rate_a_conservative: float


class VerbosityBiasReport(BaseModel):
    """Pointwise correlation diagnostics between output length and judge verdict/score."""

    model_config = ConfigDict(frozen=True)

    n_samples: int
    spearman_rho: float | None
    spearman_p: float | None
    excess_verbosity_rho: float | None = None
    excess_verbosity_p: float | None = None
    warnings: list[str] = Field(default_factory=list)


class PairwiseVerbosityReport(BaseModel):
    """Pairwise correlation diagnostics between candidate length difference and win rate."""

    model_config = ConfigDict(frozen=True)

    n_consistent_pairs: int
    spearman_rho: float | None
    spearman_p: float | None
    longer_candidate_win_rate: float | None
    warnings: list[str] = Field(default_factory=list)
