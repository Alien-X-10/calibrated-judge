from __future__ import annotations

import re
from collections.abc import Iterator, Mapping
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SourceApp = Literal["omnirag", "autoswe", "sqldistill", "custom"]

_TOKEN_PATTERN = re.compile(r"\w+|[^\w\s]")


def _iter_string_values(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, Mapping):
        for item in value.values():
            yield from _iter_string_values(item)
    elif isinstance(value, (list, tuple, set, frozenset)):
        for item in value:
            yield from _iter_string_values(item)


def estimate_tokens(payload: dict[str, Any]) -> int:
    """Compute a deterministic regex-based token count over string values in ``payload``."""
    return sum(len(_TOKEN_PATTERN.findall(text)) for text in _iter_string_values(payload))


def _populate_output_token_count(data: Any) -> Any:
    if isinstance(data, Mapping) and data.get("output_token_count") is None:
        candidate_output = data.get("candidate_output")
        if isinstance(candidate_output, dict):
            return {**data, "output_token_count": estimate_tokens(candidate_output)}
    return data


class EvalTrace(BaseModel):
    """Normalized single-candidate evaluation trace."""

    model_config = ConfigDict(frozen=True)

    trace_id: str
    source_app: SourceApp
    task_input: dict[str, Any]
    candidate_output: dict[str, Any]
    metadata: dict[str, Any] = Field(default_factory=dict)
    output_token_count: int = Field(default=0, ge=0)

    @field_validator("trace_id")
    @classmethod
    def _validate_trace_id_non_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("trace_id must be non-empty.")
        return value

    @model_validator(mode="before")
    @classmethod
    def _auto_compute_token_count(cls, data: Any) -> Any:
        return _populate_output_token_count(data)


class PairwiseCandidate(BaseModel):
    """One candidate response in a pairwise evaluation trace."""

    model_config = ConfigDict(frozen=True)

    system_id: str
    candidate_output: dict[str, Any]
    output_token_count: int = Field(default=0, ge=0)

    @model_validator(mode="before")
    @classmethod
    def _auto_compute_token_count(cls, data: Any) -> Any:
        return _populate_output_token_count(data)


class PairwiseTrace(BaseModel):
    """Normalized pairwise comparison trace between two candidate outputs."""

    model_config = ConfigDict(frozen=True)

    pair_id: str
    source_app: SourceApp
    task_input: dict[str, Any]
    candidate_a: PairwiseCandidate
    candidate_b: PairwiseCandidate
    human_preference: Literal["A", "B", "TIE"] | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class HumanLabel(BaseModel):
    """Human annotation label or score for calibrating judge verdicts."""

    model_config = ConfigDict(frozen=True)

    trace_id: str
    rubric_id: str
    annotator_id: str = "human_1"
    label: Literal["PASS", "FAIL"] | None = None
    score: int | None = None
    notes: str = ""

    @model_validator(mode="after")
    def _require_label_or_score(self) -> HumanLabel:
        if self.label is None and self.score is None:
            raise ValueError("At least one of 'label' or 'score' must be provided.")
        return self
