from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from calibrated_judge.schemas.trace import SourceApp

RubricMode = Literal["pointwise_binary", "pointwise_scale", "pairwise"]

_EXPECTED_ANCHOR_KEYS: dict[RubricMode, frozenset[str]] = {
    "pointwise_binary": frozenset({"PASS", "FAIL"}),
    "pointwise_scale": frozenset({"1", "2", "3", "4", "5"}),
    "pairwise": frozenset({"A", "B", "TIE"}),
}


class CriterionItem(BaseModel):
    """Single evaluation criterion inside a rubric specification."""

    model_config = ConfigDict(frozen=True)

    id: str
    text: str


class RubricSpec(BaseModel):
    """Versioned rubric definition governing judge scoring and prompt fields."""

    model_config = ConfigDict(frozen=True)

    rubric_id: str
    version: str
    source_app: SourceApp
    mode: RubricMode
    pass_threshold: int | None = None
    description: str
    criteria: list[CriterionItem] = Field(..., min_length=1)
    anchors: dict[str, str]
    input_fields: list[str]
    output_fields: list[str]

    @model_validator(mode="after")
    def _validate_mode_constraints(self) -> RubricSpec:
        if self.mode == "pointwise_scale":
            if self.pass_threshold is None or not (1 <= self.pass_threshold <= 5):
                raise ValueError(
                    "pass_threshold is required and must be in 1..5 for mode='pointwise_scale'."
                )
        elif self.pass_threshold is not None:
            raise ValueError(f"pass_threshold must be None for mode='{self.mode}'.")

        expected_keys = _EXPECTED_ANCHOR_KEYS[self.mode]
        actual_keys = frozenset(self.anchors.keys())
        if actual_keys != expected_keys:
            missing = sorted(expected_keys - actual_keys)
            unexpected = sorted(actual_keys - expected_keys)
            raise ValueError(
                f"Invalid anchors keys for mode='{self.mode}': "
                f"expected {sorted(expected_keys)}, missing={missing}, unexpected={unexpected}."
            )
        return self

    @classmethod
    def from_yaml(cls, path: str | Path) -> RubricSpec:
        """Load and validate a ``RubricSpec`` from a YAML file."""
        yaml_path = Path(path)
        with yaml_path.open("r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh)
        if not isinstance(raw, dict):
            raise ValueError(
                f"Expected a YAML mapping in '{yaml_path}', got {type(raw).__name__}."
            )
        return cls.model_validate(raw)

    @property
    def rubric_hash(self) -> str:
        """Return deterministic SHA-256 hex digest of the canonical rubric JSON."""
        canonical = json.dumps(
            self.model_dump(mode="json"),
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
