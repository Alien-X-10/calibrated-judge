from __future__ import annotations

from typing import ClassVar

from calibrated_judge.adapters.base import BaseTraceAdapter, FieldSpec
from calibrated_judge.schemas.trace import SourceApp


class AutoSWEAdapter(BaseTraceAdapter):
    """Trace adapter for AutoSWE agent trajectories and generated patches."""

    source_app: ClassVar[SourceApp] = "autoswe"
    task_input_fields: ClassVar[tuple[FieldSpec, ...]] = (
        FieldSpec("github_issue", aliases=("issue", "problem_statement"), required=True),
        FieldSpec("repo_context", aliases=(), required=False),
    )
    candidate_output_fields: ClassVar[tuple[FieldSpec, ...]] = (
        FieldSpec("agent_steps", aliases=("steps", "trajectory"), required=True),
        FieldSpec("generated_patch", aliases=("patch", "diff"), required=True),
    )
