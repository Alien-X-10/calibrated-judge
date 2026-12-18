from __future__ import annotations

from typing import ClassVar

from calibrated_judge.adapters.base import BaseTraceAdapter, FieldSpec
from calibrated_judge.schemas.trace import SourceApp


class OmniRAGAdapter(BaseTraceAdapter):
    """Trace adapter for OmniRAG question-answering and retrieval traces."""

    source_app: ClassVar[SourceApp] = "omnirag"
    task_input_fields: ClassVar[tuple[FieldSpec, ...]] = (
        FieldSpec("question", aliases=("query",), required=True),
        FieldSpec("retrieved_chunks", aliases=("chunks", "contexts"), required=True),
    )
    candidate_output_fields: ClassVar[tuple[FieldSpec, ...]] = (
        FieldSpec("final_answer", aliases=("answer", "response"), required=True),
        FieldSpec("citations", aliases=(), required=False),
    )
