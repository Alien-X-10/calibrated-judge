from __future__ import annotations

from typing import ClassVar

from calibrated_judge.adapters.base import BaseTraceAdapter, FieldSpec
from calibrated_judge.schemas.trace import SourceApp


class SQLDistillAdapter(BaseTraceAdapter):
    """Trace adapter for SQLDistill text-to-SQL reasoning and query generation traces."""

    source_app: ClassVar[SourceApp] = "sqldistill"
    task_input_fields: ClassVar[tuple[FieldSpec, ...]] = (
        FieldSpec("ddl", aliases=("schema", "table_ddl"), required=True),
        FieldSpec("question", aliases=("query",), required=True),
    )
    candidate_output_fields: ClassVar[tuple[FieldSpec, ...]] = (
        FieldSpec("reasoning", aliases=("cot", "thought"), required=True),
        FieldSpec("sql", aliases=("predicted_sql", "query_sql"), required=True),
    )
