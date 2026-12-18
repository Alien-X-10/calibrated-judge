from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Protocol, runtime_checkable

from calibrated_judge.schemas.trace import EvalTrace, SourceApp


@dataclass(frozen=True)
class FieldSpec:
    """Declarative specification for extracting one canonical field from a raw record."""

    canonical_key: str
    aliases: tuple[str, ...] = ()
    required: bool = True


def _extract_field(
    record: Mapping[str, Any],
    canonical_key: str,
    aliases: Sequence[str] = (),
    field_map: Mapping[str, str] | None = None,
    required: bool = True,
) -> tuple[Any, str | None]:
    """Extract a field checking ``field_map`` first, then ``canonical_key``, then ``aliases``.

    Returns ``(value, matched_key)``. When ``required`` is ``False`` and no key is
    present, returns ``(None, None)``.
    """
    candidates: list[str] = []
    if field_map and canonical_key in field_map:
        candidates.append(field_map[canonical_key])
    if canonical_key not in candidates:
        candidates.append(canonical_key)
    for alias in aliases:
        if alias not in candidates:
            candidates.append(alias)

    for key in candidates:
        if key in record:
            value = record[key]
            if required and value is None:
                continue
            return value, key

    if required:
        tried = ", ".join(repr(k) for k in candidates)
        raise ValueError(
            f"Missing required field '{canonical_key}' (checked keys: {tried})."
        )
    return None, None


def _deterministic_trace_id(source_app: SourceApp, record: Mapping[str, Any]) -> str:
    canonical = json.dumps(
        dict(record),
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return f"{source_app}_{digest[:12]}"


@runtime_checkable
class TraceAdapter(Protocol):
    """Protocol for converting raw application records and JSONL files into ``EvalTrace``."""

    def from_record(
        self,
        record: dict[str, Any],
        field_map: dict[str, str] | None = None,
    ) -> EvalTrace: ...

    def load_jsonl(
        self,
        path: str | Path,
        field_map: dict[str, str] | None = None,
    ) -> list[EvalTrace]: ...


class BaseTraceAdapter:
    """Shared base implementation for declarative JSONL trace adapters."""

    source_app: ClassVar[SourceApp]
    task_input_fields: ClassVar[tuple[FieldSpec, ...]] = ()
    candidate_output_fields: ClassVar[tuple[FieldSpec, ...]] = ()

    def __init__(self, field_map: Mapping[str, str] | None = None) -> None:
        self.field_map: dict[str, str] = dict(field_map) if field_map else {}

    def _extract_group(
        self,
        record: Mapping[str, Any],
        specs: Sequence[FieldSpec],
        merged_map: Mapping[str, str],
        consumed: set[str],
    ) -> dict[str, Any]:
        extracted: dict[str, Any] = {}
        for spec in specs:
            value, matched_key = _extract_field(
                record,
                spec.canonical_key,
                spec.aliases,
                merged_map,
                required=spec.required,
            )
            if matched_key is not None:
                consumed.add(matched_key)
                if spec.required or value is not None:
                    extracted[spec.canonical_key] = value
        return extracted

    def from_record(
        self,
        record: Mapping[str, Any],
        field_map: Mapping[str, str] | None = None,
    ) -> EvalTrace:
        """Convert one raw trace mapping into a normalized ``EvalTrace``."""
        merged_map = {**self.field_map, **(field_map or {})}
        consumed: set[str] = set()

        raw_trace_id, id_key = _extract_field(
            record,
            "trace_id",
            (),
            merged_map,
            required=False,
        )
        if id_key is not None:
            consumed.add(id_key)

        if isinstance(raw_trace_id, str) and raw_trace_id.strip():
            trace_id = raw_trace_id
        elif raw_trace_id is not None and str(raw_trace_id).strip():
            trace_id = str(raw_trace_id)
        else:
            trace_id = _deterministic_trace_id(self.source_app, record)

        task_input = self._extract_group(
            record, self.task_input_fields, merged_map, consumed
        )
        candidate_output = self._extract_group(
            record, self.candidate_output_fields, merged_map, consumed
        )
        metadata = {k: v for k, v in record.items() if k not in consumed}

        return EvalTrace(
            trace_id=trace_id,
            source_app=self.source_app,
            task_input=task_input,
            candidate_output=candidate_output,
            metadata=metadata,
        )

    def load_jsonl(
        self,
        path: str | Path,
        field_map: Mapping[str, str] | None = None,
    ) -> list[EvalTrace]:
        """Load and normalize all trace records from a JSONL file."""
        jsonl_path = Path(path)
        traces: list[EvalTrace] = []
        with jsonl_path.open("r", encoding="utf-8") as fh:
            for line_no, raw_line in enumerate(fh, start=1):
                stripped = raw_line.strip()
                if not stripped:
                    continue
                try:
                    parsed = json.loads(stripped)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Invalid JSON on line {line_no} of '{jsonl_path}': {exc}"
                    ) from exc
                if not isinstance(parsed, dict):
                    raise ValueError(
                        f"Expected JSON object on line {line_no} of '{jsonl_path}', "
                        f"got {type(parsed).__name__}."
                    )
                traces.append(self.from_record(parsed, field_map=field_map))
        return traces
