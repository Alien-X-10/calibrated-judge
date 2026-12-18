from __future__ import annotations

import json
import logging
import re
from collections.abc import Mapping, Sequence
from typing import Any

from calibrated_judge.schemas.rubric import RubricSpec
from calibrated_judge.schemas.trace import EvalTrace, PairwiseTrace

PROMPT_VERSION = "v1"

logger = logging.getLogger(__name__)

_ANCHOR_ORDER: dict[str, tuple[str, ...]] = {
    "pointwise_binary": ("PASS", "FAIL"),
    "pointwise_scale": ("1", "2", "3", "4", "5"),
    "pairwise": ("A", "B", "TIE"),
}

_FENCE_PATTERN = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
_MAX_BAD_OUTPUT_CHARS = 2000


def build_verdict_json_schema(rubric: RubricSpec) -> dict[str, Any]:
    """Build a strict JSON Schema for structured judge verdict output."""
    if rubric.mode == "pointwise_binary":
        verdict_schema: dict[str, Any] = {
            "type": "string",
            "enum": ["PASS", "FAIL"],
            "description": "Binary evaluation decision matching the rubric anchors.",
        }
        score_schema: dict[str, Any] = {
            "type": ["integer", "null"],
            "description": "Null for binary rubrics (no numeric scale score).",
        }
    elif rubric.mode == "pointwise_scale":
        verdict_schema = {
            "type": "string",
            "enum": ["PASS", "FAIL"],
            "description": (
                "Derived binary decision: PASS if score >= pass_threshold, else FAIL."
            ),
        }
        score_schema = {
            "type": "integer",
            "minimum": 1,
            "maximum": 5,
            "description": "Integer rubric score from 1 (lowest) to 5 (highest).",
        }
    elif rubric.mode == "pairwise":
        verdict_schema = {
            "type": "string",
            "enum": ["A", "B", "TIE"],
            "description": "Preferred candidate response ('A', 'B', or 'TIE').",
        }
        score_schema = {
            "type": ["integer", "null"],
            "description": "Null for pairwise comparison rubrics.",
        }
    else:
        raise ValueError(f"Unsupported rubric mode: {rubric.mode!r}.")

    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["verdict", "score", "evidence_quote", "rationale"],
        "properties": {
            "verdict": verdict_schema,
            "score": score_schema,
            "evidence_quote": {
                "type": "string",
                "description": (
                    "Short verbatim quote copied directly from the provided input or output."
                ),
            },
            "rationale": {
                "type": "string",
                "description": "Concise justification citing specific rubric criteria.",
            },
        },
    }


def _format_field_value(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        if not value:
            return "[]"
        return "\n".join(f"[{idx}] {item}" for idx, item in enumerate(value))
    return json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True)


def _format_selected_fields(
    payload: Mapping[str, Any],
    fields: Sequence[str],
    *,
    section_title: str,
    trace_id: str,
) -> str:
    lines: list[str] = [f"## {section_title}"]
    if not fields:
        lines.append("(no fields configured)")
        return "\n".join(lines)

    for field in fields:
        if field in payload:
            rendered = _format_field_value(payload[field])
        else:
            logger.warning(
                "Trace %r is missing configured %s field %r.",
                trace_id,
                section_title,
                field,
            )
            rendered = "[not provided]"
        lines.append(f"### {field}\n{rendered}")
    return "\n".join(lines)


def _format_rubric_section(rubric: RubricSpec) -> str:
    lines: list[str] = [
        "## Rubric",
        f"rubric_id: {rubric.rubric_id}",
        f"version: {rubric.version}",
        f"mode: {rubric.mode}",
    ]
    if rubric.pass_threshold is not None:
        lines.append(f"pass_threshold: {rubric.pass_threshold}")
    lines.append(f"description: {rubric.description}")
    lines.append("")
    lines.append("### Criteria")
    for criterion in rubric.criteria:
        lines.append(f"- [{criterion.id}] {criterion.text}")
    lines.append("")
    lines.append("### Scoring Anchors")
    for key in _ANCHOR_ORDER[rubric.mode]:
        lines.append(f"- {key}: {rubric.anchors[key]}")
    return "\n".join(lines)


def render_pointwise_prompts(trace: EvalTrace, rubric: RubricSpec) -> tuple[str, str]:
    """Deterministically render ``(system_prompt, user_prompt)`` for pointwise scoring."""
    if rubric.mode not in ("pointwise_binary", "pointwise_scale"):
        raise ValueError(
            "render_pointwise_prompts requires rubric.mode to be "
            f"'pointwise_binary' or 'pointwise_scale', got {rubric.mode!r}."
        )

    if rubric.mode == "pointwise_binary":
        verdict_rules = (
            '- "verdict": "PASS" or "FAIL"\n'
            '- "score": null'
        )
    else:
        verdict_rules = (
            f'- "verdict": "PASS" if score >= {rubric.pass_threshold}, else "FAIL"\n'
            '- "score": integer from 1 to 5 inclusive'
        )

    system_prompt = (
        "You are a calibrated, impartial evaluation judge.\n"
        "Evaluate the candidate output strictly against the rubric criteria and anchors.\n"
        "Do NOT reward unnecessary length, verbosity, formatting polish, or confident tone; "
        "judge substance and factual/technical accuracy only.\n"
        "Copy a short, exact verbatim substring from the provided task input or candidate output "
        'into "evidence_quote" that supports your judgment.\n'
        "Return ONLY a single valid JSON object (no markdown fences, no commentary) "
        "with exactly these keys:\n"
        f"{verdict_rules}\n"
        '- "evidence_quote": verbatim substring from the input or candidate output\n'
        '- "rationale": concise explanation grounded in the rubric criteria'
    )

    sections = [
        _format_rubric_section(rubric),
        _format_selected_fields(
            trace.task_input,
            rubric.input_fields,
            section_title="Task Input",
            trace_id=trace.trace_id,
        ),
        _format_selected_fields(
            trace.candidate_output,
            rubric.output_fields,
            section_title="Candidate Output",
            trace_id=trace.trace_id,
        ),
    ]
    user_prompt = "\n\n".join(sections)
    return system_prompt, user_prompt


def render_pairwise_prompts(
    pair: PairwiseTrace,
    rubric: RubricSpec,
    *,
    swap_order: bool = False,
) -> tuple[str, str]:
    """Deterministically render ``(system_prompt, user_prompt)`` for pairwise comparison.

    When ``swap_order`` is ``True``, ``candidate_b`` is presented as ``Response A`` and
    ``candidate_a`` is presented as ``Response B``. Candidate ``system_id`` values are
    never included in the rendered prompts.
    """
    if rubric.mode != "pairwise":
        raise ValueError(
            "render_pairwise_prompts requires rubric.mode == 'pairwise', "
            f"got {rubric.mode!r}."
        )

    first_candidate = pair.candidate_b if swap_order else pair.candidate_a
    second_candidate = pair.candidate_a if swap_order else pair.candidate_b

    system_prompt = (
        "You are a calibrated, impartial pairwise evaluation judge.\n"
        "Compare Response A and Response B strictly against the rubric criteria and anchors.\n"
        "Ignore presentation order and do NOT favor longer, more verbose, or stylistically "
        "polished responses over concise, accurate ones.\n"
        "Copy a short, exact verbatim substring from the task input, Response A, or Response B "
        'into "evidence_quote" that supports your comparison.\n'
        "Return ONLY a single valid JSON object (no markdown fences, no commentary) "
        "with exactly these keys:\n"
        '- "verdict": "A", "B", or "TIE"\n'
        '- "score": null\n'
        '- "evidence_quote": verbatim substring from the input or one of the responses\n'
        '- "rationale": concise comparison grounded in the rubric criteria'
    )

    sections = [
        _format_rubric_section(rubric),
        _format_selected_fields(
            pair.task_input,
            rubric.input_fields,
            section_title="Task Input",
            trace_id=pair.pair_id,
        ),
        _format_selected_fields(
            first_candidate.candidate_output,
            rubric.output_fields,
            section_title="Response A",
            trace_id=pair.pair_id,
        ),
        _format_selected_fields(
            second_candidate.candidate_output,
            rubric.output_fields,
            section_title="Response B",
            trace_id=pair.pair_id,
        ),
    ]
    user_prompt = "\n\n".join(sections)
    return system_prompt, user_prompt


def render_repair_prompt(
    original_user_prompt: str,
    bad_output: str,
    error_message: str,
) -> str:
    """Render a concise repair prompt detailing the validation error and original task."""
    snippet = bad_output.strip()
    if len(snippet) > _MAX_BAD_OUTPUT_CHARS:
        snippet = snippet[:_MAX_BAD_OUTPUT_CHARS] + "\n... [truncated]"

    return (
        "Your previous JSON response failed strict schema validation and must be fixed.\n\n"
        f"Validation error:\n{error_message}\n\n"
        f"Previous invalid output:\n{snippet}\n\n"
        "Return ONLY a single valid JSON object matching the required schema "
        "(with keys verdict, score, evidence_quote, rationale). "
        "Do not wrap in markdown fences or include extra prose.\n\n"
        f"Original evaluation context:\n{original_user_prompt}"
    )


def _iter_balanced_braces(text: str) -> list[str]:
    """Return balanced ``{...}`` substrings while respecting JSON string escapes."""
    candidates: list[str] = []
    idx = 0
    length = len(text)
    while idx < length:
        if text[idx] != "{":
            idx += 1
            continue

        depth = 0
        in_string = False
        escaped = False
        end_idx: int | None = None
        for pos in range(idx, length):
            ch = text[pos]
            if in_string:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_string = False
                continue

            if ch == '"':
                in_string = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end_idx = pos
                    break

        if end_idx is not None:
            candidates.append(text[idx : end_idx + 1])
            idx = end_idx + 1
        else:
            next_open = text.find("{", idx + 1)
            if next_open == -1:
                break
            idx = next_open
    return candidates


def extract_json_text(raw_text: str) -> str:
    """Strip markdown fences or surrounding prose around the outermost JSON object."""
    stripped = raw_text.strip()
    if not stripped:
        return ""

    # Check fenced code blocks first (e.g., ```json ... ```).
    fenced_blocks = [match.group(1).strip() for match in _FENCE_PATTERN.finditer(stripped)]
    search_targets = [*fenced_blocks, stripped] if fenced_blocks else [stripped]

    for target in search_targets:
        if target.startswith("{") and target.endswith("}"):
            try:
                parsed = json.loads(target)
                if isinstance(parsed, dict):
                    return target
            except json.JSONDecodeError:
                pass

        for candidate in _iter_balanced_braces(target):
            try:
                parsed = json.loads(candidate)
                if isinstance(parsed, dict):
                    return candidate
            except json.JSONDecodeError:
                continue

    # Fallback when JSON is malformed so downstream json.loads surfaces the exact error.
    primary = fenced_blocks[0] if fenced_blocks else stripped
    first_brace = primary.find("{")
    last_brace = primary.rfind("}")
    if first_brace != -1:
        if last_brace > first_brace:
            return primary[first_brace : last_brace + 1].strip()
        return primary[first_brace:].strip()
    return primary
