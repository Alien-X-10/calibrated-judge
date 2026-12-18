from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from calibrated_judge.backends.base import JudgeBackend
from calibrated_judge.engine.prompts import (
    PROMPT_VERSION,
    build_verdict_json_schema,
    extract_json_text,
    render_pointwise_prompts,
    render_repair_prompt,
)
from calibrated_judge.schemas.rubric import RubricSpec
from calibrated_judge.schemas.trace import EvalTrace
from calibrated_judge.schemas.verdict import JudgeVerdict
from calibrated_judge.storage.cache import VerdictCache, make_cache_key

_WHITESPACE_RE = re.compile(r"\s+")
_REQUIRED_VERDICT_KEYS = frozenset({"verdict", "score", "evidence_quote", "rationale"})
_MIN_QUOTE_CHARS = 3
_MAX_CONTEXT_RAW_CHARS = 500


def _normalize_text(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", text).strip().lower()


def _iter_string_leaves(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, Mapping):
        for item in value.values():
            yield from _iter_string_leaves(item)
    elif isinstance(value, (list, tuple, set, frozenset)):
        for item in value:
            yield from _iter_string_leaves(item)


def check_quote_grounded(evidence_quote: str, payloads: Sequence[dict[str, Any]]) -> bool:
    """Verify whether ``evidence_quote`` appears verbatim (modulo whitespace/case) in payloads."""
    if not isinstance(evidence_quote, str):
        return False

    normalized_quote = _normalize_text(evidence_quote)
    if len(normalized_quote) < _MIN_QUOTE_CHARS:
        return False

    normalized_leaves: list[str] = []
    for payload in payloads:
        for leaf in _iter_string_leaves(payload):
            normalized_leaf = _normalize_text(leaf)
            if normalized_leaf:
                if normalized_quote in normalized_leaf:
                    return True
                normalized_leaves.append(normalized_leaf)

    if not normalized_leaves:
        return False
    corpus = " ".join(normalized_leaves)
    return normalized_quote in corpus


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_and_normalize_payload(
    raw_data: Any,
    rubric: RubricSpec,
) -> tuple[Literal["PASS", "FAIL", "A", "B", "TIE"], int | None, str, str]:
    if not isinstance(raw_data, dict):
        raise ValueError(f"Expected a JSON object, got {type(raw_data).__name__}.")

    actual_keys = frozenset(raw_data.keys())
    missing_keys = sorted(_REQUIRED_VERDICT_KEYS - actual_keys)
    if missing_keys:
        raise ValueError(f"Missing required JSON keys: {missing_keys}.")
    extra_keys = sorted(actual_keys - _REQUIRED_VERDICT_KEYS)
    if extra_keys:
        raise ValueError(f"Unexpected extra JSON keys: {extra_keys}.")

    evidence_quote = raw_data["evidence_quote"]
    if not isinstance(evidence_quote, str):
        raise ValueError("'evidence_quote' must be a string.")

    rationale = raw_data["rationale"]
    if not isinstance(rationale, str):
        raise ValueError("'rationale' must be a string.")

    raw_verdict = raw_data["verdict"]
    raw_score = raw_data["score"]

    if rubric.mode == "pointwise_binary":
        if raw_verdict not in ("PASS", "FAIL"):
            raise ValueError(
                f"Invalid verdict {raw_verdict!r} for mode='pointwise_binary'; "
                "expected 'PASS' or 'FAIL'."
            )
        if raw_score is not None and not _is_strict_int(raw_score):
            raise ValueError(
                f"Invalid score {raw_score!r} for mode='pointwise_binary'; "
                "expected integer or null."
            )
        verdict: Literal["PASS", "FAIL", "A", "B", "TIE"] = raw_verdict
        score: int | None = raw_score
    elif rubric.mode == "pointwise_scale":
        if raw_verdict not in ("PASS", "FAIL"):
            raise ValueError(
                f"Invalid verdict {raw_verdict!r} for mode='pointwise_scale'; "
                "expected 'PASS' or 'FAIL'."
            )
        if not _is_strict_int(raw_score) or not (1 <= raw_score <= 5):
            raise ValueError(
                f"Invalid score {raw_score!r} for mode='pointwise_scale'; "
                "expected integer in 1..5."
            )
        assert rubric.pass_threshold is not None
        verdict = "PASS" if raw_score >= rubric.pass_threshold else "FAIL"
        score = raw_score
    elif rubric.mode == "pairwise":
        if raw_verdict not in ("A", "B", "TIE"):
            raise ValueError(
                f"Invalid verdict {raw_verdict!r} for mode='pairwise'; "
                "expected 'A', 'B', or 'TIE'."
            )
        if raw_score is not None and not _is_strict_int(raw_score):
            raise ValueError(
                f"Invalid score {raw_score!r} for mode='pairwise'; "
                "expected integer or null."
            )
        verdict = raw_verdict
        score = raw_score
    else:
        raise ValueError(f"Unsupported rubric mode: {rubric.mode!r}.")

    return verdict, score, evidence_quote, rationale


class JudgeEngine:
    """Async judge execution engine with SQLite caching, JSON repair, and quote grounding."""

    def __init__(
        self,
        backend: JudgeBackend,
        cache_path: str | Path | None = None,
        cache: VerdictCache | None = None,
        max_concurrency: int = 4,
        max_repair_retries: int = 2,
        temperature: float = 0.0,
    ) -> None:
        if max_concurrency < 1:
            raise ValueError(f"max_concurrency must be >= 1, got {max_concurrency}.")
        if max_repair_retries < 0:
            raise ValueError(f"max_repair_retries must be >= 0, got {max_repair_retries}.")

        self.backend = backend
        self.max_concurrency = max_concurrency
        self.max_repair_retries = max_repair_retries
        self.temperature = temperature

        if cache is not None:
            self.cache: VerdictCache | None = cache
            self._owns_cache = False
        elif cache_path is not None:
            self.cache = VerdictCache(cache_path)
            self._owns_cache = True
        else:
            self.cache = None
            self._owns_cache = False

    def close(self) -> None:
        """Close the internal ``VerdictCache`` if created by this engine."""
        if self._owns_cache and self.cache is not None:
            self.cache.close()

    async def aclose(self) -> None:
        """Async close hook closing any internally owned ``VerdictCache``."""
        self.close()

    def __enter__(self) -> JudgeEngine:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    async def __aenter__(self) -> JudgeEngine:
        return self

    async def __aexit__(self, *args: object) -> None:
        await self.aclose()

    async def _score_raw_prompt(
        self,
        *,
        trace_id: str,
        rubric: RubricSpec,
        system_prompt: str,
        user_prompt: str,
        grounding_payloads: Sequence[dict[str, Any]],
        pair_order: str = "pointwise",
    ) -> JudgeVerdict:
        """Execute cached judge scoring with JSON extraction and bounded repair retries."""
        cache_key = make_cache_key(
            trace_id=trace_id,
            rubric_hash=rubric.rubric_hash,
            backend_id=self.backend.backend_id,
            model_name=self.backend.model_name,
            prompt_version=PROMPT_VERSION,
            pair_order=pair_order,
        )
        if self.cache is not None:
            cached_verdict = self.cache.get(cache_key)
            if cached_verdict is not None:
                return cached_verdict

        json_schema = build_verdict_json_schema(rubric)
        current_user_prompt = user_prompt
        total_latency_ms = 0.0
        total_prompt_tokens = 0
        total_completion_tokens = 0

        max_attempts = self.max_repair_retries + 1
        for attempt in range(max_attempts):
            raw_resp = await self.backend.generate_json(
                system_prompt=system_prompt,
                user_prompt=current_user_prompt,
                json_schema=json_schema,
                temperature=self.temperature,
            )
            total_latency_ms += raw_resp.latency_ms
            total_prompt_tokens += raw_resp.prompt_tokens
            total_completion_tokens += raw_resp.completion_tokens

            try:
                cleaned_text = extract_json_text(raw_resp.raw_text)
                parsed = json.loads(cleaned_text)
                verdict, score, evidence_quote, rationale = _validate_and_normalize_payload(
                    parsed, rubric
                )
            except (json.JSONDecodeError, ValueError) as exc:
                error_msg = str(exc)
                if attempt < self.max_repair_retries:
                    current_user_prompt = render_repair_prompt(
                        user_prompt,
                        raw_resp.raw_text,
                        error_msg,
                    )
                    continue

                raw_preview = raw_resp.raw_text.strip()
                if len(raw_preview) > _MAX_CONTEXT_RAW_CHARS:
                    raw_preview = raw_preview[:_MAX_CONTEXT_RAW_CHARS] + "..."
                raise ValueError(
                    "Judge response remained invalid after "
                    f"{max_attempts} attempt(s) (trace_id={trace_id!r}, "
                    f"rubric_id={rubric.rubric_id!r}, pair_order={pair_order!r}, "
                    f"backend_id={raw_resp.backend_id!r}, model_name={raw_resp.model_name!r}, "
                    f"error={error_msg!r}, last_raw_output={raw_preview!r})."
                ) from exc

            result = JudgeVerdict(
                trace_id=trace_id,
                rubric_id=rubric.rubric_id,
                rubric_hash=rubric.rubric_hash,
                backend_id=raw_resp.backend_id,
                model_name=raw_resp.model_name,
                verdict=verdict,
                score=score,
                evidence_quote=evidence_quote,
                rationale=rationale,
                quote_grounded=check_quote_grounded(evidence_quote, grounding_payloads),
                latency_ms=total_latency_ms,
                prompt_tokens=total_prompt_tokens,
                completion_tokens=total_completion_tokens,
                cached=False,
            )
            if self.cache is not None:
                self.cache.put(cache_key, result)
            return result

        raise AssertionError("Unreachable repair loop termination.")

    async def score_one(self, trace: EvalTrace, rubric: RubricSpec) -> JudgeVerdict:
        """Score a single ``EvalTrace`` against a pointwise ``RubricSpec``."""
        if rubric.mode not in ("pointwise_binary", "pointwise_scale"):
            raise ValueError(
                "JudgeEngine.score_one requires rubric.mode to be 'pointwise_binary' or "
                f"'pointwise_scale', got {rubric.mode!r}."
            )
        system_prompt, user_prompt = render_pointwise_prompts(trace, rubric)
        return await self._score_raw_prompt(
            trace_id=trace.trace_id,
            rubric=rubric,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            grounding_payloads=[trace.task_input, trace.candidate_output],
            pair_order="pointwise",
        )

    async def score_batch(
        self,
        traces: Sequence[EvalTrace],
        rubric: RubricSpec,
    ) -> list[JudgeVerdict]:
        """Score a sequence of ``EvalTrace`` objects with bounded concurrency in input order."""
        if rubric.mode not in ("pointwise_binary", "pointwise_scale"):
            raise ValueError(
                "JudgeEngine.score_batch requires rubric.mode to be 'pointwise_binary' or "
                f"'pointwise_scale', got {rubric.mode!r}."
            )
        if not traces:
            return []

        semaphore = asyncio.Semaphore(self.max_concurrency)

        async def _run(trace: EvalTrace) -> JudgeVerdict:
            async with semaphore:
                return await self.score_one(trace, rubric)

        return list(await asyncio.gather(*(_run(trace) for trace in traces)))
