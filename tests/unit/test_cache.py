from __future__ import annotations

import sqlite3
from pathlib import Path

from calibrated_judge.schemas import JudgeVerdict
from calibrated_judge.storage import VerdictCache, make_cache_key


def _sample_verdict(
    *,
    trace_id: str = "t_1",
    rubric_hash: str = "hash_v1",
    verdict: str = "PASS",
) -> JudgeVerdict:
    return JudgeVerdict(
        trace_id=trace_id,
        rubric_id="faithfulness",
        rubric_hash=rubric_hash,
        backend_id="gemini",
        model_name="gemini-3.8-flash",
        verdict=verdict,  # type: ignore[arg-type]
        evidence_quote="Retained for 90 days.",
        rationale="Supported by retrieved chunk.",
        quote_grounded=True,
        latency_ms=123.4,
        prompt_tokens=200,
        completion_tokens=40,
        cached=False,
    )


class TestVerdictCache:
    def test_wal_mode_enabled_on_file_db(self, tmp_path: Path) -> None:
        db_path = tmp_path / "nested" / "verdicts.db"
        with VerdictCache(db_path):
            pass

        conn = sqlite3.connect(db_path)
        try:
            mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
            assert str(mode).lower() == "wal"
        finally:
            conn.close()

    def test_cache_hit_sets_cached_true_and_rubric_hash_isolates(self) -> None:
        with VerdictCache(":memory:") as cache:
            key_v1 = make_cache_key(
                trace_id="t_1",
                rubric_hash="hash_v1",
                backend_id="gemini",
                model_name="gemini-3.8-flash",
                prompt_version="v1",
            )
            key_v2 = make_cache_key(
                trace_id="t_1",
                rubric_hash="hash_v2",
                backend_id="gemini",
                model_name="gemini-3.8-flash",
                prompt_version="v1",
            )
            assert key_v1 != key_v2
            assert cache.get(key_v1) is None
            assert cache.count() == 0

            verdict = _sample_verdict(rubric_hash="hash_v1")
            cache.put(key_v1, verdict)
            assert cache.count() == 1

            hit = cache.get(key_v1)
            assert hit is not None
            assert hit.cached is True
            assert hit.verdict == "PASS"
            assert hit.evidence_quote == "Retained for 90 days."

            # Rubric edit causes a cache miss
            assert cache.get(key_v2) is None

            # Putting same key again replaces in place
            cache.put(key_v1, verdict.model_copy(update={"verdict": "FAIL"}))
            assert cache.count() == 1
            updated = cache.get(key_v1)
            assert updated is not None
            assert updated.verdict == "FAIL"
            assert updated.cached is True

    def test_pair_order_isolates_fwd_and_swap(self) -> None:
        key_fwd = make_cache_key(
            trace_id="pair_1",
            rubric_hash="hash_p",
            backend_id="groq",
            model_name="openai/gpt-oss-20b",
            prompt_version="v1",
            pair_order="fwd",
        )
        key_swap = make_cache_key(
            trace_id="pair_1",
            rubric_hash="hash_p",
            backend_id="groq",
            model_name="openai/gpt-oss-20b",
            prompt_version="v1",
            pair_order="swap",
        )
        assert key_fwd != key_swap

        with VerdictCache(":memory:") as cache:
            cache.put(key_fwd, _sample_verdict(trace_id="pair_1", verdict="A"))
            cache.put(key_swap, _sample_verdict(trace_id="pair_1", verdict="B"))
            assert cache.count() == 2

            fwd_hit = cache.get(key_fwd)
            swap_hit = cache.get(key_swap)
            assert fwd_hit is not None and fwd_hit.verdict == "A"
            assert swap_hit is not None and swap_hit.verdict == "B"

    def test_crash_resume_persistence_across_reopen(self, tmp_path: Path) -> None:
        db_path = tmp_path / "resume.db"
        key = make_cache_key(
            trace_id="t_resume",
            rubric_hash="hash_1",
            backend_id="ollama",
            model_name="qwen2.5:3b",
            prompt_version="v1",
        )
        cache_1 = VerdictCache(db_path)
        cache_1.put(key, _sample_verdict(trace_id="t_resume", rubric_hash="hash_1"))
        cache_1.close()

        with VerdictCache(db_path) as cache_2:
            assert cache_2.count() == 1
            hit = cache_2.get(key)
            assert hit is not None
            assert hit.trace_id == "t_resume"
            assert hit.cached is True
