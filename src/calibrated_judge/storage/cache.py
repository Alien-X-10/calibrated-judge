from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

from calibrated_judge.schemas.verdict import JudgeVerdict


def make_cache_key(
    *,
    trace_id: str,
    rubric_hash: str,
    backend_id: str,
    model_name: str,
    prompt_version: str,
    pair_order: str = "pointwise",
) -> str:
    """Compute a deterministic SHA-256 cache key over canonical verdict dimensions."""
    canonical = json.dumps(
        [
            trace_id,
            rubric_hash,
            backend_id,
            model_name,
            prompt_version,
            pair_order,
        ],
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class VerdictCache:
    """Crash-resilient SQLite WAL verdict cache committing every entry immediately."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        if isinstance(db_path, Path):
            db_path.parent.mkdir(parents=True, exist_ok=True)
            target = str(db_path)
        elif db_path != ":memory:" and not db_path.startswith("file:"):
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
            target = db_path
        else:
            target = db_path

        self.db_path = db_path
        self._conn = sqlite3.connect(target)
        self._closed = False
        self._configure_connection()

    def _configure_connection(self) -> None:
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.execute("PRAGMA busy_timeout=5000;")
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS verdicts (
                cache_key TEXT PRIMARY KEY,
                trace_id TEXT NOT NULL,
                rubric_id TEXT NOT NULL,
                rubric_hash TEXT NOT NULL,
                backend_id TEXT NOT NULL,
                model_name TEXT NOT NULL,
                verdict_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )
        self._conn.commit()

    def get(self, cache_key: str) -> JudgeVerdict | None:
        """Retrieve a cached ``JudgeVerdict`` with ``cached=True``, or ``None`` on miss."""
        row = self._conn.execute(
            "SELECT verdict_json FROM verdicts WHERE cache_key = ?;",
            (cache_key,),
        ).fetchone()
        if row is None:
            return None
        verdict = JudgeVerdict.model_validate_json(row[0])
        return verdict.model_copy(update={"cached": True})

    def put(self, cache_key: str, verdict: JudgeVerdict) -> None:
        """Persist a verdict immediately so interrupted batch runs lose zero judge calls."""
        created_at = datetime.now(UTC).isoformat()
        self._conn.execute(
            """
            INSERT OR REPLACE INTO verdicts (
                cache_key,
                trace_id,
                rubric_id,
                rubric_hash,
                backend_id,
                model_name,
                verdict_json,
                created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                cache_key,
                verdict.trace_id,
                verdict.rubric_id,
                verdict.rubric_hash,
                verdict.backend_id,
                verdict.model_name,
                verdict.model_dump_json(),
                created_at,
            ),
        )
        self._conn.commit()

    def count(self) -> int:
        """Return total number of stored verdict rows."""
        row = self._conn.execute("SELECT COUNT(*) FROM verdicts;").fetchone()
        return int(row[0]) if row is not None else 0

    def close(self) -> None:
        """Close the underlying SQLite connection idempotently."""
        if not self._closed:
            self._conn.close()
            self._closed = True

    def __enter__(self) -> VerdictCache:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
