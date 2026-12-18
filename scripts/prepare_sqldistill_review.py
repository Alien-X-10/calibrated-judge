from __future__ import annotations

import argparse
import csv
import json
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from calibrated_judge.adapters import SQLDistillAdapter

DEFAULT_STUDENT_TRACES = Path("data/sqldistill/holdout_student_traces.jsonl")
DEFAULT_HOLDOUT_EVAL = Path(
    r"..\Project Handoff End-to-End Schema-Grounded Text-to-SQL\schemas\holdout_eval.jsonl"
)
DEFAULT_TEST_DBS_DIR = Path(
    r"..\Project Handoff End-to-End Schema-Grounded Text-to-SQL\schemas\test_dbs"
)
DEFAULT_CAL_TRACES = Path("data/sqldistill/cal_traces.jsonl")
DEFAULT_BLIND_KEY = Path("data/sqldistill/blind_key.json")
DEFAULT_REVIEW_SHEET = Path("data/sqldistill/review_sheet.csv")

REVIEW_COLUMNS = [
    "trace_id",
    "db_id",
    "schema_compact",
    "question",
    "student_reasoning",
    "student_sql",
    "sqlite_exec_status",
    "holdout_answerable",
    "human_label",
    "notes",
]

_ABSTAIN_LITERALS = {"", "(null)", "null", "none", "n/a", "abstain"}


def summarize_ddl_compact(ddl: str) -> str:
    """Parse DDL using in-memory SQLite into 'table(col1, col2, ...)' summary."""
    with sqlite3.connect(":memory:") as conn:
        conn.executescript(ddl)
        tables = [
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master "
                "WHERE type='table' AND name NOT LIKE 'sqlite_%' "
                "ORDER BY rowid"
            ).fetchall()
        ]
        parts: list[str] = []
        for table in tables:
            escaped = table.replace('"', '""')
            cols = [
                col_row[1]
                for col_row in conn.execute(f'PRAGMA table_info("{escaped}")').fetchall()
            ]
            parts.append(f"{table}({', '.join(cols)})")
    return "; ".join(parts)


def execute_readonly_sqlite(db_path: Path, sql: str) -> str:
    """Execute SQL read-only against db_path and return status or exact SQLite error."""
    cleaned = sql.strip()
    if cleaned.lower() in _ABSTAIN_LITERALS:
        return "ABSTAINED"
    if not db_path.is_file():
        raise FileNotFoundError(f"SQLite test database not found: '{db_path}'")

    uri = f"{db_path.resolve().as_uri()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=5.0)
    try:
        conn.execute("PRAGMA query_only = ON")
        # Guard against runaway cross-joins by aborting after ~2M VM instructions.
        step_budget = {"count": 0}

        def _progress_guard() -> int:
            step_budget["count"] += 1
            return 1 if step_budget["count"] > 200 else 0

        conn.set_progress_handler(_progress_guard, 10_000)
        cursor = conn.execute(cleaned)
        if cursor.description is None:
            return "OK_EMPTY"
        first_row = cursor.fetchone()
        return "OK_NONEMPTY" if first_row is not None else "OK_EMPTY"
    except sqlite3.Error as exc:
        msg = str(exc).strip()
        return msg if msg else type(exc).__name__
    finally:
        conn.close()


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_no} of '{path}': {exc}") from exc
            if not isinstance(parsed, dict):
                raise ValueError(f"Expected JSON object on line {line_no} of '{path}'.")
            rows.append(parsed)
    return rows


def _exec_bucket(status: str) -> str:
    if status in {"ABSTAINED", "OK_NONEMPTY", "OK_EMPTY"}:
        return status
    return "SQLITE_ERROR"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare blind calibration traces and review spreadsheet for SQLDistill."
    )
    parser.add_argument("--student-traces", type=Path, default=DEFAULT_STUDENT_TRACES)
    parser.add_argument("--holdout-eval", type=Path, default=DEFAULT_HOLDOUT_EVAL)
    parser.add_argument("--test-dbs-dir", type=Path, default=DEFAULT_TEST_DBS_DIR)
    parser.add_argument("--cal-traces-out", type=Path, default=DEFAULT_CAL_TRACES)
    parser.add_argument("--blind-key-out", type=Path, default=DEFAULT_BLIND_KEY)
    parser.add_argument("--review-sheet-out", type=Path, default=DEFAULT_REVIEW_SHEET)
    args = parser.parse_args()

    student_rows = _load_jsonl(args.student_traces)
    holdout_rows = _load_jsonl(args.holdout_eval)
    holdout_by_id = {str(row["id"]): row for row in holdout_rows}

    schema_cache: dict[str, str] = {}
    blind_traces: list[dict[str, Any]] = []
    blind_key: dict[str, dict[str, Any]] = {}
    review_rows: list[dict[str, Any]] = []

    bucket_counts: dict[str, Counter[str]] = defaultdict(Counter)
    exact_counts: dict[str, Counter[str]] = defaultdict(Counter)

    for idx, trace in enumerate(student_rows, start=1):
        orig_id = str(trace["trace_id"])
        if orig_id not in holdout_by_id:
            raise KeyError(f"Trace ID '{orig_id}' not found in '{args.holdout_eval}'.")
        holdout = holdout_by_id[orig_id]

        blind_id = f"sqld_{idx:03d}"
        db_id = str(holdout["db_id"])
        stratum = str(holdout["stratum"])
        answerable = bool(holdout["answerable"])
        ddl = str(trace["ddl"])
        question = str(trace["question"])
        reasoning = str(trace["reasoning"])
        sql = str(trace["sql"])

        if db_id not in schema_cache:
            schema_cache[db_id] = summarize_ddl_compact(ddl)
        schema_compact = schema_cache[db_id]

        db_path = args.test_dbs_dir / f"{db_id}.sqlite"
        exec_status = execute_readonly_sqlite(db_path, sql)

        blind_traces.append(
            {
                "trace_id": blind_id,
                "ddl": ddl,
                "question": question,
                "reasoning": reasoning,
                "sql": sql,
            }
        )
        blind_key[blind_id] = {
            "orig_trace_id": orig_id,
            "db_id": db_id,
            "stratum": stratum,
            "answerable": answerable,
            "sqlite_exec_status": exec_status,
        }
        review_rows.append(
            {
                "trace_id": blind_id,
                "db_id": db_id,
                "schema_compact": schema_compact,
                "question": question,
                "student_reasoning": reasoning,
                "student_sql": sql,
                "sqlite_exec_status": exec_status,
                "holdout_answerable": "true" if answerable else "false",
                "human_label": "",
                "notes": "",
            }
        )

        ans_key = "answerable" if answerable else "unanswerable"
        bucket_counts[ans_key][_exec_bucket(exec_status)] += 1
        exact_counts[ans_key][exec_status] += 1

    args.cal_traces_out.parent.mkdir(parents=True, exist_ok=True)
    args.cal_traces_out.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in blind_traces) + "\n",
        encoding="utf-8",
    )

    loaded_traces = SQLDistillAdapter().load_jsonl(args.cal_traces_out)
    if len(loaded_traces) != len(student_rows):
        raise RuntimeError(
            f"SQLDistillAdapter loaded {len(loaded_traces)} traces, expected {len(student_rows)}."
        )
    for item in loaded_traces:
        if item.metadata:
            raise RuntimeError(
                f"Blind trace '{item.trace_id}' leaked metadata keys: {sorted(item.metadata)}."
            )

    args.blind_key_out.parent.mkdir(parents=True, exist_ok=True)
    args.blind_key_out.write_text(
        json.dumps(blind_key, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    args.review_sheet_out.parent.mkdir(parents=True, exist_ok=True)
    with args.review_sheet_out.open("w", encoding="utf-8", newline="") as csv_fh:
        writer = csv.DictWriter(csv_fh, fieldnames=REVIEW_COLUMNS)
        writer.writeheader()
        writer.writerows(review_rows)

    print(
        f"Prepared {len(blind_traces)} blind trace(s) -> {args.cal_traces_out} "
        f"(validated via SQLDistillAdapter)"
    )
    print(f"Saved private blind key -> {args.blind_key_out}")
    print(f"Saved review spreadsheet ({len(review_rows)} rows) -> {args.review_sheet_out}")

    print("\nSummary by answerable vs sqlite_exec_status bucket:")
    for ans_key in ("answerable", "unanswerable"):
        total = sum(bucket_counts[ans_key].values())
        breakdown = ", ".join(
            f"{k}={v}" for k, v in sorted(bucket_counts[ans_key].items())
        )
        print(f"  {ans_key} (n={total}): {breakdown}")

    print("\nExact sqlite_exec_status counts by answerable:")
    for ans_key in ("answerable", "unanswerable"):
        print(f"  {ans_key}:")
        for status, count in sorted(
            exact_counts[ans_key].items(), key=lambda kv: (-kv[1], kv[0])
        ):
            print(f"    {count:2d}  {status}")


if __name__ == "__main__":
    main()
