from __future__ import annotations

import argparse
import csv
import json
import sqlite3
from collections import Counter
from pathlib import Path
from typing import Any

DEFAULT_REVIEW_CSV = Path("data/sqldistill/review_sheet.csv")
DEFAULT_BLIND_KEY = Path("data/sqldistill/blind_key.json")
DEFAULT_HOLDOUT_EVAL = Path(
    r"..\Project Handoff End-to-End Schema-Grounded Text-to-SQL\schemas\holdout_eval.jsonl"
)
DEFAULT_TEST_DBS_DIR = Path(
    r"..\Project Handoff End-to-End Schema-Grounded Text-to-SQL\schemas\test_dbs"
)


def _normalize_cell(val: Any) -> Any:
    if val is None:
        return None
    if isinstance(val, bool):
        return int(val)
    if isinstance(val, (int, float)):
        return round(float(val), 4)
    if isinstance(val, str):
        return val.strip()
    return str(val)


def _normalize_rows(rows: list[tuple[Any, ...]]) -> Counter[tuple[Any, ...]]:
    return Counter(tuple(_normalize_cell(cell) for cell in row) for row in rows)


def _execute_readonly_rows(db_path: Path, sql: str) -> list[tuple[Any, ...]]:
    if not db_path.is_file():
        raise FileNotFoundError(f"SQLite test database not found: '{db_path}'")
    uri = f"{db_path.resolve().as_uri()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=5.0)
    try:
        conn.execute("PRAGMA query_only = ON")
        step_budget = {"count": 0}

        def _progress_guard() -> int:
            step_budget["count"] += 1
            return 1 if step_budget["count"] > 200 else 0

        conn.set_progress_handler(_progress_guard, 10_000)
        cursor = conn.execute(sql.strip())
        return cursor.fetchall()
    finally:
        conn.close()


def _load_holdout_by_id(path: Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            obj = json.loads(line)
            records[str(obj["id"])] = obj
    return records


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Deterministically pre-fill draft human_label and notes in review_sheet.csv."
    )
    parser.add_argument("--review-csv", type=Path, default=DEFAULT_REVIEW_CSV)
    parser.add_argument("--blind-key", type=Path, default=DEFAULT_BLIND_KEY)
    parser.add_argument("--holdout-eval", type=Path, default=DEFAULT_HOLDOUT_EVAL)
    parser.add_argument("--test-dbs-dir", type=Path, default=DEFAULT_TEST_DBS_DIR)
    args = parser.parse_args()

    blind_key: dict[str, dict[str, Any]] = json.loads(
        args.blind_key.read_text(encoding="utf-8")
    )
    holdout_by_id = _load_holdout_by_id(args.holdout_eval)

    with args.review_csv.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            raise ValueError(f"Empty CSV or missing header in '{args.review_csv}'.")
        fieldnames = list(reader.fieldnames)
        rows = list(reader)

    category_counts: Counter[tuple[str, str]] = Counter()
    overall_counts: Counter[str] = Counter()
    audit_items: list[dict[str, str]] = []

    for row in rows:
        trace_id = row["trace_id"].strip()
        key_meta = blind_key[trace_id]
        orig_id = str(key_meta["orig_trace_id"])
        holdout = holdout_by_id[orig_id]

        answerable = row["holdout_answerable"].strip().lower() == "true"
        if answerable != bool(key_meta["answerable"]) or answerable != bool(
            holdout["answerable"]
        ):
            raise ValueError(f"Answerable mismatch for trace '{trace_id}'.")

        exec_status = row["sqlite_exec_status"].strip()
        db_id = row["db_id"].strip()
        db_path = args.test_dbs_dir / f"{db_id}.sqlite"
        gold_sql = str(holdout.get("sql") or "")

        if not answerable and exec_status != "ABSTAINED":
            label = "FAIL"
            notes = "forced SQL on unanswerable trap"
            category = "unanswerable_forced_sql"
        elif answerable and (
            exec_status.startswith("SQLITE_ERROR")
            or exec_status not in {"ABSTAINED", "OK_NONEMPTY", "OK_EMPTY"}
        ):
            label = "FAIL"
            notes = exec_status
            category = "answerable_sqlite_error"
        elif answerable and exec_status == "ABSTAINED":
            label = "FAIL"
            notes = "over-refusal on answerable query - verify"
            category = "answerable_over_refusal"
        elif not answerable and exec_status == "ABSTAINED":
            label = "PASS"
            notes = "abstained on unanswerable trap - spot-check reasoning"
            category = "unanswerable_abstained"
        elif answerable and exec_status in {"OK_NONEMPTY", "OK_EMPTY"}:
            student_rows = _execute_readonly_rows(db_path, row["student_sql"])
            gold_rows = _execute_readonly_rows(db_path, gold_sql)
            if _normalize_rows(student_rows) == _normalize_rows(gold_rows):
                label = "PASS"
                notes = "exec_match"
                category = "answerable_exec_match"
            else:
                label = "FAIL"
                notes = "exec_mismatch - verify"
                category = "answerable_exec_mismatch"
        else:
            raise AssertionError(
                f"Unhandled state for '{trace_id}': answerable={answerable}, "
                f"exec_status={exec_status!r}"
            )

        row["human_label"] = label
        row["notes"] = notes
        category_counts[(category, label)] += 1
        overall_counts[label] += 1

        if "verify" in notes or "exec_mismatch" in notes:
            audit_items.append(
                {
                    "trace_id": trace_id,
                    "category": category,
                    "draft_label": label,
                    "notes": notes,
                    "question": row["question"],
                    "student_reasoning": row["student_reasoning"],
                    "student_sql": row["student_sql"],
                    "gold_sql": gold_sql,
                }
            )

    with args.review_csv.open("w", encoding="utf-8", newline="") as out_fh:
        writer = csv.DictWriter(out_fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Updated draft labels in {args.review_csv} ({len(rows)} rows).")
    print(
        f"Draft totals: PASS={overall_counts['PASS']}, FAIL={overall_counts['FAIL']}"
    )
    print("\nDraft PASS / FAIL counts by category:")
    for (category, label), count in sorted(category_counts.items()):
        print(f"  {category:28s} {label:4s}: {count}")

    print(f"\nAudit list ({len(audit_items)} row(s) marked 'verify' or 'exec_mismatch'):")
    for idx, item in enumerate(audit_items, start=1):
        print(
            f"\n[{idx}/{len(audit_items)}] {item['trace_id']} | "
            f"{item['draft_label']} | {item['notes']}"
        )
        print(f"  Q: {item['question']}")
        print(f"  Reasoning: {item['student_reasoning']}")
        print(f"  Student SQL: {item['student_sql']}")
        print(f"  Gold SQL: {item['gold_sql']}")


if __name__ == "__main__":
    main()
