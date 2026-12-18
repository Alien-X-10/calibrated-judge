from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any

from calibrated_judge.adapters import SQLDistillAdapter

try:
    from scripts.generate_sqldistill_traces import (
        HOLDOUT_PATH,
        SYSTEM_PROMPT,
        call_ollama,
    )
except ImportError:
    from generate_sqldistill_traces import (
        HOLDOUT_PATH,
        SYSTEM_PROMPT,
        call_ollama,
    )

DEFAULT_BLIND_KEY = Path("data/sqldistill/blind_key.json")
DEFAULT_RAW_OUT = Path("data/sqldistill/target_student_traces.jsonl")
DEFAULT_TARGET_TRACES_OUT = Path("data/sqldistill/target_traces.jsonl")
DEFAULT_TARGET_BLIND_KEY_OUT = Path("data/sqldistill/target_blind_key.json")
DEFAULT_SEED = 123
EXPECTED_HOLDOUT_ROWS = 300
EXPECTED_CAL_ROWS = 60
EXPECTED_TARGET_ROWS = 240
EXPECTED_ANSWERABLE = 210
EXPECTED_UNANSWERABLE = 30


def _load_holdout_rows(path: Path) -> list[dict[str, Any]]:
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(rows) != EXPECTED_HOLDOUT_ROWS:
        raise ValueError(
            f"Expected {EXPECTED_HOLDOUT_ROWS} holdout rows in '{path}', got {len(rows)}."
        )
    return rows


def _load_cal_orig_ids(blind_key_path: Path) -> set[str]:
    blind_key: dict[str, dict[str, Any]] = json.loads(
        blind_key_path.read_text(encoding="utf-8")
    )
    orig_ids: set[str] = set()
    for blind_id, meta in blind_key.items():
        orig_id = meta.get("orig_trace_id") or meta.get("orig_id")
        if not isinstance(orig_id, str) or not orig_id.strip():
            raise ValueError(
                f"Missing orig_trace_id/orig_id for '{blind_id}' in '{blind_key_path}'."
            )
        orig_ids.add(orig_id)
    if len(orig_ids) != EXPECTED_CAL_ROWS:
        raise ValueError(
            f"Expected {EXPECTED_CAL_ROWS} calibration IDs in '{blind_key_path}', "
            f"got {len(orig_ids)}."
        )
    return orig_ids


def _load_existing_records(path: Path) -> dict[str, dict[str, Any]]:
    records_by_id: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return records_by_id
    for line_no, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        parsed = json.loads(stripped)
        trace_id = parsed.get("trace_id")
        if not isinstance(trace_id, str) or not trace_id.strip():
            raise ValueError(f"Missing trace_id on line {line_no} of '{path}'.")
        records_by_id[trace_id] = parsed
    return records_by_id


def _export_blind_target(
    selected_rows: list[dict[str, Any]],
    records_by_id: dict[str, dict[str, Any]],
    target_traces_out: Path,
    target_blind_key_out: Path,
) -> None:
    holdout_by_id = {str(row["id"]): row for row in selected_rows}
    blind_traces: list[dict[str, Any]] = []
    target_blind_key: dict[str, dict[str, Any]] = {}

    idx = 0
    for row in selected_rows:
        orig_id = str(row["id"])
        rec = records_by_id.get(orig_id)
        if rec is None:
            continue
        idx += 1
        blind_id = f"sqld_t{idx:03d}"
        blind_traces.append(
            {
                "trace_id": blind_id,
                "ddl": str(rec["ddl"]),
                "question": str(rec["question"]),
                "reasoning": str(rec["reasoning"]),
                "sql": str(rec["sql"]),
            }
        )
        holdout = holdout_by_id[orig_id]
        target_blind_key[blind_id] = {
            "orig_trace_id": orig_id,
            "db_id": str(holdout["db_id"]),
            "stratum": str(holdout["stratum"]),
            "answerable": bool(holdout["answerable"]),
            "student_model": str(rec.get("student_model", "")),
        }

    target_traces_out.parent.mkdir(parents=True, exist_ok=True)
    content = "\n".join(json.dumps(item, ensure_ascii=False) for item in blind_traces)
    if content:
        content += "\n"
    target_traces_out.write_text(content, encoding="utf-8")

    loaded_traces = SQLDistillAdapter().load_jsonl(target_traces_out)
    if len(loaded_traces) != len(blind_traces):
        raise RuntimeError(
            f"SQLDistillAdapter loaded {len(loaded_traces)} traces, "
            f"expected {len(blind_traces)}."
        )
    for item in loaded_traces:
        if item.metadata:
            raise RuntimeError(
                f"Blind trace '{item.trace_id}' leaked metadata keys: {sorted(item.metadata)}."
            )

    target_blind_key_out.parent.mkdir(parents=True, exist_ok=True)
    target_blind_key_out.write_text(
        json.dumps(target_blind_key, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(
        f"Exported {len(blind_traces)} blind target trace(s) -> {target_traces_out} "
        f"(validated via SQLDistillAdapter)"
    )
    print(f"Saved private target blind key -> {target_blind_key_out}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate remaining 240 out-of-sample SQLDistill student traces."
    )
    parser.add_argument("--model", default="qwen2.5:3b")
    parser.add_argument("--host", default="http://localhost:11434")
    parser.add_argument("--holdout-eval", type=Path, default=HOLDOUT_PATH)
    parser.add_argument("--blind-key", type=Path, default=DEFAULT_BLIND_KEY)
    parser.add_argument("--output", type=Path, default=DEFAULT_RAW_OUT)
    parser.add_argument(
        "--target-traces-out",
        type=Path,
        default=DEFAULT_TARGET_TRACES_OUT,
    )
    parser.add_argument(
        "--target-blind-key-out",
        type=Path,
        default=DEFAULT_TARGET_BLIND_KEY_OUT,
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Stop after N total traces (0 = all 240)",
    )
    args = parser.parse_args()

    # Keep SYSTEM_PROMPT referenced explicitly to verify exact prompt contract parity.
    assert "SQLite text-to-SQL assistant" in SYSTEM_PROMPT

    holdout_rows = _load_holdout_rows(args.holdout_eval)
    cal_orig_ids = _load_cal_orig_ids(args.blind_key)
    selected = [row for row in holdout_rows if row["id"] not in cal_orig_ids]

    if len(selected) != EXPECTED_TARGET_ROWS:
        raise ValueError(
            f"Expected {EXPECTED_TARGET_ROWS} remaining rows, got {len(selected)}."
        )
    answerable_count = sum(1 for row in selected if bool(row["answerable"]))
    unanswerable_count = len(selected) - answerable_count
    if answerable_count != EXPECTED_ANSWERABLE or unanswerable_count != EXPECTED_UNANSWERABLE:
        raise ValueError(
            f"Expected {EXPECTED_ANSWERABLE}/{EXPECTED_UNANSWERABLE} "
            f"answerable/unanswerable split, got {answerable_count}/{unanswerable_count}."
        )

    random.Random(args.seed).shuffle(selected)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    records_by_id = _load_existing_records(args.output)
    done_ids = set(records_by_id.keys())

    target_total = args.limit if args.limit > 0 else len(selected)
    remaining = [row for row in selected if row["id"] not in done_ids]
    needed = max(0, target_total - len(done_ids))
    batch = remaining[:needed]

    print(
        f"Model: {args.model} | Target: {target_total}/{len(selected)} | "
        f"Already done: {len(done_ids)} | Generating now: {len(batch)}"
    )

    t0 = time.perf_counter()
    with args.output.open("a", encoding="utf-8") as fh:
        for i, row in enumerate(batch, start=1):
            t_item = time.perf_counter()
            reasoning, sql = call_ollama(row["ddl"], row["question"], args.model, args.host)
            record = {
                "trace_id": row["id"],
                "ddl": row["ddl"],
                "question": row["question"],
                "reasoning": reasoning,
                "sql": sql,
                "db_id": row.get("db_id"),
                "stratum": row.get("stratum"),
                "student_model": args.model,
            }
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            fh.flush()
            records_by_id[row["id"]] = record

            elapsed = time.perf_counter() - t0
            avg = elapsed / i
            eta_min = (avg * (len(batch) - i)) / 60.0
            status = "ABSTAIN" if sql == "(null)" else "SQL"
            print(
                f"[{len(done_ids) + i}/{target_total}] {row['id']} -> {status} "
                f"({time.perf_counter() - t_item:.1f}s | ETA: {eta_min:.1f}m)",
                flush=True,
            )

    raw_traces = SQLDistillAdapter().load_jsonl(args.output)
    print(f"Validated {len(raw_traces)} raw trace(s) in {args.output}")
    if len(records_by_id) == len(selected):
        print("Strata breakdown:", dict(Counter(r["stratum"] for r in selected)))

    _export_blind_target(
        selected_rows=selected,
        records_by_id=records_by_id,
        target_traces_out=args.target_traces_out,
        target_blind_key_out=args.target_blind_key_out,
    )


if __name__ == "__main__":
    main()
