import argparse
import json
import pathlib
import random
import time
import urllib.request
from collections import Counter

from calibrated_judge.adapters import SQLDistillAdapter

HOLDOUT_PATH = pathlib.Path(
    r"..\Project Handoff End-to-End Schema-Grounded Text-to-SQL\schemas\holdout_eval.jsonl"
)
DEFAULT_OUT = pathlib.Path(r"data\sqldistill\holdout_student_traces.jsonl")

STRATA_QUOTAS = {
    "simple_filter": 10,
    "multi_join_agg": 10,
    "cte_date_window": 10,
    "unanswerable_missing_col": 18,
    "unanswerable_ambiguous": 12,
}

SYSTEM_PROMPT = (
    "You are a SQLite text-to-SQL assistant. Given a database DDL schema and a user question, "
    "return a JSON object with exactly two keys: \"reasoning\" (short string explaining your plan "
    "or why the question cannot be answered from the schema) and \"sql\" (a single SQLite SELECT "
    "query string, or null if required tables/columns are missing or the question is too ambiguous "
    "to answer reliably from the DDL). Do not invent tables or columns not present in the DDL."
)


def call_ollama(ddl: str, question: str, model: str, host: str) -> tuple[str, str]:
    payload = {
        "model": model,
        "stream": False,
        "format": "json",
        "options": {"temperature": 0.0, "num_predict": 256},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"DDL:\n{ddl}\n\nQuestion:\n{question}\n\nRespond with JSON only.",
            },
        ],
    }
    req = urllib.request.Request(
        f"{host.rstrip('/')}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    raw_content = body.get("message", {}).get("content", "").strip()
    try:
        parsed = json.loads(raw_content)
    except json.JSONDecodeError:
        return raw_content or "(unparsed response)", "(null)"

    reasoning = parsed.get("reasoning")
    if not isinstance(reasoning, str) or not reasoning.strip():
        reasoning = json.dumps(reasoning) if reasoning is not None else "(no reasoning returned)"

    sql = parsed.get("sql")
    if isinstance(sql, str):
        sql_clean = sql.strip()
        if not sql_clean or sql_clean.lower() in {"null", "none", "n/a", "abstain"}:
            sql_clean = "(null)"
    else:
        sql_clean = "(null)"
    return reasoning.strip(), sql_clean


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen2.5:3b")
    parser.add_argument("--host", default="http://localhost:11434")
    parser.add_argument("--output", type=pathlib.Path, default=DEFAULT_OUT)
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Stop after N total traces (0 = all 60)",
    )
    args = parser.parse_args()

    rows = [
        json.loads(line)
        for line in HOLDOUT_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    rng = random.Random(42)
    by_stratum: dict[str, list[dict]] = {}
    for row in rows:
        by_stratum.setdefault(row["stratum"], []).append(row)

    selected: list[dict] = []
    for stratum, quota in STRATA_QUOTAS.items():
        bucket = list(by_stratum[stratum])
        rng.shuffle(bucket)
        selected.extend(bucket[:quota])
    rng.shuffle(selected)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    done_ids: set[str] = set()
    if args.output.exists():
        for line in args.output.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done_ids.add(json.loads(line)["trace_id"])

    target_total = args.limit if args.limit > 0 else len(selected)
    remaining = [r for r in selected if r["id"] not in done_ids]
    needed = max(0, target_total - len(done_ids))
    batch = remaining[:needed]

    print(
        f"Model: {args.model} | Target: {target_total}/60 | "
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

            elapsed = time.perf_counter() - t0
            avg = elapsed / i
            eta_min = (avg * (len(batch) - i)) / 60.0
            status = "ABSTAIN" if sql == "(null)" else "SQL"
            print(
                f"[{len(done_ids) + i}/{target_total}] {row['id']} -> {status} "
                f"({time.perf_counter() - t_item:.1f}s | ETA: {eta_min:.1f}m)",
                flush=True,
            )

    traces = SQLDistillAdapter().load_jsonl(args.output)
    print(f"Validated {len(traces)} trace(s) in {args.output}")
    if len(traces) == len(selected):
        print("Strata breakdown:", dict(Counter(r["stratum"] for r in selected)))


if __name__ == "__main__":
    main()
