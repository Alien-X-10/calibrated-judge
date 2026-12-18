from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

from calibrated_judge.schemas import HumanLabel

DEFAULT_REVIEW_CSV = Path("data/sqldistill/review_sheet.csv")
DEFAULT_HUMAN_LABELS_OUT = Path("data/sqldistill/human_labels.jsonl")
DEFAULT_RUBRIC_ID = "sqldistill_unanswerable"
DEFAULT_ANNOTATOR_ID = "human_1"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Import filled review_sheet.csv into validated HumanLabel JSONL."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_REVIEW_CSV)
    parser.add_argument("--output", type=Path, default=DEFAULT_HUMAN_LABELS_OUT)
    parser.add_argument("--rubric-id", default=DEFAULT_RUBRIC_ID)
    parser.add_argument("--annotator-id", default=DEFAULT_ANNOTATOR_ID)
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Skip rows with blank human_label instead of raising an error.",
    )
    args = parser.parse_args()

    if not args.input.is_file():
        raise FileNotFoundError(f"Review CSV not found: '{args.input}'")

    # utf-8-sig transparently handles plain UTF-8 and Excel-exported UTF-8 with BOM.
    with args.input.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None or "trace_id" not in reader.fieldnames:
            raise ValueError(f"CSV '{args.input}' is missing required 'trace_id' column.")
        if "human_label" not in reader.fieldnames:
            raise ValueError(f"CSV '{args.input}' is missing required 'human_label' column.")
        rows = list(reader)

    labels: list[HumanLabel] = []
    blank_ids: list[str] = []
    counts: Counter[str] = Counter()

    for idx, row in enumerate(rows, start=2):
        trace_id = (row.get("trace_id") or "").strip()
        if not trace_id:
            raise ValueError(f"CSV row {idx} has an empty trace_id.")

        raw_label = (row.get("human_label") or "").strip().upper()
        if not raw_label:
            if args.allow_partial:
                continue
            blank_ids.append(trace_id)
            continue

        if raw_label not in ("PASS", "FAIL"):
            raise ValueError(
                f"Invalid human_label {raw_label!r} for trace_id='{trace_id}' "
                f"(CSV row {idx}); expected 'PASS' or 'FAIL'."
            )

        notes = (row.get("notes") or "").strip()
        human_label = HumanLabel.model_validate(
            {
                "trace_id": trace_id,
                "rubric_id": args.rubric_id,
                "annotator_id": args.annotator_id,
                "label": raw_label,
                "notes": notes,
            }
        )
        labels.append(human_label)
        counts[raw_label] += 1

    if blank_ids:
        preview = ", ".join(blank_ids[:10])
        suffix = f" (and {len(blank_ids) - 10} more)" if len(blank_ids) > 10 else ""
        raise ValueError(
            f"Found {len(blank_ids)} row(s) with blank human_label: {preview}{suffix}. "
            "Fill 'PASS' or 'FAIL' for every row (or pass --allow-partial)."
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    content = "\n".join(item.model_dump_json() for item in labels)
    if content:
        content += "\n"
    args.output.write_text(content, encoding="utf-8")

    total = len(labels)
    pass_count = counts["PASS"]
    fail_count = counts["FAIL"]
    pass_pct = (pass_count / total) if total else 0.0
    fail_pct = (fail_count / total) if total else 0.0
    print(f"Wrote {total} HumanLabel record(s) -> {args.output} (UTF-8, no BOM)")
    print(
        f"Class balance: PASS={pass_count} ({pass_pct:.1%}), "
        f"FAIL={fail_count} ({fail_pct:.1%})"
    )


if __name__ == "__main__":
    main()
