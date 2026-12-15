#!/usr/bin/env python3
"""Interactive terminal helper for labelling 50-row summarization faithfulness audit CSVs.

Usage:
    python scripts/audit_helper.py artifacts/metrics/afriteva/afriteva_title_free_audit_sheet.csv
    python scripts/audit_helper.py artifacts/metrics/mbart/mbart_title_free_audit_sheet.csv
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

DEFAULT_CSV = Path("artifacts/metrics/afriteva/afriteva_title_free_audit_sheet.csv")
LABEL_MAP = {
    "0": "faithful",
    "1": "minor_distortion",
    "2": "hallucinated_entity",
}


def print_summary(rows: list[dict]) -> None:
    counts = Counter(r.get("human_label", "").strip() or "<unlabelled>" for r in rows)
    flagged = Counter(
        r.get("human_label", "").strip() or "<unlabelled>"
        for r in rows
        if r.get("metric_unsupported", "").strip()
    )
    unflagged = Counter(
        r.get("human_label", "").strip() or "<unlabelled>"
        for r in rows
        if not r.get("metric_unsupported", "").strip()
    )
    print("\n=== Audit Summary ===")
    print("Total    :", dict(counts))
    print("Flagged  :", dict(flagged))
    print("Unflagged:", dict(unflagged))


def save_rows(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive CLI for labelling faithfulness audit CSVs.")
    parser.add_argument("csv_path", nargs="?", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--relabel", action="store_true", help="Include rows that already have a human_label.")
    parser.add_argument("--summary", action="store_true", help="Print current label counts and exit.")
    args = parser.parse_args()

    if not args.csv_path.exists():
        raise FileNotFoundError(f"Audit CSV not found: {args.csv_path}")

    with args.csv_path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)

    if args.summary:
        print_summary(rows)
        return

    for idx, row in enumerate(rows):
        if row.get("human_label", "").strip() and not args.relabel:
            continue

        print("\n" + "=" * 72)
        print(f"Row {idx + 1}/{len(rows)} | id={row['id']} | metric_unsupported={row['metric_unsupported']!r}")
        print(f"SUMMARY:\n  {row['summary']}")
        print(f"SOURCE (first 500 chars):\n  {row['source'][:500]}")
        if len(row["source"]) > 500:
            print("  ... [source truncated; press 'f' to view full source]")

        while True:
            choice = input("\nLabel [0=faithful, 1=minor_distortion, 2=hallucinated_entity, f=full source, s=skip, q=quit]: ").strip().lower()
            if choice == "f":
                print(f"\nFULL SOURCE:\n{row['source']}")
                continue
            if choice == "s":
                break
            if choice == "q":
                print_summary(rows)
                return
            if choice in LABEL_MAP:
                row["human_label"] = LABEL_MAP[choice]
                note = input("Optional note (Enter to skip): ").strip()
                if note:
                    row["human_notes"] = note
                save_rows(args.csv_path, fieldnames, rows)
                print(f"Saved row {idx + 1} as {row['human_label']}.")
                break
            print("Invalid choice. Enter 0, 1, 2, f, s, or q.")

    print_summary(rows)


if __name__ == "__main__":
    main()
