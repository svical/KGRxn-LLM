#!/usr/bin/env python3
"""
Filter reaction_participants.csv to keep only rows whose reaction_id
exists in reaction_function_groups.csv.
"""
import csv
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
REACTION_FG = BASE_DIR / "csvfile" / "reaction_function_groups.csv"
REACTION_PARTICIPANTS = BASE_DIR / "csvfile" / "reaction_participants.csv"


def load_valid_reaction_ids() -> set:
    with REACTION_FG.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        return {row["reaction_id"] for row in reader if row.get("reaction_id")}


def filter_participants(valid_ids: set) -> tuple[int, int]:
    tmp_path = REACTION_PARTICIPANTS.with_suffix(".filtered.csv")
    kept = removed = 0

    with REACTION_PARTICIPANTS.open(newline="", encoding="utf-8") as src, tmp_path.open(
        "w", newline="", encoding="utf-8"
    ) as dst:
        reader = csv.DictReader(src)
        fieldnames = reader.fieldnames or []
        writer = csv.DictWriter(dst, fieldnames=fieldnames)
        writer.writeheader()

        for row in reader:
            rid = row.get("reaction_id", "")
            if rid in valid_ids:
                writer.writerow(row)
                kept += 1
            else:
                removed += 1

    tmp_path.replace(REACTION_PARTICIPANTS)
    return kept, removed


def main() -> None:
    valid_ids = load_valid_reaction_ids()
    kept, removed = filter_participants(valid_ids)
    print(
        f"Filtered {REACTION_PARTICIPANTS}: kept {kept} rows; removed {removed} rows not in reaction_function_groups.csv."
    )


if __name__ == "__main__":
    main()