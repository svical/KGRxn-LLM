#!/usr/bin/env python3
"""
Identify solvent molecules and update CSVs.

- For each reaction_id, if a row in reaction_participants.csv has role REACTANT
  but its molecule_id is not listed in reaction_function_groups.csv's
  reactant_id column for that reaction, relabel the role to SOLVENT.
- Add a new "solvent" column to reaction_function_groups.csv (after
  product_function_group) listing solvent molecule_ids for the reaction.
"""
import csv
import json
from pathlib import Path
from typing import Dict, List, Set

BASE_DIR = Path(__file__).resolve().parent
FG_PATH = BASE_DIR / "csvfile" / "reaction_function_groups.csv"
PARTICIPANTS_PATH = BASE_DIR / "csvfile" / "reaction_participants.csv"


def load_reactant_ids() -> Dict[str, Set[str]]:
    """Return mapping of reaction_id -> set of reactant molecule ids."""
    mapping: Dict[str, Set[str]] = {}
    with FG_PATH.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rid = row.get("reaction_id")
            if not rid:
                continue
            try:
                ids = json.loads(row.get("reactant_id", "[]"))
                if not isinstance(ids, list):
                    ids = []
            except json.JSONDecodeError:
                ids = []
            mapping[rid] = {i for i in ids if i}
    return mapping


def update_participants(valid_reactants: Dict[str, Set[str]]) -> Dict[str, List[str]]:
    """
    Rewrite reaction_participants.csv updating REACTANT roles to SOLVENT when missing.
    Return mapping reaction_id -> list of solvent molecule_ids found.
    """
    tmp_path = PARTICIPANTS_PATH.with_suffix(".tmp")
    solvent_map: Dict[str, List[str]] = {}
    kept, converted = 0, 0

    with PARTICIPANTS_PATH.open(newline="", encoding="utf-8") as src, tmp_path.open(
        "w", newline="", encoding="utf-8"
    ) as dst:
        reader = csv.DictReader(src)
        fieldnames = reader.fieldnames or []
        writer = csv.DictWriter(dst, fieldnames=fieldnames)
        writer.writeheader()

        for row in reader:
            rid = row.get("reaction_id", "")
            mol_id = row.get("molecule_id", "")
            if row.get("role") == "REACTANT" and rid in valid_reactants:
                if mol_id and mol_id not in valid_reactants[rid]:
                    row["role"] = "SOLVENT"
                    solvent_map.setdefault(rid, []).append(mol_id)
                    converted += 1
            writer.writerow(row)
            kept += 1

    tmp_path.replace(PARTICIPANTS_PATH)
    print(f"Updated {PARTICIPANTS_PATH}: processed {kept} rows; converted {converted} to SOLVENT.")
    return solvent_map


def update_function_groups(solvents: Dict[str, List[str]]) -> None:
    """Add solvent column to reaction_function_groups.csv and fill per reaction."""
    tmp_path = FG_PATH.with_suffix(".tmp")
    with FG_PATH.open(newline="", encoding="utf-8") as src, tmp_path.open("w", newline="", encoding="utf-8") as dst:
        reader = csv.DictReader(src)
        # Construct new header with solvent inserted after product_function_group
        base_fields = reader.fieldnames or []
        new_fields = []
        for name in base_fields:
            new_fields.append(name)
            if name == "product_function_group":
                new_fields.append("solvent")
        if "product_function_group" not in base_fields:
            new_fields.append("solvent")

        writer = csv.DictWriter(dst, fieldnames=new_fields)
        writer.writeheader()

        for row in reader:
            rid = row.get("reaction_id", "")
            row = {k: v for k, v in row.items()}  # copy
            row["solvent"] = json.dumps(solvents.get(rid, []))
            writer.writerow(row)

    tmp_path.replace(FG_PATH)
    print(f"Updated {FG_PATH} with solvent column.")


def main() -> None:
    reactant_ids = load_reactant_ids()
    solvents = update_participants(reactant_ids)
    update_function_groups(solvents)


if __name__ == "__main__":
    main()
