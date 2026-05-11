#!/usr/bin/env python3
"""
Generate multiple-choice reaction type questions.

Output: benchmark/reaction_type_questions.csv with columns:
question, options (JSON list of 4), ground_truth, reaction_id.
"""
import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

BASE_DIR = Path(__file__).resolve().parent.parent
REACTION_FG_CSV = BASE_DIR / "csvfile" / "reaction_function_groups.csv"
PARTICIPANTS_CSV = BASE_DIR / "csvfile" / "reaction_participants.csv"
MOLECULES_CSV = BASE_DIR / "csvfile" / "molecules.csv"
OUTPUT_CSV = BASE_DIR / "benchmark" / "reaction_type_questions.csv"
QUESTION_COUNT = 100
RANDOM_SEED = 42


def load_function_groups() -> List[Dict[str, str]]:
    with REACTION_FG_CSV.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def load_molecules() -> Dict[str, str]:
    """Return molecule_id -> smiles_canonical (fallback to raw/id)."""
    mapping: Dict[str, str] = {}
    with MOLECULES_CSV.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            mid = (row.get("molecule_id") or "").strip()
            smiles = (row.get("smiles_canonical") or "").strip()
            if not smiles:
                smiles = (row.get("smiles_raw") or mid).strip()
            if mid:
                mapping[mid] = smiles or mid
    return mapping


def load_participants() -> Dict[str, Dict[str, List[str]]]:
    """
    Build mapping reaction_id -> {"reactants": [...], "products": [...]}
    Solvents are ignored for reaction strings.
    """
    data: Dict[str, Dict[str, List[str]]] = defaultdict(lambda: {"reactants": [], "products": []})
    with PARTICIPANTS_CSV.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rid = (row.get("reaction_id") or "").strip()
            mid = (row.get("molecule_id") or "").strip()
            role = (row.get("role") or "").strip().upper()
            if not rid or not mid:
                continue
            if role == "REACTANT":
                data[rid]["reactants"].append(mid)
            elif role == "PRODUCT":
                data[rid]["products"].append(mid)
    return data


def format_reaction(reactants: List[str], products: List[str], mol_lookup: Dict[str, str]) -> str:
    def _names(ids: List[str]) -> str:
        return " + ".join(mol_lookup.get(mid, mid) for mid in ids) if ids else "?"

    left = _names(reactants)
    right = _names(products)
    return f"{left} -> {right}"


def pick_wrong_types(all_types: List[str], correct: str, k: int = 3) -> List[str]:
    pool = [t for t in all_types if t != correct]
    if len(pool) < k:
        # Allow repeats if not enough unique types
        return random.choices(pool or [correct], k=k)
    return random.sample(pool, k)


def build_options(correct: str, all_types: List[str]) -> tuple[str, dict]:
    """Return (correct_key, options_dict) with A/B/C/D labels."""
    wrongs = pick_wrong_types(all_types, correct, k=3)
    choices = wrongs + [correct]
    random.shuffle(choices)
    keys = ["A", "B", "C", "D"]
    options = {k: v for k, v in zip(keys, choices)}
    correct_key = next(k for k, v in options.items() if v == correct)
    return correct_key, options


def main() -> None:
    random.seed(RANDOM_SEED)
    rows = load_function_groups()
    mol_lookup = load_molecules()
    participants = load_participants()

    all_types = sorted({row.get("reaction_type", "").strip() for row in rows if row.get("reaction_type")})

    reaction_ids = [r.get("reaction_id", "").strip() for r in rows if r.get("reaction_id")]
    random.shuffle(reaction_ids)
    reaction_ids = reaction_ids[: min(QUESTION_COUNT, len(reaction_ids))]

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["question", "options", "ground_truth", "reaction_id"])

        for rid in reaction_ids:
            row = next((r for r in rows if r.get("reaction_id", "").strip() == rid), None)
            if not row:
                continue
            reaction_type = row.get("reaction_type", "").strip()
            if not reaction_type:
                continue

            parts = participants.get(rid, {"reactants": [], "products": []})
            reaction_str = format_reaction(parts["reactants"], parts["products"], mol_lookup)

            correct_key, options = build_options(reaction_type, all_types)

            question = f"What is the reaction type of this reaction: {reaction_str}?"
            writer.writerow([question, json.dumps(options), correct_key, rid])

    print(f"Wrote {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
