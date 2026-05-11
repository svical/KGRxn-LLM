#!/usr/bin/env python3
"""
Generate product-prediction questions.

Output: benchmarks/reaction_product_questions.csv with columns:
question, ground_truth, reaction_id
Question template:
"<reactant1> reacts with <reactant2> in a <reaction_type>. What product is expected?"
Ground truth: product SMILES joined with " + " if multiple products.
"""
import csv
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

BASE_DIR = Path(__file__).resolve().parent.parent
PARTICIPANTS_CSV = BASE_DIR / "csvfile" / "reaction_participants.csv"
MOLECULES_CSV = BASE_DIR / "csvfile" / "molecules.csv"
FUNCTION_GROUPS_CSV = BASE_DIR / "csvfile" / "reaction_function_groups.csv"
OUTPUT_CSV = BASE_DIR / "benchmark" / "reaction_product_questions.csv"
QUESTION_COUNT = 100
RANDOM_SEED = 42


def load_molecules() -> Dict[str, str]:
    """Return molecule_id -> smiles_canonical (fallback to raw/id)."""
    mapping: Dict[str, str] = {}
    with MOLECULES_CSV.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            mid = (row.get("molecule_id") or "").strip()
            smi = (row.get("smiles_canonical") or "").strip() or (row.get("smiles_raw") or "").strip()
            if mid:
                mapping[mid] = smi or mid
    return mapping


def load_reaction_types() -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    with FUNCTION_GROUPS_CSV.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rid = (row.get("reaction_id") or "").strip()
            rtype = (row.get("reaction_type") or "").strip()
            if rid and rtype:
                mapping[rid] = rtype
    return mapping


def load_participants() -> Dict[str, Dict[str, List[str]]]:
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


def make_question(reactants: List[str], reaction_type: str) -> str:
    if len(reactants) != 2:
        # fall back to joining all reactants for robustness
        return f"{' + '.join(reactants)} in a {reaction_type}. What product is expected?"
    return f"{reactants[0]} reacts with {reactants[1]} in a {reaction_type} reaction. What product is expected?"


def main() -> None:
    random.seed(RANDOM_SEED)
    mol_lookup = load_molecules()
    reaction_types = load_reaction_types()
    participants = load_participants()

    eligible: List[Tuple[str, Dict[str, List[str]]]] = []
    for rid, parts in participants.items():
        reacts = [mol_lookup.get(mid, mid) for mid in parts["reactants"]]
        prods = [mol_lookup.get(mid, mid) for mid in parts["products"]]
        if len(reacts) == 2 and prods and rid in reaction_types:
            eligible.append((rid, {"reactants": reacts, "products": prods}))

    random.shuffle(eligible)
    selected = eligible[: min(QUESTION_COUNT, len(eligible))]

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["question", "ground_truth", "reaction_id"])

        for rid, parts in selected:
            rtype = reaction_types[rid]
            question = make_question(parts["reactants"], rtype)
            ground_truth = " + ".join(parts["products"])
            writer.writerow([question, ground_truth, rid])

    print(f"Wrote {len(selected)} questions to {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
