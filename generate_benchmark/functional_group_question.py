#!/usr/bin/env python3
"""
Generate functional group identification questions.

Output: benchmark/functional_group_questions.csv with columns:
question, options (JSON dict A-D), ground_truth (correct option key), molecule_id.
"""
import csv
import json
import random
from pathlib import Path
from typing import Dict, List, Set

BASE_DIR = Path(__file__).resolve().parent.parent
REACTION_FG_CSV = BASE_DIR / "csvfile" / "reaction_function_groups.csv"
MOLECULES_CSV = BASE_DIR / "csvfile" / "molecules.csv"
OUTPUT_CSV = BASE_DIR / "benchmark" / "functional_group_questions.csv"
QUESTION_COUNT = 100
RANDOM_SEED = 42
OPTION_KEYS = ["A", "B", "C", "D"]


def load_molecule_smiles() -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    with MOLECULES_CSV.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            mid = (row.get("molecule_id") or "").strip()
            smi = (row.get("smiles_canonical") or "").strip() or (row.get("smiles_raw") or "").strip()
            if mid:
                mapping[mid] = smi or mid
    return mapping


def load_functional_groups() -> Dict[str, Set[str]]:
    """
    Returns mapping molecule_id -> set of functional groups (from reactant_function_group).
    """
    mapping: Dict[str, Set[str]] = {}
    with REACTION_FG_CSV.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            raw = row.get("reactant_function_group", "")
            if not raw:
                continue
            try:
                data = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if not isinstance(data, dict):
                continue
            for mid, groups in data.items():
                if not isinstance(groups, list):
                    continue
                mapping.setdefault(mid, set()).update(g for g in groups if g)
    return mapping


def build_options(correct: str, all_groups: List[str]) -> tuple[str, dict]:
    pool = [g for g in all_groups if g != correct]
    wrongs = random.sample(pool, 3) if len(pool) >= 3 else random.choices(pool or [correct], k=3)
    choices = wrongs + [correct]
    random.shuffle(choices)
    options = {k: v for k, v in zip(OPTION_KEYS, choices)}
    correct_key = next(k for k, v in options.items() if v == correct)
    return correct_key, options


def main() -> None:
    random.seed(RANDOM_SEED)
    mol_smiles = load_molecule_smiles()
    fg_map = load_functional_groups()
    all_groups = sorted({g for groups in fg_map.values() for g in groups})

    candidates = [(mid, list(fgs)) for mid, fgs in fg_map.items() if fgs]
    random.shuffle(candidates)
    selected = candidates[: min(QUESTION_COUNT, len(candidates))]

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["question", "options", "ground_truth", "molecule_id"])

        for mid, groups in selected:
            correct_fg = random.choice(groups)
            correct_key, options = build_options(correct_fg, all_groups)
            mol_label = mol_smiles.get(mid, mid)
            question = f"Which functional group is contained in {mol_label}?"
            writer.writerow([question, json.dumps(options), correct_key, mid])

    print(f"Wrote {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
