#!/usr/bin/env python3
"""
Generate reagent-prediction questions (multiple choice).

Output: benchmark/reagent_questions.csv with columns:
question, options, ground_truth, reaction_id

Question template:
"<reactant1> + <reactant2> -> <product>, what are possible reagents
(catalysts, solvents, or ancillary substances) to perform this reaction?"

Data source: uses the "unchanged agents" column from reaction_function_groups.csv
(not the SOLVENT role from reaction_participants.csv) to identify the correct reagent.

Only reactions with exactly ONE unchanged agent are eligible, so each correct
answer is a single molecule — avoiding multi-molecule answers that are easy to hack.

Options: A, B, C, D (1 correct + 3 wrong from other unchanged agents)
Ground truth: A, B, C, or D
"""
import csv
import json
import random
from pathlib import Path
from typing import Dict, List, Set, Tuple

BASE_DIR = Path(__file__).resolve().parent.parent
FUNC_GROUPS_CSV = BASE_DIR / "csvfile" / "reaction_function_groups.csv"
MOLECULES_CSV = BASE_DIR / "csvfile" / "molecules.csv"
OUTPUT_CSV = BASE_DIR / "benchmark" / "reagent_questions.csv"
QUESTION_COUNT = 100
RANDOM_SEED = 42


def load_molecules() -> Dict[str, str]:
    """Return molecule_id -> smiles_canonical."""
    mapping: Dict[str, str] = {}
    with MOLECULES_CSV.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            mid = (row.get("molecule_id") or "").strip()
            smi = (row.get("smiles_canonical") or "").strip() or (row.get("smiles_raw") or "").strip()
            if mid:
                mapping[mid] = smi or mid
    return mapping


def load_reactions() -> Tuple[List[Dict], Set[str]]:
    """Load reactions from reaction_function_groups.csv.

    Returns:
        eligible: list of dicts with reaction_id, reactant SMILES list,
                  product SMILES, and single agent SMILES
        all_agent_smiles: set of all unchanged agent SMILES across all reactions
    """
    mol_lookup = load_molecules()
    eligible: List[Dict] = []
    all_agent_smiles: Set[str] = set()

    with FUNC_GROUPS_CSV.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rid = (row.get("reaction_id") or "").strip()
            if not rid:
                continue

            # Parse unchanged agents
            agents_raw = (row.get("unchanged agents") or "").strip()
            if not agents_raw:
                continue
            try:
                agent_ids = json.loads(agents_raw)
            except (json.JSONDecodeError, TypeError):
                continue
            if not isinstance(agent_ids, list):
                continue

            # Collect all agent SMILES for the distractor pool
            for aid in agent_ids:
                smi = mol_lookup.get(aid)
                if smi:
                    all_agent_smiles.add(smi)

            # Only keep reactions with exactly 1 unchanged agent
            if len(agent_ids) != 1:
                continue

            agent_smiles = mol_lookup.get(agent_ids[0])
            if not agent_smiles:
                continue

            # Parse reactant IDs
            reactant_raw = (row.get("reactant_id") or "").strip()
            try:
                reactant_ids = json.loads(reactant_raw)
            except (json.JSONDecodeError, TypeError):
                continue
            if not reactant_ids:
                continue

            reactant_smiles = [mol_lookup.get(mid, mid) for mid in reactant_ids]

            # Parse product ID
            product_id = (row.get("product_id") or "").strip()
            if not product_id:
                continue
            product_smiles = mol_lookup.get(product_id, product_id)

            eligible.append({
                "reaction_id": rid,
                "reactants": reactant_smiles,
                "product": product_smiles,
                "agent": agent_smiles,
            })

    return eligible, all_agent_smiles


def make_question(reactants: List[str], product: str) -> str:
    """Generate question string with arrow format."""
    reactants_str = " + ".join(reactants)
    return (
        f"{reactants_str} -> {product}, "
        f"what are possible reagents (catalysts, solvents, or ancillary substances) to perform this reaction?"
    )


def generate_wrong_options(
    correct_smiles: str,
    all_agents: List[str],
    num_options: int = 3,
) -> List[str]:
    """Generate wrong options by picking random agents different from the correct one."""
    available = [s for s in all_agents if s != correct_smiles]
    if len(available) < num_options:
        return available
    return random.sample(available, num_options)


def main() -> None:
    random.seed(RANDOM_SEED)
    eligible, all_agent_smiles = load_reactions()
    all_agent_list = sorted(all_agent_smiles)  # deterministic order

    print(f"Total reactions with exactly 1 unchanged agent: {len(eligible)}")
    print(f"Total unique agent molecules in pool: {len(all_agent_list)}")

    random.shuffle(eligible)
    selected = eligible[: min(QUESTION_COUNT, len(eligible))]

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["question", "options", "ground_truth", "reaction_id"])

        for entry in selected:
            question = make_question(entry["reactants"], entry["product"])
            correct_answer = entry["agent"]

            wrong_options = generate_wrong_options(
                correct_answer, all_agent_list, num_options=3
            )

            # Shuffle correct + wrong, assign A/B/C/D
            all_options = [correct_answer] + wrong_options
            random.shuffle(all_options)

            options_dict = {}
            ground_truth = "A"
            for i, opt in enumerate(all_options):
                letter = chr(ord("A") + i)
                options_dict[letter] = opt
                if opt == correct_answer:
                    ground_truth = letter

            options_json = json.dumps(options_dict)
            writer.writerow([question, options_json, ground_truth, entry["reaction_id"]])

    print(f"Wrote {len(selected)} questions to {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
