"""
Augment reaction_product_questions.csv with multiple-choice options.

Reads benchmark/reaction_product_questions.csv, generates 3 distractor
products per row, and writes benchmark/reaction_product_questions_mc.csv
with columns: question, ground_truth, reaction_id, options (JSON dict).
ground_truth holds the correct option key (A/B/C/D).
"""
import json
import random
import csv

INPUT_CSV = "benchmark/reaction_product_questions_ood.csv"
OUTPUT_CSV = "benchmark/reaction_product_questions_mc.csv"
RANDOM_SEED = 42
OPTION_KEYS = ["A", "B", "C", "D"]
HALOGENS = ["F", "Cl", "Br", "I"]


# -----------------------------
# Mutation Operators
# -----------------------------
def mutate_halogen(smiles):
    for h in HALOGENS:
        if h in smiles:
            replacements = [x for x in HALOGENS if x != h]
            return smiles.replace(h, random.choice(replacements), 1)
    return None


def mutate_carbonyl_neighbor(smiles):
    replacements = {
        "C(=O)Cl": ["C(=O)F", "C(=O)Br"],
        "C(=O)O": ["C(=O)OC", "C(=O)OCC"],
        "C(=O)N": ["C(=O)NH", "C(=O)N(CH3)"],
    }
    for key, vals in replacements.items():
        if key in smiles:
            return smiles.replace(key, random.choice(vals))
    return None


def mutate_small_substituent(smiles):
    """Insert a small substituent at the end or replace a simple group."""
    options = ["F", "Cl", "Br", "C", "CF3", "CH3"]
    return smiles + random.choice(options)


def mutate_functional_group(smiles):
    replacements = {
        "OH": ["OCH3", "NH2", "SH"],
        "NH": ["N(CH3)", "NH2", "NHO"],
        "SO2N": ["SO2NH", "SO2NCH3"],
        "OC": ["OCC", "OCH3"],
    }
    for key, vals in replacements.items():
        if key in smiles:
            return smiles.replace(key, random.choice(vals))
    return None


def mutate_aromatic_position(smiles):
    """Shift a substituent location: c1ccc(X)cc1 → c1cc(X)ccc1."""
    if "c1" not in smiles:
        return None
    if ")" not in smiles:
        return None
    return smiles.replace("c1c", "c1cc", 1)


def mutate_double_bond(smiles):
    if "C=C" in smiles:
        return smiles.replace("C=C", "CC", 1)
    if "CC" in smiles:
        return smiles.replace("CC", "C=C", 1)
    return None


def delete_substituent(smiles):
    for sub in ["Cl", "Br", "F", "CH3"]:
        if sub in smiles:
            return smiles.replace(sub, "")
    return None


# All mutation functions listed for weighted sampling
MUTATORS = [
    mutate_halogen,
    mutate_carbonyl_neighbor,
    mutate_functional_group,
    mutate_aromatic_position,
    mutate_double_bond,
    delete_substituent,
    mutate_small_substituent,
]


def generate_wrong_answers(gt, n=3):
    wrong = set()
    tries = 0
    while len(wrong) < n and tries < 200:
        tries += 1
        mutator = random.choice(MUTATORS)
        cand = mutator(gt)
        if cand and cand != gt:
            wrong.add(cand)

    # fallback if mutations fail
    while len(wrong) < n:
        wrong.add(gt + random.choice(["F", "Cl", "Br"]))

    return list(wrong)


def build_options(gt: str) -> tuple[str, dict]:
    """Return (correct_key, options_dict)."""
    wrongs = generate_wrong_answers(gt, n=3)
    choices = wrongs + [gt]
    random.shuffle(choices)
    options = {key: val for key, val in zip(OPTION_KEYS, choices)}
    correct_key = next(k for k, v in options.items() if v == gt)
    return correct_key, options


def main():
    random.seed(RANDOM_SEED)
    with open(INPUT_CSV, newline="", encoding="utf-8") as handle:
        reader = list(csv.DictReader(handle))

    output_rows = []
    for row in reader:
        gt = row.get("ground_truth", "")
        key, opts = build_options(gt)
        row["options"] = json.dumps(opts)
        row["ground_truth"] = key  # now stores correct option label
        output_rows.append(row)

    base_fields = list(reader[0].keys()) if reader else ["question", "ground_truth", "reaction_id"]
    fieldnames = base_fields + ([ "options"] if "options" not in base_fields else [])

    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(output_rows)

    print(f"Wrote multiple-choice file to {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
