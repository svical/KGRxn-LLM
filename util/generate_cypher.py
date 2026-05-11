import csv
import json
from pathlib import Path
from typing import Dict, List, Set, Tuple

BASE_DIR = Path(__file__).resolve().parent
MOLECULES_CSV = BASE_DIR / "csvfile" / "molecules.csv"
FUNCTION_GROUPS_CSV = BASE_DIR / "csvfile" / "reaction_function_groups.csv"
PARTICIPANTS_CSV = BASE_DIR / "csvfile" / "reaction_participants.csv"
OUTPUT_CYPHER = BASE_DIR / "cypher_files" / "molecules_and_FG.cypher"


def cypher_string(value: str) -> str:
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def load_molecules() -> Dict[str, str]:
    molecules: Dict[str, str] = {}
    with MOLECULES_CSV.open(newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            molecule_id = row.get("molecule_id", "").strip()
            smiles = row.get("smiles_canonical", "").strip()
            if molecule_id:
                molecules[molecule_id] = smiles
    return molecules


def load_function_groups() -> Tuple[Dict[str, Set[str]], Set[str]]:
    mol_to_groups: Dict[str, Set[str]] = {}
    group_names: Set[str] = set()

    with FUNCTION_GROUPS_CSV.open(newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            reactant_map: Dict[str, List[str]] = {}
            product_list: List[str] = []

            if row.get("reactant_function_group"):
                reactant_map = json.loads(row["reactant_function_group"])
            if row.get("product_function_group"):
                product_list = json.loads(row["product_function_group"])

            for molecule_id, groups in reactant_map.items():
                clean_id = molecule_id.strip()
                if not clean_id:
                    continue
                mol_to_groups.setdefault(clean_id, set()).update(groups)
                group_names.update(groups)

            product_id = row.get("product_id", "").strip()
            if product_id and product_list:
                mol_to_groups.setdefault(product_id, set()).update(product_list)
                group_names.update(product_list)

    return mol_to_groups, group_names


def load_participant_roles() -> Tuple[Set[str], Set[str]]:
    """
    Return molecule ids that should be Molecule nodes (reactants/products)
    and molecule ids that should be Solvent nodes.
    """
    molecule_ids: Set[str] = set()
    solvent_ids: Set[str] = set()

    with PARTICIPANTS_CSV.open(newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            mol_id = row.get("molecule_id", "").strip()
            role = row.get("role", "").strip().upper()
            if not mol_id:
                continue
            if role == "SOLVENT":
                solvent_ids.add(mol_id)
            elif role in {"REACTANT", "PRODUCT"}:
                molecule_ids.add(mol_id)
    return molecule_ids, solvent_ids


def build_cypher() -> List[str]:
    molecules = load_molecules()
    molecule_groups, function_groups = load_function_groups()
    participant_molecules, solvents = load_participant_roles()

    statements: List[str] = []

    # Create Molecule nodes for reactants/products
    for molecule_id in sorted(participant_molecules):
        smiles = molecules.get(molecule_id, "")
        statements.append(
            f"MERGE (m:Molecule {{molecule_id: {cypher_string(molecule_id)}}}) "
            f"SET m.smiles_canonical = {cypher_string(smiles)};"
        )

    # Create Solvent nodes for solvent-only molecules
    for molecule_id in sorted(solvents - participant_molecules):
        smiles = molecules.get(molecule_id, "")
        statements.append(
            f"MERGE (s:Solvent {{molecule_id: {cypher_string(molecule_id)}}}) "
            f"SET s.smiles_canonical = {cypher_string(smiles)};"
        )

    for group_name in sorted(function_groups):
        statements.append(
            f"MERGE (fg:FunctionalGroup {{name: {cypher_string(group_name)}}});"
        )

    for molecule_id in sorted(molecule_groups):
        if molecule_id not in participant_molecules:
            continue  # skip groups for molecules not present as reactant/product
        groups = sorted(molecule_groups[molecule_id])
        for group_name in groups:
            statements.append(
                f"MATCH (m:Molecule {{molecule_id: {cypher_string(molecule_id)}}}) "
                f"MATCH (fg:FunctionalGroup {{name: {cypher_string(group_name)}}}) "
                f"MERGE (m)-[:HAS_FUNCTION_GROUP]->(fg);"
            )

    return statements


def main() -> None:
    statements = build_cypher()
    OUTPUT_CYPHER.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_CYPHER.write_text("\n".join(statements) + "\n", encoding="utf-8")
    print(f"Wrote {len(statements)} Cypher statements to {OUTPUT_CYPHER}")


if __name__ == "__main__":
    main()
