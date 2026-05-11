import csv
import json
from pathlib import Path
from typing import Dict, List, Tuple

BASE_DIR = Path(__file__).resolve().parent
REACTIONS_CSV = BASE_DIR / "csvfile" / "reactions.csv"
REACTION_FG_CSV = BASE_DIR / "csvfile" / "reaction_function_groups.csv"
OUTPUT_CYPHER = BASE_DIR / "cypher_files" / "reactions.cypher"


def cypher_string(value: str) -> str:
    # Remove carriage returns and replace newlines with spaces
    value = value.replace('\r', '').replace('\n', ' ')
    # Escape backslashes and double quotes
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def load_reaction_smiles() -> Dict[str, str]:
    smiles_map: Dict[str, str] = {}
    with REACTIONS_CSV.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            reaction_id = row.get("reaction_id", "").strip()
            reaction_smiles = row.get("reaction_smiles", "").strip()
            if reaction_id:
                smiles_map[reaction_id] = reaction_smiles
    return smiles_map


def build_reaction_nodes() -> List[str]:
    statements: List[str] = []
    smiles_lookup = load_reaction_smiles()

    with REACTION_FG_CSV.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            reaction_id = row.get("reaction_id", "").strip()
            if not reaction_id:
                continue

            reactant_id = row.get("reactant_id", "")
            product_id = row.get("product_id", "")
            reaction_type = row.get("reaction_type", "").strip()
            reaction_smiles = smiles_lookup.get(reaction_id, "")
            explanation = row.get("explanation", "").strip()
            unchanged_agents = row.get("unchanged agents", "")
            formed_function_group = row.get("formed_function_group", "")
            consumed_function_group = row.get("consumed_function_group", "")

            statements.append(
                f"MERGE (rxn:Reaction {{reaction_id: {cypher_string(reaction_id)}}}) "
                f"SET rxn.reactant_id = {cypher_string(reactant_id)}, "
                f"rxn.product_id = {cypher_string(product_id)}, "
                f"rxn.reaction_smiles = {cypher_string(reaction_smiles)}, "
                f"rxn.explanation = {cypher_string(explanation)}, "
                f"rxn.unchanged_agents = {cypher_string(unchanged_agents)}, "
                f"rxn.formed_function_group = {cypher_string(formed_function_group)}, "
                f"rxn.consumed_function_group = {cypher_string(consumed_function_group)};"
            )

            if reaction_type:
                statements.append(
                    f"MATCH (rxn:Reaction {{reaction_id: {cypher_string(reaction_id)}}}) "
                    f"MATCH (rt:ReactionType {{name: {cypher_string(reaction_type)}}}) "
                    f"MERGE (rxn)-[:CLASSIFIED_AS]->(rt);"
                )

    return statements


def main() -> None:
    statements = build_reaction_nodes()
    OUTPUT_CYPHER.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_CYPHER.write_text("\n".join(statements) + "\n", encoding="utf-8")
    print(f"Wrote {len(statements)} Cypher statements to {OUTPUT_CYPHER}")


if __name__ == "__main__":
    main()
