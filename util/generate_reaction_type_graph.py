import csv
import json
from pathlib import Path
from typing import Dict, Iterable, List, Set, Tuple

BASE_DIR = Path(__file__).resolve().parent
RULES_JSON = BASE_DIR / "reaction_type_rules.json"
REACTION_FG_CSV = BASE_DIR / "csvfile" / "reaction_function_groups.csv"
OUTPUT_CYPHER = BASE_DIR / "cypher_files" / "reaction_types.cypher"


def cypher_string(value: str) -> str:
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def load_rules() -> List[Dict]:
    content = json.loads(RULES_JSON.read_text(encoding="utf-8"))
    return content.get("rules", [])


def load_reaction_rows() -> List[Dict[str, str]]:
    with REACTION_FG_CSV.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def summarize(groups: Set[str]) -> str:
    return " + ".join(sorted(groups)) if groups else "none"


def parse_reactant_groups(raw: str) -> Set[str]:
    if not raw:
        return set()
    data = json.loads(raw)
    groups: Set[str] = set()
    if isinstance(data, dict):
        for names in data.values():
            if isinstance(names, list):
                groups.update(name for name in names if isinstance(name, str) and name)
    return groups


def parse_product_groups(raw: str) -> Set[str]:
    if not raw:
        return set()
    data = json.loads(raw)
    if isinstance(data, list):
        return {name for name in data if isinstance(name, str) and name}
    return set()


def parse_solvents(raw: str) -> List[str]:
    if not raw:
        return []
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return []
    if isinstance(data, list):
        return [name for name in data if isinstance(name, str) and name]
    return []


def build_rule_nodes(statements: List[str], rules: List[Dict]) -> Set[str]:
    processed_ids: Set[str] = set()
    for rule in sorted(rules, key=lambda r: r.get("id", "")):
        rule_id = rule.get("id")
        if not rule_id or rule_id in processed_ids:
            continue
        notes = rule.get("notes", "")
        statements.append(
            f"MERGE (r:ReactionTypeId {{id: {cypher_string(rule_id)}}}) "
            f"SET r.notes = {cypher_string(notes)};"
        )
        processed_ids.add(rule_id)
    return processed_ids


def build_type_nodes(statements: List[str], rules: List[Dict]) -> None:
    type_names = sorted({rule.get("type", "Unknown") for rule in rules if rule.get("type")})
    for type_name in type_names:
        statements.append(
            f"MERGE (t:ReactionType {{name: {cypher_string(type_name)}}});"
        )


def link_rules_to_types(statements: List[str], rules: List[Dict]) -> None:
    for rule in rules:
        rule_id = rule.get("id")
        type_name = rule.get("type")
        if not rule_id or not type_name:
            continue
        statements.append(
            f"MATCH (r:ReactionTypeId {{id: {cypher_string(rule_id)}}}) "
            f"MATCH (t:ReactionType {{name: {cypher_string(type_name)}}}) "
            f"MERGE (r)-[:BELONGS_TO]->(t);"
        )


def link_functional_groups(
    statements: List[str],
    rows: List[Dict[str, str]],
    known_rule_ids: Set[str],
) -> None:
    for row in rows:
        reaction_id = row.get("reaction_id", "").strip()
        rule_id = row.get("reaction_type_id", "").strip()
        if not reaction_id or not rule_id or rule_id not in known_rule_ids:
            continue

        reactant_groups = parse_reactant_groups(row.get("reactant_function_group", ""))
        product_groups = parse_product_groups(row.get("product_function_group", ""))
        solvents = parse_solvents(row.get("solvent", ""))
        if not (reactant_groups or product_groups):
            continue

        all_groups = sorted(reactant_groups.union(product_groups))
        transformation = f"{summarize(reactant_groups)} --> {summarize(product_groups)}"
        solvent_desc = f"In solvent: {', '.join(solvents)}" if solvents else ""

        for fg_name in all_groups:
            statements.append(
                f"MATCH (fg:FunctionalGroup {{name: {cypher_string(fg_name)}}}) "
                f"MATCH (r:ReactionTypeId {{id: {cypher_string(rule_id)}}}) "
                f"MERGE (fg)-[rel:PARTICIPATES_IN]->(r) "
                f"SET rel.functional_groups = {cypher_string(transformation)}, "
                f"rel.solvent = {cypher_string(solvent_desc)};"
            )


def link_solvents(
    statements: List[str],
    rows: List[Dict[str, str]],
    known_rule_ids: Set[str],
) -> None:
    for row in rows:
        rule_id = row.get("reaction_type_id", "").strip()
        if not rule_id or rule_id not in known_rule_ids:
            continue
        solvents = parse_solvents(row.get("solvent", ""))
        if not solvents:
            continue
        solvent_desc = f"In solvent: {', '.join(solvents)}"
        for solvent in solvents:
            statements.append(
                f"MATCH (r:ReactionTypeId {{id: {cypher_string(rule_id)}}}) "
                f"MERGE (s:Solvent {{molecule_id: {cypher_string(solvent)}}}) "
                f"MERGE (s)-[rel:SOLVENT_IN]->(r) "
                f"SET rel.solvent = {cypher_string(solvent_desc)};"
            )


def build_cypher() -> List[str]:
    statements: List[str] = []
    rules = load_rules()
    rows = load_reaction_rows()

    known_rule_ids = build_rule_nodes(statements, rules)
    build_type_nodes(statements, rules)
    link_rules_to_types(statements, rules)
    link_functional_groups(statements, rows, known_rule_ids)
    link_solvents(statements, rows, known_rule_ids)

    return statements


def main() -> None:
    statements = build_cypher()
    OUTPUT_CYPHER.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_CYPHER.write_text("\n".join(statements) + "\n", encoding="utf-8")
    print(f"Wrote {len(statements)} statements to {OUTPUT_CYPHER}")


if __name__ == "__main__":
    main()
