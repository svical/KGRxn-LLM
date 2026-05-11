import csv
from pathlib import Path
from typing import List

BASE_DIR = Path(__file__).resolve().parent
FG_DESCRIPTION_CSV = BASE_DIR / "csvfile" / "FG_description.csv"
OUTPUT_CYPHER = BASE_DIR / "cypher_files" / "functional_group_descriptions.cypher"


def cypher_string(value: str) -> str:
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def build_statements() -> List[str]:
    statements: List[str] = []
    with FG_DESCRIPTION_CSV.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            name = row.get("functional_group", "").strip()
            description = row.get("description", "").strip()
            if not name or not description:
                continue
            statements.append(
                f"MATCH (fg:FunctionalGroup {{name: {cypher_string(name)}}}) "
                f"SET fg.description = {cypher_string(description)};"
            )
    return statements


def main() -> None:
    statements = build_statements()
    OUTPUT_CYPHER.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_CYPHER.write_text("\n".join(statements) + "\n", encoding="utf-8")
    print(f"Wrote {len(statements)} statements to {OUTPUT_CYPHER}")


if __name__ == "__main__":
    main()
