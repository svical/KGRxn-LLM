import csv
import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple
from collections import Counter, defaultdict

BASE_DIR = Path(__file__).resolve().parent
REACTION_FG_CSV = BASE_DIR / "csvfile" / "reaction_function_groups.csv"
RULES_JSON = BASE_DIR / "reaction_type_rules.json"


def load_rules() -> List[Dict]:
    data = json.loads(RULES_JSON.read_text(encoding="utf-8"))
    rules = data.get("rules", [])
    # Preserve original ordering for stable tie-breaking
    return sorted(
        rules,
        key=lambda r: (r.get("priority", 10_000), rules.index(r)),
    )


def load_rows() -> Tuple[List[Dict[str, str]], List[str]]:
    with REACTION_FG_CSV.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        fieldnames = reader.fieldnames or []
    return rows, fieldnames


def to_set(values: Optional[Iterable[str]]) -> Set[str]:
    if not values:
        return set()
    return {v for v in values if v}


def parse_reactant_groups(raw: str) -> Set[str]:
    if not raw:
        return set()
    data = json.loads(raw)
    if not isinstance(data, dict):
        return set()
    groups: Set[str] = set()
    for names in data.values():
        if isinstance(names, list):
            groups.update(name for name in names if name)
    return groups


def parse_product_groups(raw: str) -> Set[str]:
    if not raw:
        return set()
    data = json.loads(raw)
    if isinstance(data, list):
        return {name for name in data if name}
    return set()


def has_any(source: Set[str], required: Iterable[str]) -> bool:
    req_set = to_set(required)
    return not req_set or bool(source.intersection(req_set))


def has_all(source: Set[str], required: Iterable[str]) -> bool:
    req_set = to_set(required)
    return all(name in source for name in req_set)


def rule_matches(rule: Dict, reactant_groups: Set[str], product_groups: Set[str]) -> bool:
    conditions = rule.get("conditions", {})
    if not conditions:
        return True

    if "removed_any_of" in conditions and not has_any(reactant_groups, conditions["removed_any_of"]):
        return False
    if "removed_all_of" in conditions and not has_all(reactant_groups, conditions["removed_all_of"]):
        return False
    if "added_any_of" in conditions and not has_any(product_groups, conditions["added_any_of"]):
        return False
    if "added_all_of" in conditions and not has_all(product_groups, conditions["added_all_of"]):
        return False

    # Other condition types (requires_same_site, etc.) are not evaluated due to limited data;
    # assume they pass if present.
    return True


def assign_rule(
    rules: List[Dict],
    reactant_groups: Set[str],
    product_groups: Set[str],
) -> Tuple[str, str]:
    for rule in rules:
        if rule_matches(rule, reactant_groups, product_groups):
            return rule.get("type", "Unknown"), rule.get("id", "")
    return "Unknown", ""


def update_csv() -> None:
    rows, header = load_rows()
    rules = load_rules()

    new_rows: List[Dict[str, str]] = []
    removed_unknown = 0

    # Statistics tracking
    category_counts: Counter = Counter()
    subcategory_by_category: Dict[str, Counter] = defaultdict(Counter)

    for row in rows:
        reactant_groups = parse_reactant_groups(row.get("reactant_function_group", ""))
        product_groups = parse_product_groups(row.get("product_function_group", ""))
        reaction_type, rule_id = assign_rule(rules, reactant_groups, product_groups)
        row["reaction_type"] = reaction_type
        row["reaction_type_id"] = rule_id
        if reaction_type == "Unknown":
            removed_unknown += 1
            continue  # drop rows with unknown reaction type
        new_rows.append(row)

        # Update statistics
        category_counts[reaction_type] += 1
        subcategory_by_category[reaction_type][rule_id] += 1

    # Ensure new columns appended without duplication
    base_header = [col for col in header if col not in {"reaction_type", "reaction_type_id"}]
    fieldnames = base_header + ["reaction_type", "reaction_type_id"]

    with REACTION_FG_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(new_rows)

    print(
        f"Updated {REACTION_FG_CSV} with reaction_type columns for {len(new_rows)} reactions "
        f"(removed {removed_unknown} unknowns)."
    )

    # Print statistics
    print("\n" + "="*60)
    print("Reaction Type Statistics:")
    print("="*60)

    for category in sorted(category_counts.keys()):
        count = category_counts[category]
        print(f"\n{category}: {count} reactions")

        # Print subcategories
        subcategories = subcategory_by_category[category]
        if subcategories:
            print(f"  Subcategories:")
            for subcategory in sorted(subcategories.keys()):
                subcount = subcategories[subcategory]
                print(f"    - {subcategory}: {subcount}")

    print("\n" + "="*60)
    print(f"Total categories: {len(category_counts)}")
    total_subcategories = sum(len(subs) for subs in subcategory_by_category.values())
    print(f"Total subcategories: {total_subcategories}")
    print(f"Total reactions: {len(new_rows)}")
    print("="*60)


def main() -> None:
    update_csv()


if __name__ == "__main__":
    main()
