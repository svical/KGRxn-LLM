"""
Reaction Product Prediction — Tool functions for LLM agent tool-use.

Provides two tool functions:
1. predict_reaction_product: Predict product of a reaction given reactants and type
   (Tier 1 exact match + Tier 2 similarity search)
2. find_similar_reactions: Find similar reactions by reactant FG overlap
   (Tier 2 only, for when LLM needs more examples)

Two-tier strategy for predict_reaction_product:
- Tier 1: Query Neo4j for exact match by reactant molecule IDs + reaction type
- Tier 2: Find same-type reactions with overlapping reactant functional groups

Also exports TOOL_SCHEMAS (Qwen2.5 function calling format) and dispatch_tool_call().
"""

import json
import re
from typing import Dict, List, Optional, Set, Tuple

try:
    from neo4j import GraphDatabase
    NEO4J_AVAILABLE = True
except ImportError:
    NEO4J_AVAILABLE = False

from rdkit import Chem
from rdkit.Chem import rdchem

# ---------------------------------------------------------------------------
# Neo4j connection settings
# ---------------------------------------------------------------------------
# Neo4j connection details — see <project>/.env (loaded by _neo4j_config.py)
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent))
from _neo4j_config import NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD, NEO4J_DATABASE  # noqa: E402,F401

# ---------------------------------------------------------------------------
# Functional group SMARTS patterns (~50 subset from reaction_product_rag.py)
# ---------------------------------------------------------------------------
FG_SMARTS = {
    "alkene": Chem.MolFromSmarts("C=C"),
    "alkyne": Chem.MolFromSmarts("C#C"),
    "allene": Chem.MolFromSmarts("C=C=C"),
    "cumulene": Chem.MolFromSmarts("C(=C)=C"),
    "carbocation": Chem.MolFromSmarts("[C+]"),
    "carbanion": Chem.MolFromSmarts("[C-]"),
    "carbene": Chem.MolFromSmarts("[CX2]"),
    "borane": Chem.MolFromSmarts("[BH3]"),
    "boronic_acid": Chem.MolFromSmarts("B(O)O"),
    "boronic_ester": Chem.MolFromSmarts("B(O[#6])O[#6]"),
    "borinic_acid": Chem.MolFromSmarts("B(O)[#6]"),
    "borinic_ester": Chem.MolFromSmarts("B(O[#6])[#6]"),
    "borate_ester": Chem.MolFromSmarts("B(O[#6])(O[#6])O[#6]"),
    "alcohol": Chem.MolFromSmarts("[OX2H][#6]"),
    "alcohol_primary": Chem.MolFromSmarts("[CX4H2][OX2H]"),
    "alcohol_secondary": Chem.MolFromSmarts("[CX4H1]([#6])[OX2H]"),
    "alcohol_tertiary": Chem.MolFromSmarts("[CX4]([#6])([#6])[OX2H]"),
    "alkoxide": Chem.MolFromSmarts("[O-][#6]"),
    "ether": Chem.MolFromSmarts("[OD2]([#6])[#6]"),
    "aryl_ether": Chem.MolFromSmarts("[OD2]([#6])[c]"),
    "phenol": Chem.MolFromSmarts("[c][OX2H]"),
    "phenolate": Chem.MolFromSmarts("[c][O-]"),
    "enol": Chem.MolFromSmarts("[CX3](=C)[OX2H]"),
    "enolate": Chem.MolFromSmarts("[CX3](=C)[O-]"),
    "enol_ether": Chem.MolFromSmarts("[CX3](=C)O[#6]"),
    "ketone": Chem.MolFromSmarts("[CX3](=O)[#6]"),
    "aldehyde": Chem.MolFromSmarts("[CX3H1](=O)[#6]"),
    "carboxylic_acid": Chem.MolFromSmarts("[CX3](=O)[OX2H1]"),
    "carboxylate": Chem.MolFromSmarts("[CX3](=O)[O-]"),
    "ester": Chem.MolFromSmarts("[CX3](=O)O[#6]"),
    "epoxy": Chem.MolFromSmarts("C1OC1"),
    "fluoro": Chem.MolFromSmarts("[F]"),
    "chloro": Chem.MolFromSmarts("[Cl]"),
    "bromo": Chem.MolFromSmarts("[Br]"),
    "iodo": Chem.MolFromSmarts("[I]"),
    "alkyl_halide": Chem.MolFromSmarts("[CX4][F,Cl,Br,I]"),
    "vinyl_halide": Chem.MolFromSmarts("[CX3]=[CX3][F,Cl,Br,I]"),
    "aryl_halide": Chem.MolFromSmarts("[c][F,Cl,Br,I]"),
    "acyl_halide": Chem.MolFromSmarts("[CX3](=O)[Cl,Br,I,F]"),
    "pyrrolic_N": Chem.MolFromSmarts("[nH]"),
    "pyridinic_N": Chem.MolFromSmarts("n"),
    "aromatic_O": Chem.MolFromSmarts("o"),
    "aromatic_S": Chem.MolFromSmarts("s"),
    "primary_amine": Chem.MolFromSmarts("[NX3H2][#6]"),
    "secondary_amine": Chem.MolFromSmarts("[NX3H1]([#6])[#6]"),
    "tertiary_amine": Chem.MolFromSmarts("[NX3]([#6])([#6])[#6]"),
    "amide": Chem.MolFromSmarts("[NX3][CX3](=O)[#6]"),
    "imide": Chem.MolFromSmarts("[CX3](=O)N[CX3](=O)"),
    "carbamate_ester": Chem.MolFromSmarts("NC(=O)O[#6]"),
    "azide": Chem.MolFromSmarts("N=[N+]=[N-]"),
    "azo": Chem.MolFromSmarts("N=N"),
    "nitrile": Chem.MolFromSmarts("C#N"),
    "isocyanate": Chem.MolFromSmarts("N=C=O"),
    "nitro": Chem.MolFromSmarts("[NX3](=O)=O"),
    "urea": Chem.MolFromSmarts("NC(=O)N"),
    "mercaptan": Chem.MolFromSmarts("[SX2H]"),
    "organic_sulfide": Chem.MolFromSmarts("[SX2]([#6])[#6]"),
    "sulfoxide": Chem.MolFromSmarts("[#16X3](=O)"),
    "sulfone": Chem.MolFromSmarts("[#16X4](=O)(=O)"),
    "sulfonic_acid": Chem.MolFromSmarts("S(=O)(=O)[OX2H]"),
    "sulfonamide": Chem.MolFromSmarts("S(=O)(=O)N"),
    "thiocyanate": Chem.MolFromSmarts("S-C#N"),
    "isothiocyanate": Chem.MolFromSmarts("N=C=S"),
}


# ---------------------------------------------------------------------------
# Internal helpers (from reaction_product_rag.py)
# ---------------------------------------------------------------------------

def _find_functional_groups(mol: rdchem.Mol) -> Set[str]:
    """Find all functional groups in a molecule using SMARTS pattern matching."""
    functional_groups = set()
    for name, pattern in FG_SMARTS.items():
        if pattern is None:
            continue
        if mol.HasSubstructMatch(pattern):
            functional_groups.add(name)
    return functional_groups


def _get_functional_groups_for_molecules(smiles_list: List[str]) -> Set[str]:
    """Get combined functional groups for a list of molecules."""
    all_groups = set()
    for smiles in smiles_list:
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is not None:
                groups = _find_functional_groups(mol)
                all_groups.update(groups)
        except Exception:
            continue
    return all_groups


def _canonicalize_smiles(smiles: str) -> Optional[str]:
    """Canonicalize a SMILES string using RDKit."""
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol:
            return Chem.MolToSmiles(mol)
    except Exception:
        pass
    return None


def _get_neo4j_driver():
    """Try to create and return a Neo4j driver, or None."""
    if not NEO4J_AVAILABLE:
        return None
    try:
        driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
        driver.verify_connectivity()
        return driver
    except Exception:
        return None


def _query_molecule_id_by_smiles(driver, smiles: str) -> Optional[str]:
    """Query Neo4j for a Molecule node by canonical SMILES and return its molecule_id."""
    canonical = _canonicalize_smiles(smiles)
    if not canonical:
        return None
    query = """
    MATCH (m:Molecule)
    WHERE m.smiles_canonical = $smiles
    RETURN m.molecule_id AS molecule_id
    LIMIT 1
    """
    with driver.session() as session:
        result = session.run(query, smiles=canonical)
        record = result.single()
        if record:
            return record["molecule_id"]
    return None


def _query_smiles_by_molecule_id(driver, molecule_id: str) -> Optional[str]:
    """Query Neo4j for a Molecule's SMILES by its molecule_id."""
    query = """
    MATCH (m:Molecule {molecule_id: $mol_id})
    RETURN m.smiles_canonical AS smiles
    """
    with driver.session() as session:
        result = session.run(query, mol_id=molecule_id)
        record = result.single()
        if record:
            return record["smiles"]
    return None


def _query_exact_match(
    driver, reactant_mol_ids: List[str], reaction_type: str
) -> Optional[Dict]:
    """
    Query Neo4j for exact match: reactions with matching reactants and reaction type.
    Returns dict with product_smiles and reaction_id if found, None otherwise.
    """
    if not reactant_mol_ids:
        return None

    query = """
    MATCH (rxn:Reaction)-[:CLASSIFIED_AS]->(rt:ReactionType {name: $reaction_type})
    WHERE rxn.reactant_id IS NOT NULL AND rxn.product_id IS NOT NULL
    RETURN rxn.reactant_id AS reactant_id,
           rxn.product_id AS product_id,
           rxn.reaction_id AS reaction_id
    """

    with driver.session() as session:
        result = session.run(query, reaction_type=reaction_type)
        for record in result:
            db_reactant_id = record["reactant_id"]
            try:
                db_reactant_ids = json.loads(db_reactant_id) if db_reactant_id else []
            except (json.JSONDecodeError, TypeError):
                continue

            if all(mol_id in db_reactant_ids for mol_id in reactant_mol_ids):
                product_id = record["product_id"]
                product_smiles = _query_smiles_by_molecule_id(driver, product_id)
                if product_smiles:
                    return {
                        "product_smiles": product_smiles,
                        "reaction_id": record["reaction_id"],
                        "product_id": product_id,
                    }
    return None


def _query_similar_reactions(
    driver,
    reactant_groups: Set[str],
    reaction_type: str,
    limit: int = 5
) -> List[Dict]:
    """Find reactions with similar reactant functional groups and same reaction type."""
    query = """
    MATCH (rxn:Reaction)-[:CLASSIFIED_AS]->(rt:ReactionType {name: $reaction_type})
    WHERE rxn.reaction_smiles IS NOT NULL
    RETURN rxn.reaction_smiles AS reaction_smiles,
           rxn.product_id AS product_id,
           rxn.reactant_id AS reactant_id
    LIMIT 200
    """

    with driver.session() as session:
        result = session.run(query, reaction_type=reaction_type)
        candidates = []
        for record in result:
            rxn_smiles = record["reaction_smiles"]
            if not rxn_smiles or ">>" not in rxn_smiles:
                continue

            parts = rxn_smiles.split(">>")
            if len(parts) != 2:
                continue

            reactants_str = parts[0]
            products_str = parts[1]

            db_reactant_smiles = [s for s in reactants_str.split(".") if s]
            db_reactant_groups = _get_functional_groups_for_molecules(db_reactant_smiles)

            overlap = len(reactant_groups & db_reactant_groups)
            if overlap > 0:
                clean_reactants = re.sub(r':\d+', '', reactants_str)
                clean_products = re.sub(r':\d+', '', products_str)

                product_id = record["product_id"]
                product_smiles = _query_smiles_by_molecule_id(driver, product_id)

                product_for_fg = product_smiles or clean_products
                db_product_groups = _get_functional_groups_for_molecules([product_for_fg])

                candidates.append({
                    "reactants": clean_reactants.replace(".", " + "),
                    "product": product_smiles or clean_products,
                    "similarity_score": overlap,
                    "db_reactant_groups": sorted(db_reactant_groups),
                    "db_product_groups": sorted(db_product_groups),
                })

        candidates.sort(key=lambda x: x["similarity_score"], reverse=True)
        return candidates[:limit]


# ===================================================================
# Tool functions
# ===================================================================

def predict_reaction_product(reactants: List[str], reaction_type: str) -> Dict:
    """Predict the product of a chemical reaction given reactants and reaction type.

    Uses a two-tier strategy:
    - Tier 1: Query Neo4j for exact match by reactant molecule IDs + reaction type
    - Tier 2: Find same-type reactions with overlapping reactant functional groups

    Args:
        reactants: List of reactant SMILES strings (e.g. ['CCO', 'CC(=O)O'])
        reaction_type: Reaction type string (e.g. 'Substitution', 'Oxidation')

    Returns:
        dict with keys:
            success (bool): Whether prediction succeeded
            exact_match (str|None): Product SMILES if exact match found
            similar_reactions (list[dict]): Top similar reactions from Tier 2
            reactant_groups (list[str]): Functional groups in reactants
    """
    if not reactants:
        return {
            "success": False,
            "exact_match": None,
            "similar_reactions": [],
            "reactant_groups": [],
            "error": "No reactants provided",
        }
    if not reaction_type:
        return {
            "success": False,
            "exact_match": None,
            "similar_reactions": [],
            "reactant_groups": [],
            "error": "No reaction type provided",
        }

    reactant_groups = _get_functional_groups_for_molecules(reactants)

    driver = _get_neo4j_driver()
    try:
        # Tier 1: Try exact match
        if driver is not None:
            reactant_mol_ids = []
            for smiles in reactants:
                mol_id = _query_molecule_id_by_smiles(driver, smiles)
                if mol_id:
                    reactant_mol_ids.append(mol_id)

            if reactant_mol_ids:
                exact = _query_exact_match(driver, reactant_mol_ids, reaction_type)
                if exact:
                    return {
                        "success": True,
                        "exact_match": exact["product_smiles"],
                        "similar_reactions": [],
                        "reactant_groups": sorted(reactant_groups),
                    }

        # Tier 2: Similarity search
        similar_reactions = []
        if driver is not None:
            try:
                similar_reactions = _query_similar_reactions(
                    driver, reactant_groups, reaction_type, limit=5
                )
            except Exception:
                pass

        return {
            "success": True,
            "exact_match": None,
            "similar_reactions": similar_reactions,
            "reactant_groups": sorted(reactant_groups),
        }
    except Exception as e:
        return {
            "success": False,
            "exact_match": None,
            "similar_reactions": [],
            "reactant_groups": sorted(reactant_groups),
            "error": str(e),
        }
    finally:
        if driver is not None:
            driver.close()


def find_similar_reactions(reactants: List[str], reaction_type: str) -> Dict:
    """Find similar reactions by reactant functional group overlap (Tier 2 only).

    Skips exact match search — use when the LLM wants more examples or
    the exact match has already been attempted.

    Args:
        reactants: List of reactant SMILES strings
        reaction_type: Reaction type string

    Returns:
        dict with keys:
            success (bool): Whether search succeeded
            similar_reactions (list[dict]): Similar reactions found
            reactant_groups (list[str]): Functional groups in query reactants
    """
    if not reactants:
        return {
            "success": False,
            "similar_reactions": [],
            "reactant_groups": [],
            "error": "No reactants provided",
        }
    if not reaction_type:
        return {
            "success": False,
            "similar_reactions": [],
            "reactant_groups": [],
            "error": "No reaction type provided",
        }

    reactant_groups = _get_functional_groups_for_molecules(reactants)

    driver = _get_neo4j_driver()
    try:
        similar_reactions = []
        if driver is not None:
            try:
                similar_reactions = _query_similar_reactions(
                    driver, reactant_groups, reaction_type, limit=5
                )
            except Exception:
                pass

        return {
            "success": True,
            "similar_reactions": similar_reactions,
            "reactant_groups": sorted(reactant_groups),
        }
    except Exception as e:
        return {
            "success": False,
            "similar_reactions": [],
            "reactant_groups": sorted(reactant_groups),
            "error": str(e),
        }
    finally:
        if driver is not None:
            driver.close()


# ===================================================================
# Tool Schemas — Qwen2.5 function calling format
# ===================================================================

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "predict_reaction_product",
            "description": (
                "Predict the product of a chemical reaction given reactant SMILES "
                "and reaction type. Uses knowledge graph exact match and similarity "
                "search to find the most likely product."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "reactants": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": (
                            "List of reactant SMILES strings, "
                            "e.g. ['Fc1cc(F)c(Br)cc1Br', 'COB(OC)OC']"
                        ),
                    },
                    "reaction_type": {
                        "type": "string",
                        "description": (
                            "Reaction type, e.g. 'Substitution', 'Oxidation', "
                            "'Reduction', 'Addition'"
                        ),
                    },
                },
                "required": ["reactants", "reaction_type"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "find_similar_reactions",
            "description": (
                "Find similar reactions from the knowledge graph by matching "
                "reactant functional groups and reaction type. Returns example "
                "reactions with their products for reasoning."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "reactants": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of reactant SMILES strings",
                    },
                    "reaction_type": {
                        "type": "string",
                        "description": "Reaction type to filter by",
                    },
                },
                "required": ["reactants", "reaction_type"],
            },
        },
    },
]


# ===================================================================
# Dispatcher
# ===================================================================

def dispatch_tool_call(name: str, arguments: dict) -> dict:
    """Route a tool call to the corresponding function."""
    router = {
        "predict_reaction_product": predict_reaction_product,
        "find_similar_reactions": find_similar_reactions,
    }
    fn = router.get(name)
    if fn is None:
        return {"success": False, "error": f"Unknown tool: {name}"}
    try:
        return fn(**arguments)
    except TypeError as e:
        return {"success": False, "error": f"Bad arguments for {name}: {e}"}


# ===================================================================
# Self-test
# ===================================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Reaction Product Tool — self-test")
    parser.add_argument("--no-neo4j", action="store_true",
                        help="Skip Neo4j (test RDKit-only paths)")
    args = parser.parse_args()

    if args.no_neo4j:
        NEO4J_AVAILABLE = False

    print("=" * 60)
    print("Reaction Product Tool — Self-test")
    print("=" * 60)

    passed = 0
    failed = 0

    def _test(label, result, expect_success=True):
        global passed, failed
        ok = result.get("success", False) == expect_success
        status = "PASS" if ok else "FAIL"
        if ok:
            passed += 1
        else:
            failed += 1
        print(f"\n[{status}] {label}")
        print(f"  Result: {json.dumps(result, indent=2)}")

    # Test 1: predict_reaction_product
    print("\n--- Test 1: predict_reaction_product ---")
    r = predict_reaction_product(
        reactants=["Fc1cc(F)c(Br)cc1Br", "COB(OC)OC"],
        reaction_type="Substitution"
    )
    _test("Predict product for substitution", r)
    if r["success"]:
        assert "reactant_groups" in r
        assert isinstance(r["reactant_groups"], list)
        print(f"  Reactant groups: {r['reactant_groups']}")

    # Test 2: find_similar_reactions
    print("\n--- Test 2: find_similar_reactions ---")
    r = find_similar_reactions(
        reactants=["Fc1cc(F)c(Br)cc1Br", "COB(OC)OC"],
        reaction_type="Substitution"
    )
    _test("Find similar reactions", r)

    # Test 3: Empty reactants
    print("\n--- Test 3: Empty reactants ---")
    r = predict_reaction_product(reactants=[], reaction_type="Substitution")
    _test("Empty reactants fails gracefully", r, expect_success=False)

    # Test 4: Empty reaction type
    print("\n--- Test 4: Empty reaction type ---")
    r = predict_reaction_product(reactants=["CCO"], reaction_type="")
    _test("Empty reaction type fails gracefully", r, expect_success=False)

    # Test 5: find_similar_reactions — empty inputs
    print("\n--- Test 5: find_similar_reactions empty ---")
    r = find_similar_reactions(reactants=[], reaction_type="Oxidation")
    _test("Empty reactants for find_similar", r, expect_success=False)

    # Test 6: dispatch_tool_call routing
    print("\n--- Test 6: dispatch_tool_call ---")
    r = dispatch_tool_call("predict_reaction_product", {
        "reactants": ["CCO"],
        "reaction_type": "Oxidation",
    })
    _test("Dispatch predict_reaction_product", r)

    r = dispatch_tool_call("find_similar_reactions", {
        "reactants": ["CCO"],
        "reaction_type": "Oxidation",
    })
    _test("Dispatch find_similar_reactions", r)

    r = dispatch_tool_call("nonexistent_tool", {})
    assert r.get("success") is False
    print(f"\n  Unknown tool: {json.dumps(r, indent=2)}")

    # Test 7: TOOL_SCHEMAS format check
    print("\n--- Test 7: TOOL_SCHEMAS format ---")
    assert isinstance(TOOL_SCHEMAS, list)
    assert len(TOOL_SCHEMAS) == 2
    for schema in TOOL_SCHEMAS:
        assert schema["type"] == "function"
        assert "name" in schema["function"]
        assert "parameters" in schema["function"]
    print("[PASS] TOOL_SCHEMAS has 2 valid entries")
    passed += 1

    print("\n" + "=" * 60)
    print(f"Results: {passed} passed, {failed} failed")
    print("=" * 60)
