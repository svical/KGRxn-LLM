"""
RAG method for reaction product prediction questions.

This script implements a two-tier search strategy:
1. Exact Match: Query Neo4j for reactions with matching reactants and reaction type,
   return the product directly
2. Fallback: Find reactions with similar reactant functional groups and the same
   reaction type, return similar reactions as RAG context
"""

import re
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

try:
    from neo4j import GraphDatabase
    NEO4J_AVAILABLE = True
except ImportError:
    NEO4J_AVAILABLE = False
    print("Warning: neo4j driver not available.")

from rdkit import Chem
from rdkit.Chem import rdchem

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent

# Neo4j connection details — see <project>/.env (loaded by _neo4j_config.py)
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent))
from _neo4j_config import NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD, NEO4J_DATABASE  # noqa: E402,F401

# Functional group SMARTS patterns (from 2get_functionGroup.py)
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


def find_functional_groups(mol: rdchem.Mol) -> Set[str]:
    """Find all functional groups in a molecule using SMARTS pattern matching."""
    functional_groups = set()
    for name, pattern in FG_SMARTS.items():
        if pattern is None:
            continue
        if mol.HasSubstructMatch(pattern):
            functional_groups.add(name)
    return functional_groups


def get_functional_groups_for_molecules(smiles_list: List[str]) -> Set[str]:
    """Get combined functional groups for a list of molecules."""
    all_groups = set()
    for smiles in smiles_list:
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is not None:
                groups = find_functional_groups(mol)
                all_groups.update(groups)
        except Exception:
            continue
    return all_groups


def canonicalize_smiles(smiles: str) -> Optional[str]:
    """Canonicalize a SMILES string using RDKit."""
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol:
            return Chem.MolToSmiles(mol)
    except Exception:
        pass
    return None


def extract_from_question(question: str) -> Tuple[List[str], str]:
    """
    Extract reactants and reaction type from question.
    Format: "<reactant1> reacts with <reactant2> in a <reaction_type> reaction. What product is expected?"

    Returns:
        Tuple of (reactant_smiles_list, reaction_type)
    """
    # Extract reaction type
    type_match = re.search(r"in a (\w+) reaction", question)
    reaction_type = type_match.group(1) if type_match else ""

    # Extract reactants part (before "in a")
    reactants_match = re.search(r"^(.+?) in a \w+ reaction", question)
    if not reactants_match:
        return [], reaction_type

    reactants_str = reactants_match.group(1)

    # Split by " reacts with " to get individual reactants
    reactants = []
    parts = reactants_str.split(" reacts with ")
    for part in parts:
        part = part.strip()
        if part:
            reactants.append(part)

    return reactants, reaction_type


def query_molecule_id_by_smiles(driver, smiles: str) -> Optional[str]:
    """Query Neo4j for a Molecule node by canonical SMILES and return its molecule_id."""
    canonical = canonicalize_smiles(smiles)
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


def query_smiles_by_molecule_id(driver, molecule_id: str) -> Optional[str]:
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


def query_exact_match(driver, reactant_mol_ids: List[str], reaction_type: str) -> Optional[Dict]:
    """
    Query Neo4j for exact match: reactions with matching reactants and reaction type.

    Returns:
        Dict with product_smiles and reaction_id if found, None otherwise
    """
    import json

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

            # Check if all query reactant IDs are in the database reactant list
            if all(mol_id in db_reactant_ids for mol_id in reactant_mol_ids):
                # Found a match, get the product SMILES
                product_id = record["product_id"]
                product_smiles = query_smiles_by_molecule_id(driver, product_id)

                if product_smiles:
                    return {
                        "product_smiles": product_smiles,
                        "reaction_id": record["reaction_id"],
                        "product_id": product_id
                    }

    return None


def query_similar_reactions(
    driver,
    reactant_groups: Set[str],
    reaction_type: str,
    limit: int = 5
) -> List[Dict]:
    """
    Find reactions with similar reactant functional groups and same reaction type.
    """
    import json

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

            # Parse the reaction SMILES to get reactant functional groups
            parts = rxn_smiles.split(">>")
            if len(parts) != 2:
                continue

            reactants_str = parts[0]
            products_str = parts[1]

            # Get functional groups from reactants
            db_reactant_smiles = [s for s in reactants_str.split(".") if s]
            db_reactant_groups = get_functional_groups_for_molecules(db_reactant_smiles)

            # Calculate similarity score
            overlap = len(reactant_groups & db_reactant_groups)

            if overlap > 0:
                # Clean up SMILES for display
                clean_reactants = re.sub(r':\d+', '', reactants_str)
                clean_products = re.sub(r':\d+', '', products_str)

                # Get product SMILES
                product_id = record["product_id"]
                product_smiles = query_smiles_by_molecule_id(driver, product_id)

                # Get product functional groups
                product_for_fg = product_smiles or clean_products
                db_product_groups = get_functional_groups_for_molecules([product_for_fg])

                candidates.append({
                    "reactants": clean_reactants.replace(".", " + "),
                    "product": product_smiles or clean_products,
                    "similarity_score": overlap,
                    "db_reactant_groups": list(db_reactant_groups),
                    "db_product_groups": list(db_product_groups)
                })

        # Sort by similarity and return top results
        candidates.sort(key=lambda x: x["similarity_score"], reverse=True)
        return candidates[:limit]


def get_reaction_product_rag(question: str, use_neo4j: bool = True) -> str:
    """
    Get RAG content for a reaction product prediction question.

    Args:
        question: Question string, e.g., "A reacts with B in a Substitution reaction. What product is expected?"
        use_neo4j: Whether to use Neo4j knowledge graph (default: True)

    Returns:
        RAG content string for the LLM to use
    """
    driver = None
    if use_neo4j and NEO4J_AVAILABLE:
        try:
            driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
            driver.verify_connectivity()
        except Exception as e:
            print(f"Could not connect to Neo4j: {e}")
            driver = None

    try:
        # Extract reactants and reaction type from question
        reactants, reaction_type = extract_from_question(question)

        if not reactants:
            return "Error: Could not extract reactants from question."
        if not reaction_type:
            return "Error: Could not extract reaction type from question."

        # Get functional groups for reactants
        reactant_groups = get_functional_groups_for_molecules(reactants)

        # Tier 1: Try exact match
        if driver is not None:
            # Find molecule IDs for reactants
            reactant_mol_ids = []
            for smiles in reactants:
                mol_id = query_molecule_id_by_smiles(driver, smiles)
                if mol_id:
                    reactant_mol_ids.append(mol_id)

            # Try exact match if we found some molecule IDs
            if reactant_mol_ids:
                exact_match = query_exact_match(driver, reactant_mol_ids, reaction_type)
                if exact_match:
                    return f"[Exact Match Found]\nProduct: {exact_match['product_smiles']}"

        # Tier 2: Similarity search
        rag_parts = []
        rag_parts.append("[Functional Group Analysis]")
        rag_parts.append(f"Reactants: {', '.join(reactants)}")
        rag_parts.append(f"Reaction type: {reaction_type}")
        rag_parts.append(f"Reactant functional groups: {', '.join(sorted(reactant_groups)) if reactant_groups else 'none'}")

        if driver is not None:
            try:
                similar_reactions = query_similar_reactions(
                    driver, reactant_groups, reaction_type, limit=5
                )

                if similar_reactions:
                    rag_parts.append(f"\n[Similar {reaction_type} Reactions from Knowledge Graph]")
                    for i, rxn in enumerate(similar_reactions, 1):
                        rag_parts.append(f"{i}. Reactants: {rxn['reactants']}")
                        rag_parts.append(f"   Product: {rxn['product']}")
                        rag_parts.append(f"   Reactant groups: {', '.join(rxn['db_reactant_groups'])}")
                        rag_parts.append(f"   Product groups: {', '.join(rxn['db_product_groups'])}")
                else:
                    rag_parts.append(f"\n[No similar {reaction_type} reactions found in knowledge graph]")
            except Exception as e:
                rag_parts.append(f"\n[Error searching knowledge graph: {e}]")
        else:
            rag_parts.append("\n[Knowledge graph not available]")

        return "\n".join(rag_parts)

    finally:
        if driver is not None:
            driver.close()


def main():
    """Main function for testing."""
    import argparse

    parser = argparse.ArgumentParser(description="RAG method for reaction product prediction")
    parser.add_argument("--question", type=str, help="Single question to answer (for testing)")
    parser.add_argument("--no-neo4j", action="store_true", help="Skip Neo4j")

    args = parser.parse_args()

    if args.question:
        print(f"Question: {args.question}\n")
        rag_content = get_reaction_product_rag(args.question, use_neo4j=not args.no_neo4j)
        print("RAG Content:")
        print(rag_content)
    else:
        # Test with a sample question
        test_question = "Fc1cc(F)c(Br)cc1Br reacts with COB(OC)OC in a Substitution reaction. What product is expected?"
        print(f"Test Question: {test_question}\n")
        rag_content = get_reaction_product_rag(test_question)
        print("RAG Content:")
        print(rag_content)


if __name__ == "__main__":
    main()
