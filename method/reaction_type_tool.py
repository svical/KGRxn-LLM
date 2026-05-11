"""
Reaction Type Identification — Tool functions for LLM agent tool-use.

Provides two tool functions:
1. identify_reaction_type: Identify the reaction type of a chemical reaction
   (Tier 1 exact match + Tier 2 similarity search)
2. analyze_fg_transformation: Analyze functional group changes in a reaction
   (pure RDKit, no Neo4j)

Two-tier strategy for identify_reaction_type:
- Tier 1: Query Neo4j for exact reaction match via molecule IDs
- Tier 2: Functional group-based Jaccard similarity search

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

# Similarity search parameters
SIMILARITY_THRESHOLD = 0.3
MAX_PER_TYPE = 2

# ---------------------------------------------------------------------------
# Functional group SMARTS patterns (221 patterns from 2get_functionGroup.py)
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
    "alkynol": Chem.MolFromSmarts("[CX2]#C[OX2H]"),
    "alkynolate": Chem.MolFromSmarts("[CX2]#C[O-]"),
    "alkynol_ether": Chem.MolFromSmarts("[CX2]#CO[#6]"),
    "ketone": Chem.MolFromSmarts("[CX3](=O)[#6]"),
    "aldehyde": Chem.MolFromSmarts("[CX3H1](=O)[#6]"),
    "ketene": Chem.MolFromSmarts("C=C=O"),
    "hemiketal": Chem.MolFromSmarts("[CX4]([OX2H])([OD2])[#6]"),
    "hemiacetal": Chem.MolFromSmarts("[CX4H1]([OX2H])([OD2])[#6]"),
    "ketal": Chem.MolFromSmarts("[CX4]([OD2])([OD2])[#6]"),
    "acetal": Chem.MolFromSmarts("[CX4H1]([OD2])([OD2])[#6]"),
    "carboxylic_acid": Chem.MolFromSmarts("[CX3](=O)[OX2H1]"),
    "carboxylate": Chem.MolFromSmarts("[CX3](=O)[O-]"),
    "ester": Chem.MolFromSmarts("[CX3](=O)O[#6]"),
    "organic_anhydride": Chem.MolFromSmarts("[CX3](=O)O[CX3](=O)"),
    "carboxylic_anhydride": Chem.MolFromSmarts("[CX3](=O)O[CX3](=O)"),
    "organic_carbonate": Chem.MolFromSmarts("[CX3](=O)(O[#6])O[#6]"),
    "organic_hydroperoxide": Chem.MolFromSmarts("[OX2H]O[OX2]"),
    "organic_peroxide": Chem.MolFromSmarts("[OX2]O[OX2]"),
    "peroxyacid": Chem.MolFromSmarts("[CX3](=O)OO[OX2H]"),
    "methylenedioxy": Chem.MolFromSmarts("OCOc"),
    "ethylenedioxy": Chem.MolFromSmarts("OCCOc"),
    "epoxy": Chem.MolFromSmarts("C1OC1"),
    "silane": Chem.MolFromSmarts("[SiH4]"),
    "siloxane": Chem.MolFromSmarts("[Si]O[Si]"),
    "silyl_ether": Chem.MolFromSmarts("[Si]O[#6]"),
    "silyl_enol_ether": Chem.MolFromSmarts("[Si]O[C]=C"),
    "silyl_alkynol_ether": Chem.MolFromSmarts("[Si]O[C]#C"),
    "phosphine": Chem.MolFromSmarts("P([#6])([#6])[#6]"),
    "phosphonium": Chem.MolFromSmarts("[P+]"),
    "aminophosphine": Chem.MolFromSmarts("P(N)([#6])[#6]"),
    "phosphine_oxide": Chem.MolFromSmarts("P(=O)([#6])([#6])[#6]"),
    "phosphinic_acid": Chem.MolFromSmarts("P(=O)(O)[#6]"),
    "phosphinate": Chem.MolFromSmarts("P(=O)([O-])[#6]"),
    "phosphonic_acid": Chem.MolFromSmarts("P(=O)(O)(O)[#6]"),
    "phosphonate": Chem.MolFromSmarts("P(=O)(O[#6])([O-])[#6]"),
    "phosphite_ester": Chem.MolFromSmarts("P(O[#6])(O[#6])O[#6]"),
    "phosphinite": Chem.MolFromSmarts("P(O[#6])([#6])[#6]"),
    "phosphonite": Chem.MolFromSmarts("P(O[#6])(O[#6])[#6]"),
    "phosphodiester": Chem.MolFromSmarts("P(=O)(O[#6])O[#6]"),
    "phosphate_mono_ester": Chem.MolFromSmarts("P(=O)(O)(O[#6])"),
    "phosphate_tri_ester": Chem.MolFromSmarts("P(=O)(O[#6])(O[#6])O[#6]"),
    "phosphoramide": Chem.MolFromSmarts("P(=O)(N)(O[#6])O[#6]"),
    "thiophosphate": Chem.MolFromSmarts("P(=S)(O[#6])(O[#6])O[#6]"),
    "phosphonium_ylide": Chem.MolFromSmarts("[P+][C-]"),
    "fluoro": Chem.MolFromSmarts("[F]"),
    "chloro": Chem.MolFromSmarts("[Cl]"),
    "bromo": Chem.MolFromSmarts("[Br]"),
    "iodo": Chem.MolFromSmarts("[I]"),
    "alkyl_halide": Chem.MolFromSmarts("[CX4][F,Cl,Br,I]"),
    "vinyl_halide": Chem.MolFromSmarts("[CX3]=[CX3][F,Cl,Br,I]"),
    "aryl_halide": Chem.MolFromSmarts("[c][F,Cl,Br,I]"),
    "halamine": Chem.MolFromSmarts("N[Cl,Br,I,F]"),
    "sulfenyl_halide": Chem.MolFromSmarts("S[Cl,Br,I,F]"),
    "sulfinyl_halide": Chem.MolFromSmarts("S(=O)[Cl,Br,I,F]"),
    "sulfonyl_halide": Chem.MolFromSmarts("S(=O)(=O)[Cl,Br,I,F]"),
    "halosulfate": Chem.MolFromSmarts("OS(=O)(=O)[Cl,Br,I,F]"),
    "phosphoryl_halide": Chem.MolFromSmarts("P(=O)([Cl,Br,I,F])[Cl,Br,I,F]"),
    "phosphorus_halide": Chem.MolFromSmarts("P([Cl,Br,I,F])([Cl,Br,I,F])[Cl,Br,I,F]"),
    "acyl_halide": Chem.MolFromSmarts("[CX3](=O)[Cl,Br,I,F]"),
    "imidoyl_halide": Chem.MolFromSmarts("[CX3](=[NX2])[Cl,Br,I,F]"),
    "thioacyl_halide": Chem.MolFromSmarts("[CX3](=S)[Cl,Br,I,F]"),
    "organolithium": Chem.MolFromSmarts("[#6][Li]"),
    "organomagnesium": Chem.MolFromSmarts("[#6][Mg]"),
    "organoaluminium": Chem.MolFromSmarts("[#6][Al]"),
    "organozinc": Chem.MolFromSmarts("[#6][Zn]"),
    "organomercury": Chem.MolFromSmarts("[#6][Hg]"),
    "pyrrolic_N": Chem.MolFromSmarts("[nH]"),
    "pyridinic_N": Chem.MolFromSmarts("n"),
    "aromatic_O": Chem.MolFromSmarts("o"),
    "aromatic_S": Chem.MolFromSmarts("s"),
    "primary_amine": Chem.MolFromSmarts("[NX3H2][#6]"),
    "secondary_amine": Chem.MolFromSmarts("[NX3H1]([#6])[#6]"),
    "tertiary_amine": Chem.MolFromSmarts("[NX3]([#6])([#6])[#6]"),
    "ammonium_cation": Chem.MolFromSmarts("[NX4+]"),
    "amine_oxide": Chem.MolFromSmarts("[NX3+][O-]"),
    "enamine": Chem.MolFromSmarts("[NX3][CX3]=[CX3]"),
    "hydroxylamine": Chem.MolFromSmarts("NO"),
    "hemiaminal": Chem.MolFromSmarts("[CX4]([OX2H])([NX3])[#6]"),
    "hemiaminal_ether": Chem.MolFromSmarts("[CX4]([OD2])([NX3])[#6]"),
    "thioaminal": Chem.MolFromSmarts("[CX4]([SX2H])([NX3])[#6]"),
    "thioaminal_ether": Chem.MolFromSmarts("[CX4]([SX2])([NX3])[#6]"),
    "aminal": Chem.MolFromSmarts("[CX4]([NX3])([NX3])[#6]"),
    "primary_ketimine": Chem.MolFromSmarts("[CX3](=[NX2H])[#6]"),
    "secondary_ketimine": Chem.MolFromSmarts("[CX3](=[NX2][#6])[#6]"),
    "primary_aldimine": Chem.MolFromSmarts("[CX3H1](=[NX2H])[#6]"),
    "secondary_aldimine": Chem.MolFromSmarts("[CX3H1](=[NX2][#6])[#6]"),
    "amidine": Chem.MolFromSmarts("N=C(N)[#6]"),
    "guanidine": Chem.MolFromSmarts("N=C(N)N"),
    "ketoxime": Chem.MolFromSmarts("[CX3](=N[OX2H])[#6]"),
    "aldoxime": Chem.MolFromSmarts("[CX3H1](=N[OX2H])[#6]"),
    "hydrazone": Chem.MolFromSmarts("[NX3][NX2]=[CX3]"),
    "amide": Chem.MolFromSmarts("[NX3][CX3](=O)[#6]"),
    "amidate_anion": Chem.MolFromSmarts("[NX3][CX3](=O)[O-]"),
    "imide": Chem.MolFromSmarts("[CX3](=O)N[CX3](=O)"),
    "carbamic_acid": Chem.MolFromSmarts("NC(=O)O"),
    "carbamate_ester": Chem.MolFromSmarts("NC(=O)O[#6]"),
    "carbamate_anion": Chem.MolFromSmarts("[NX3][CX3](=O)[O-]"),
    "azide": Chem.MolFromSmarts("N=[N+]=[N-]"),
    "azo": Chem.MolFromSmarts("N=N"),
    "hydrazine": Chem.MolFromSmarts("NN"),
    "acylhydrazine": Chem.MolFromSmarts("[CX3](=O)NN"),
    "cyanate": Chem.MolFromSmarts("OC#N"),
    "isocyanate": Chem.MolFromSmarts("N=C=O"),
    "nitrile": Chem.MolFromSmarts("C#N"),
    "isonitrile": Chem.MolFromSmarts("N#C"),
    "cyanamide": Chem.MolFromSmarts("N=C=N"),
    "carbodiimide": Chem.MolFromSmarts("N=C=N"),
    "nitrate_ester": Chem.MolFromSmarts("O[N+](=O)[O-]"),
    "nitrite_ester": Chem.MolFromSmarts("ON=O"),
    "nitro": Chem.MolFromSmarts("[NX3](=O)=O"),
    "nitroso": Chem.MolFromSmarts("N=O"),
    "nitrosamine": Chem.MolFromSmarts("N(N)=O"),
    "iminium_cation": Chem.MolFromSmarts("[CX3]=[NX3+]"),
    "nitrone": Chem.MolFromSmarts("[NX3+](=O)[O-]"),
    "nitronic_acid": Chem.MolFromSmarts("[CX3](=N(=O)O)O"),
    "urea": Chem.MolFromSmarts("NC(=O)N"),
    "azoxy": Chem.MolFromSmarts("N(=O)N"),
    "N_oxoammonium": Chem.MolFromSmarts("[NX4+]=O"),
    "hydroxamic_acid": Chem.MolFromSmarts("NC(=O)NO"),
    "hydroxamate": Chem.MolFromSmarts("NC(=O)N[O-]"),
    "azanide": Chem.MolFromSmarts("[N-]"),
    "nitronate": Chem.MolFromSmarts("[O-][N+](=O)[#6]"),
    "mercaptan": Chem.MolFromSmarts("[SX2H]"),
    "thiolate_anion": Chem.MolFromSmarts("[S-][#6]"),
    "organic_sulfide": Chem.MolFromSmarts("[SX2]([#6])[#6]"),
    "thioenol": Chem.MolFromSmarts("C=C[SX2H]"),
    "enedithiol": Chem.MolFromSmarts("C=C([SX2H])[SX2H]"),
    "thioenolate": Chem.MolFromSmarts("C=C[S-]"),
    "thioenol_ether": Chem.MolFromSmarts("C=C[SX2][#6]"),
    "organic_disulfide": Chem.MolFromSmarts("[#16X2]-[#16X2]"),
    "sulfenic_acid": Chem.MolFromSmarts("[#16X2][OX2H]"),
    "sulfenic_ester": Chem.MolFromSmarts("[#16X2][OX2][#6]"),
    "sulfenamide": Chem.MolFromSmarts("[#16X2][NX3]"),
    "sulfoxide": Chem.MolFromSmarts("[#16X3](=O)"),
    "sulfone": Chem.MolFromSmarts("[#16X4](=O)(=O)"),
    "sulfinylamine": Chem.MolFromSmarts("S(=O)N"),
    "sulfinic_acid": Chem.MolFromSmarts("S(=O)[OX2H]"),
    "sulfonic_acid": Chem.MolFromSmarts("S(=O)(=O)[OX2H]"),
    "sulfinate_ester": Chem.MolFromSmarts("S(=O)(O[#6])[#6]"),
    "sulfonate_ester": Chem.MolFromSmarts("S(=O)(=O)O[#6]"),
    "sulfinate_anion": Chem.MolFromSmarts("S(=O)([O-])[#6]"),
    "sulfonate_anion": Chem.MolFromSmarts("S(=O)(=O)[O-]"),
    "thiosulfonate": Chem.MolFromSmarts("S(=O)(=O)SS"),
    "organosulfite": Chem.MolFromSmarts("S(=O)(O[#6])O[#6]"),
    "organosulfate": Chem.MolFromSmarts("S(=O)(=O)(O[#6])O[#6]"),
    "dialkylsulfates": Chem.MolFromSmarts("OS(=O)(=O)O[#6]"),
    "sulfinamide": Chem.MolFromSmarts("S(=O)N[#6]"),
    "sulfonamide": Chem.MolFromSmarts("S(=O)(=O)N"),
    "sulfamic_acid": Chem.MolFromSmarts("NS(=O)(=O)O"),
    "sulfamate": Chem.MolFromSmarts("NS(=O)(=O)O[#6]"),
    "sulfamide": Chem.MolFromSmarts("NS(=O)(=O)N"),
    "thiocyanate": Chem.MolFromSmarts("S-C#N"),
    "isothiocyanate": Chem.MolFromSmarts("N=C=S"),
    "thioketone": Chem.MolFromSmarts("C(=S)[#6]"),
    "thioketene": Chem.MolFromSmarts("C=C=S"),
    "thial": Chem.MolFromSmarts("[CX3H1](=S)[#6]"),
    "thioamide": Chem.MolFromSmarts("NC(=S)[#6]"),
    "thiourea": Chem.MolFromSmarts("NC(=S)N"),
    "hemithioketal": Chem.MolFromSmarts("[CX4]([SX2H])([SX2])[#6]"),
    "hemithioacetal": Chem.MolFromSmarts("[CX4H1]([SX2H])([SX2])[#6]"),
    "dithiohemiketal": Chem.MolFromSmarts("[CX4]([SX2H])([SX2H])[#6]"),
    "dithiohemiacetal": Chem.MolFromSmarts("[CX4H1]([SX2H])([SX2H])[#6]"),
    "monothioketal": Chem.MolFromSmarts("[CX4]([SX2])([OD2])[#6]"),
    "monothioacetal": Chem.MolFromSmarts("[CX4H1]([SX2])([OD2])[#6]"),
    "dithioketal": Chem.MolFromSmarts("[CX4]([SX2])([SX2])[#6]"),
    "dithioacetal": Chem.MolFromSmarts("[CX4H1]([SX2])([SX2])[#6]"),
    "carbothioic_S_acid": Chem.MolFromSmarts("C(=S)S"),
    "carbothioic_O_acid": Chem.MolFromSmarts("C(=S)O"),
    "thiol_form_thiocarboxylate": Chem.MolFromSmarts("C(=O)[S-]"),
    "thione_form_thiocarboxylate": Chem.MolFromSmarts("C(=S)[O-]"),
    "thiolester": Chem.MolFromSmarts("C(=O)S[#6]"),
    "thionoester": Chem.MolFromSmarts("C(=S)O[#6]"),
    "carbodithioic_acid": Chem.MolFromSmarts("C(=S)SS"),
    "carbodithioic_anion": Chem.MolFromSmarts("C(=S)S[S-]"),
    "carbodithioic_ester": Chem.MolFromSmarts("C(=S)S[#6]"),
    "monothiocarbonate": Chem.MolFromSmarts("C(=O)(O)S"),
    "xanthic_acid": Chem.MolFromSmarts("C(=S)(O)S"),
    "xanthate": Chem.MolFromSmarts("C(=S)(O[#6])S[#6]"),
    "xanthate_anion": Chem.MolFromSmarts("C(=S)(O[#6])[S-]"),
    "dithiocarbonate": Chem.MolFromSmarts("C(=S)(S)S"),
    "O_thiocarbamic_acid": Chem.MolFromSmarts("NC(=S)O"),
    "S_thiocarbamic_acid": Chem.MolFromSmarts("NC(=O)S"),
    "O_thiocarbamate": Chem.MolFromSmarts("NC(=S)O[#6]"),
    "S_thiocarbamate": Chem.MolFromSmarts("NC(=O)S[#6]"),
    "O_thiocarbamate_anion": Chem.MolFromSmarts("NC(=S)[O-]"),
    "S_thiocarbamate_anion": Chem.MolFromSmarts("NC(=O)[S-]"),
    "thioimidic_acid": Chem.MolFromSmarts("C(=S)N"),
    "thioimidate_anion": Chem.MolFromSmarts("C(=S)[N-]"),
    "thioimidate": Chem.MolFromSmarts("C(=S)N[#6]"),
    "dithiocarbamic_acid": Chem.MolFromSmarts("NC(=S)S"),
    "dithiocarbamate": Chem.MolFromSmarts("NC(=S)S[#6]"),
    "dithiocarbamate_anion": Chem.MolFromSmarts("NC(=S)[S-]"),
    "sulfonium_ion": Chem.MolFromSmarts("[S+]"),
    "sulfonium_ylide": Chem.MolFromSmarts("[S+][C-]"),
    "sulfoxonium_ylide": Chem.MolFromSmarts("[S+](=O)[C-]"),
}


# ---------------------------------------------------------------------------
# Internal helpers (from reaction_type_rag.py)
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


def _parse_reaction_smiles(reaction_smiles: str) -> Tuple[List[str], List[str]]:
    """
    Parse reaction SMILES into reactants and products.
    Format: "reactant1 + reactant2 + ... -> product1 + product2 + ..."
    """
    if "->" not in reaction_smiles:
        return [], []
    parts = reaction_smiles.split("->")
    if len(parts) != 2:
        return [], []
    reactants = [r.strip() for r in parts[0].strip().split(" + ") if r.strip()]
    products = [p.strip() for p in parts[1].strip().split(" + ") if p.strip()]
    return reactants, products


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


def _jaccard(set_a: Set[str], set_b: Set[str]) -> float:
    """Compute Jaccard similarity between two sets. Returns 0.0 if both empty."""
    if not set_a and not set_b:
        return 0.0
    union = set_a | set_b
    if not union:
        return 0.0
    return len(set_a & set_b) / len(union)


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


def _query_neo4j_exact_match(driver, reaction_smiles: str) -> Optional[str]:
    """
    Query Neo4j for exact reaction match by molecule IDs.
    Returns reaction type name, or None if no match found.
    """
    reactants, products = _parse_reaction_smiles(reaction_smiles)
    if not reactants or not products:
        return None

    reactant_mol_ids = []
    for smiles in reactants:
        mol_id = _query_molecule_id_by_smiles(driver, smiles)
        if mol_id:
            reactant_mol_ids.append(mol_id)

    product_mol_ids = []
    for smiles in products:
        mol_id = _query_molecule_id_by_smiles(driver, smiles)
        if mol_id:
            product_mol_ids.append(mol_id)

    if not reactant_mol_ids and not product_mol_ids:
        return None

    query = """
    MATCH (rxn:Reaction)-[:CLASSIFIED_AS]->(rt:ReactionType)
    WHERE rxn.reactant_id IS NOT NULL AND rxn.product_id IS NOT NULL
    RETURN rxn.reactant_id AS reactant_id,
           rxn.product_id AS product_id,
           rt.name AS reaction_type,
           rxn.reaction_id AS reaction_id
    """

    with driver.session() as session:
        result = session.run(query)
        for record in result:
            db_reactant_id = record["reactant_id"]
            db_product_id = record["product_id"]
            try:
                db_reactant_ids = json.loads(db_reactant_id) if db_reactant_id else []
            except (json.JSONDecodeError, TypeError):
                db_reactant_ids = []

            reactants_match = all(mol_id in db_reactant_ids for mol_id in reactant_mol_ids)
            products_match = any(mol_id == db_product_id for mol_id in product_mol_ids)

            if reactants_match and products_match:
                if len(reactant_mol_ids) > 0 and len(db_reactant_ids) > 0:
                    if len(reactant_mol_ids) <= len(db_reactant_ids):
                        return record["reaction_type"]
    return None


def _query_similar_by_reaction_type_groups(
    driver,
    consumed_groups: Set[str],
    formed_groups: Set[str],
    limit: int = 5
) -> List[Dict]:
    """
    Find similar reactions by matching consumed/formed functional groups.
    Uses Jaccard similarity with type diversity enforcement.
    """
    query = """
    MATCH (rxn:Reaction)-[:CLASSIFIED_AS]->(rt:ReactionType)
    WHERE rxn.consumed_function_group IS NOT NULL
      AND rxn.formed_function_group IS NOT NULL
      AND rt.name <> 'Unknown'
    RETURN rxn.reaction_smiles AS reaction_smiles,
           rt.name AS reaction_type,
           rxn.consumed_function_group AS consumed_fg,
           rxn.formed_function_group AS formed_fg
    """

    with driver.session() as session:
        result = session.run(query)
        candidates = []
        for record in result:
            consumed_fg_str = record["consumed_fg"] or "[]"
            formed_fg_str = record["formed_fg"] or "[]"
            try:
                db_consumed = set(json.loads(consumed_fg_str)) if consumed_fg_str else set()
                db_formed = set(json.loads(formed_fg_str)) if formed_fg_str else set()
            except (json.JSONDecodeError, TypeError):
                continue

            consumed_sim = _jaccard(consumed_groups, db_consumed)
            formed_sim = _jaccard(formed_groups, db_formed)
            score = (consumed_sim + formed_sim) / 2.0

            if score >= SIMILARITY_THRESHOLD:
                rxn_smiles = record["reaction_smiles"] or ""
                clean_smiles = re.sub(r':\d+', '', rxn_smiles)
                clean_smiles = clean_smiles.replace(">>", " -> ")

                candidates.append({
                    "reaction_smiles": clean_smiles,
                    "reaction_type": record["reaction_type"],
                    "similarity_score": round(score, 3),
                    "consumed_sim": round(consumed_sim, 3),
                    "formed_sim": round(formed_sim, 3),
                    "db_consumed": sorted(db_consumed),
                    "db_formed": sorted(db_formed),
                })

        candidates.sort(key=lambda x: x["similarity_score"], reverse=True)

        # Enforce type diversity
        diverse_results = []
        type_counts: Dict[str, int] = {}
        for c in candidates:
            rtype = c["reaction_type"]
            if type_counts.get(rtype, 0) < MAX_PER_TYPE:
                diverse_results.append(c)
                type_counts[rtype] = type_counts.get(rtype, 0) + 1
                if len(diverse_results) >= limit:
                    break

        return diverse_results


# ===================================================================
# Tool functions
# ===================================================================

def identify_reaction_type(reaction_smiles: str) -> Dict:
    """Identify the reaction type of a chemical reaction.

    Uses a two-tier strategy:
    - Tier 1: Query Neo4j for exact reaction match via molecule IDs
    - Tier 2: Functional group-based Jaccard similarity search with
      type diversity (max 2 per type, threshold 0.3)

    Args:
        reaction_smiles: Reaction in "A + B -> C" format

    Returns:
        dict with keys:
            success (bool): Whether identification succeeded
            exact_match (str|None): Reaction type if exact match found
            similar_reactions (list[dict]): Top similar reactions from Tier 2
            fg_analysis (dict): Functional group analysis of the reaction
    """
    # Parse reaction
    reactants, products = _parse_reaction_smiles(reaction_smiles)
    if not reactants or not products:
        return {
            "success": False,
            "exact_match": None,
            "similar_reactions": [],
            "fg_analysis": {},
            "error": f"Could not parse reaction SMILES: {reaction_smiles}",
        }

    # Compute functional group analysis
    reactant_groups = _get_functional_groups_for_molecules(reactants)
    product_groups = _get_functional_groups_for_molecules(products)
    consumed_groups = reactant_groups - product_groups
    formed_groups = product_groups - reactant_groups

    fg_analysis = {
        "reactant_groups": sorted(reactant_groups),
        "product_groups": sorted(product_groups),
        "consumed_groups": sorted(consumed_groups),
        "formed_groups": sorted(formed_groups),
    }

    driver = _get_neo4j_driver()
    try:
        # Tier 1: Try exact match
        exact_match = None
        if driver is not None:
            try:
                exact_match = _query_neo4j_exact_match(driver, reaction_smiles)
            except Exception:
                pass

        if exact_match:
            return {
                "success": True,
                "exact_match": exact_match,
                "similar_reactions": [],
                "fg_analysis": fg_analysis,
            }

        # Tier 2: Similarity search
        similar_reactions = []
        if driver is not None:
            try:
                similar_reactions = _query_similar_by_reaction_type_groups(
                    driver, consumed_groups, formed_groups, limit=5
                )
            except Exception:
                pass

        return {
            "success": True,
            "exact_match": None,
            "similar_reactions": similar_reactions,
            "fg_analysis": fg_analysis,
        }
    except Exception as e:
        return {
            "success": False,
            "exact_match": None,
            "similar_reactions": [],
            "fg_analysis": fg_analysis,
            "error": str(e),
        }
    finally:
        if driver is not None:
            driver.close()


def analyze_fg_transformation(reaction_smiles: str) -> Dict:
    """Analyze functional group changes in a chemical reaction (pure RDKit, no Neo4j).

    Identifies which functional groups are consumed (lost) and formed (gained)
    during the reaction.

    Args:
        reaction_smiles: Reaction in "A + B -> C" format

    Returns:
        dict with keys:
            success (bool): Whether analysis succeeded
            reactant_groups (list[str]): FGs in reactants
            product_groups (list[str]): FGs in products
            consumed_groups (list[str]): FGs consumed (in reactants but not products)
            formed_groups (list[str]): FGs formed (in products but not reactants)
    """
    reactants, products = _parse_reaction_smiles(reaction_smiles)
    if not reactants or not products:
        return {
            "success": False,
            "reactant_groups": [],
            "product_groups": [],
            "consumed_groups": [],
            "formed_groups": [],
            "error": f"Could not parse reaction SMILES: {reaction_smiles}",
        }

    reactant_groups = _get_functional_groups_for_molecules(reactants)
    product_groups = _get_functional_groups_for_molecules(products)
    consumed_groups = reactant_groups - product_groups
    formed_groups = product_groups - reactant_groups

    return {
        "success": True,
        "reactant_groups": sorted(reactant_groups),
        "product_groups": sorted(product_groups),
        "consumed_groups": sorted(consumed_groups),
        "formed_groups": sorted(formed_groups),
    }


# ===================================================================
# Tool Schemas — Qwen2.5 function calling format
# ===================================================================

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "identify_reaction_type",
            "description": (
                "Identify the reaction type (e.g. Substitution, Oxidation, Reduction) "
                "of a chemical reaction given its reaction SMILES. Uses knowledge graph "
                "exact match and functional group similarity search."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "reaction_smiles": {
                        "type": "string",
                        "description": (
                            "Reaction SMILES in 'A + B -> C' format, "
                            "e.g. 'CCO + [O] -> CC=O'"
                        ),
                    }
                },
                "required": ["reaction_smiles"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "analyze_fg_transformation",
            "description": (
                "Analyze the functional group transformation in a chemical reaction. "
                "Returns which functional groups are consumed (lost) and formed (gained). "
                "Pure RDKit computation, no database required."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "reaction_smiles": {
                        "type": "string",
                        "description": (
                            "Reaction SMILES in 'A + B -> C' format, "
                            "e.g. 'CCO + [O] -> CC=O'"
                        ),
                    }
                },
                "required": ["reaction_smiles"],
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
        "identify_reaction_type": identify_reaction_type,
        "analyze_fg_transformation": analyze_fg_transformation,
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

    parser = argparse.ArgumentParser(description="Reaction Type Tool — self-test")
    parser.add_argument("--no-neo4j", action="store_true",
                        help="Skip Neo4j (test RDKit-only paths)")
    args = parser.parse_args()

    if args.no_neo4j:
        NEO4J_AVAILABLE = False

    print("=" * 60)
    print("Reaction Type Tool — Self-test")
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

    # Test 1: identify_reaction_type — substitution example
    print("\n--- Test 1: identify_reaction_type (substitution) ---")
    rxn = "CN1CCNCC1 + Nc1nc(Cl)cc(C2CCCC2)n1 -> CN1CCN(c2cc(C3CCCC3)nc(N)n2)CC1"
    r = identify_reaction_type(rxn)
    _test("Identify reaction type", r)
    if r["success"]:
        assert "fg_analysis" in r, "Missing fg_analysis"
        assert isinstance(r["fg_analysis"]["consumed_groups"], list)

    # Test 2: analyze_fg_transformation
    print("\n--- Test 2: analyze_fg_transformation ---")
    r = analyze_fg_transformation(rxn)
    _test("Analyze FG transformation", r)
    if r["success"]:
        assert isinstance(r["consumed_groups"], list)
        assert isinstance(r["formed_groups"], list)
        print(f"  Consumed: {r['consumed_groups']}")
        print(f"  Formed: {r['formed_groups']}")

    # Test 3: Invalid reaction SMILES
    print("\n--- Test 3: Invalid reaction SMILES ---")
    r = identify_reaction_type("NOT_A_REACTION")
    _test("Invalid reaction fails gracefully", r, expect_success=False)

    # Test 4: analyze_fg_transformation — invalid
    print("\n--- Test 4: analyze_fg_transformation invalid ---")
    r = analyze_fg_transformation("INVALID")
    _test("Invalid analyze fails gracefully", r, expect_success=False)

    # Test 5: dispatch_tool_call routing
    print("\n--- Test 5: dispatch_tool_call ---")
    r = dispatch_tool_call("identify_reaction_type", {"reaction_smiles": rxn})
    _test("Dispatch identify_reaction_type", r)

    r = dispatch_tool_call("analyze_fg_transformation", {"reaction_smiles": rxn})
    _test("Dispatch analyze_fg_transformation", r)

    r = dispatch_tool_call("nonexistent_tool", {})
    assert r.get("success") is False
    print(f"\n  Unknown tool: {json.dumps(r, indent=2)}")

    # Test 6: TOOL_SCHEMAS format check
    print("\n--- Test 6: TOOL_SCHEMAS format ---")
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
