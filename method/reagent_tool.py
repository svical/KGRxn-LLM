"""
Reagent Prediction — Tool functions for LLM agent tool-use.

Provides one tool function:
1. predict_reagent: Predict reagents/solvents (unchanged agents) for a reaction
   given reactants and product (Tier 1 exact match + Tier 2 similarity search)

Two-tier strategy for predict_reagent:
- Tier 1: Query Neo4j for exact match by reactant + product molecule IDs,
  return unchanged_agents SMILES
- Tier 2: Functional group-based Jaccard similarity search on consumed/formed
  groups, return agents from similar reactions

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
# Internal helpers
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


def _query_smiles_by_molecule_id(driver, molecule_id: str) -> Optional[str]:
    """Query Neo4j for a molecule's SMILES by its molecule_id.

    Checks both Molecule and Solvent labels since unchanged agents
    may be stored under either label.
    """
    query = """
    OPTIONAL MATCH (m:Molecule {molecule_id: $mid})
    OPTIONAL MATCH (s:Solvent {molecule_id: $mid})
    RETURN COALESCE(m.smiles_canonical, s.smiles_canonical) AS smiles
    """
    with driver.session() as session:
        result = session.run(query, mid=molecule_id)
        record = result.single()
        if record and record["smiles"]:
            return record["smiles"]
    return None


def _query_exact_match(
    driver,
    reactant_mol_ids: List[str],
    product_mol_id: str,
) -> Optional[List[str]]:
    """Query Neo4j for exact match by reactant_id + product_id.

    Returns list of unchanged agent SMILES if found, None otherwise.
    """
    query = """
    MATCH (rxn:Reaction)
    WHERE rxn.reactant_id IS NOT NULL
      AND rxn.product_id IS NOT NULL
      AND rxn.unchanged_agents IS NOT NULL
    RETURN rxn.reactant_id AS reactant_id,
           rxn.product_id AS product_id,
           rxn.unchanged_agents AS unchanged_agents
    """

    with driver.session() as session:
        result = session.run(query)
        for record in result:
            db_reactant_id = record["reactant_id"]
            db_product_id = record["product_id"]
            try:
                db_reactant_ids = json.loads(db_reactant_id) if db_reactant_id else []
            except (json.JSONDecodeError, TypeError):
                continue

            reactants_match = all(
                mol_id in db_reactant_ids for mol_id in reactant_mol_ids
            )
            product_match = db_product_id == product_mol_id

            if reactants_match and product_match:
                if len(reactant_mol_ids) > 0 and len(db_reactant_ids) > 0:
                    if len(reactant_mol_ids) <= len(db_reactant_ids):
                        # Parse unchanged_agents
                        ua_str = record["unchanged_agents"]
                        try:
                            agent_ids = json.loads(ua_str) if ua_str else []
                        except (json.JSONDecodeError, TypeError):
                            agent_ids = []
                        # Resolve agent mol IDs to SMILES
                        agent_smiles = []
                        for aid in agent_ids:
                            smi = _query_smiles_by_molecule_id(driver, aid)
                            if smi:
                                agent_smiles.append(smi)
                        return agent_smiles
    return None


def _query_similar_reactions_with_agents(
    driver,
    consumed_groups: Set[str],
    formed_groups: Set[str],
    limit: int = 5,
) -> List[Dict]:
    """Find similar reactions by consumed/formed FG Jaccard similarity.

    Returns similar reactions with their unchanged agent SMILES.
    Uses type diversity enforcement (max 2 per type, threshold 0.3).
    """
    query = """
    MATCH (rxn:Reaction)-[:CLASSIFIED_AS]->(rt:ReactionType)
    WHERE rxn.consumed_function_group IS NOT NULL
      AND rxn.formed_function_group IS NOT NULL
      AND rxn.unchanged_agents IS NOT NULL
      AND rt.name <> 'Unknown'
    RETURN rxn.reaction_smiles AS reaction_smiles,
           rt.name AS reaction_type,
           rxn.consumed_function_group AS consumed_fg,
           rxn.formed_function_group AS formed_fg,
           rxn.unchanged_agents AS unchanged_agents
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

                # Parse unchanged_agents
                ua_str = record["unchanged_agents"] or "[]"
                try:
                    agent_ids = json.loads(ua_str) if ua_str else []
                except (json.JSONDecodeError, TypeError):
                    agent_ids = []

                # Resolve agent SMILES (deferred to after filtering)
                candidates.append({
                    "reaction_smiles": clean_smiles,
                    "reaction_type": record["reaction_type"],
                    "similarity_score": round(score, 3),
                    "consumed_groups": sorted(db_consumed),
                    "formed_groups": sorted(db_formed),
                    "_agent_ids": agent_ids,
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

        # Resolve agent SMILES for selected candidates only
        for entry in diverse_results:
            agent_smiles = []
            for aid in entry.pop("_agent_ids"):
                smi = _query_smiles_by_molecule_id(driver, aid)
                if smi:
                    agent_smiles.append(smi)
            entry["agent_smiles"] = agent_smiles

        return diverse_results


# ===================================================================
# Tool functions
# ===================================================================

def predict_reagent(reactants: List[str], product: str) -> Dict:
    """Predict reagents/solvents (unchanged agents) for a chemical reaction.

    Uses a two-tier strategy:
    - Tier 1: Query Neo4j for exact match by reactant + product molecule IDs,
      return unchanged_agents SMILES
    - Tier 2: Functional group-based Jaccard similarity search on consumed/formed
      groups, return agents from similar reactions

    Args:
        reactants: List of reactant SMILES strings (e.g. ['CCO', 'CC(=O)O'])
        product: Product SMILES string (e.g. 'CCOC(C)=O')

    Returns:
        dict with keys:
            success (bool): Whether prediction succeeded
            exact_match (list[str]|None): Agent SMILES list if exact match found
            similar_reactions (list[dict]): Top similar reactions from Tier 2
            fg_analysis (dict): Functional group analysis of the reaction
    """
    if not reactants:
        return {
            "success": False,
            "exact_match": None,
            "similar_reactions": [],
            "fg_analysis": {},
            "error": "No reactants provided",
        }
    if not product:
        return {
            "success": False,
            "exact_match": None,
            "similar_reactions": [],
            "fg_analysis": {},
            "error": "No product provided",
        }

    # Compute functional group analysis
    reactant_groups = _get_functional_groups_for_molecules(reactants)
    product_groups = _get_functional_groups_for_molecules([product])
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
        if driver is not None:
            reactant_mol_ids = []
            for smiles in reactants:
                mol_id = _query_molecule_id_by_smiles(driver, smiles)
                if mol_id:
                    reactant_mol_ids.append(mol_id)

            product_mol_id = _query_molecule_id_by_smiles(driver, product)

            if reactant_mol_ids and product_mol_id:
                try:
                    exact = _query_exact_match(
                        driver, reactant_mol_ids, product_mol_id
                    )
                    if exact is not None:
                        return {
                            "success": True,
                            "exact_match": exact,
                            "similar_reactions": [],
                            "fg_analysis": fg_analysis,
                        }
                except Exception:
                    pass

        # Tier 2: Similarity search
        similar_reactions = []
        if driver is not None:
            try:
                similar_reactions = _query_similar_reactions_with_agents(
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


# ===================================================================
# Tool Schemas — Qwen2.5 function calling format
# ===================================================================

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "predict_reagent",
            "description": (
                "Predict the reagents or solvents (unchanged agents) needed for a "
                "chemical reaction given reactant and product SMILES. Uses knowledge "
                "graph exact match and functional group similarity search."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "reactants": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": (
                            "List of reactant SMILES strings, "
                            "e.g. ['CCO', 'CC(=O)O']"
                        ),
                    },
                    "product": {
                        "type": "string",
                        "description": (
                            "Product SMILES string, e.g. 'CCOC(C)=O'"
                        ),
                    },
                },
                "required": ["reactants", "product"],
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
        "predict_reagent": predict_reagent,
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

    parser = argparse.ArgumentParser(description="Reagent Tool — self-test")
    parser.add_argument("--no-neo4j", action="store_true",
                        help="Skip Neo4j (test RDKit-only paths)")
    args = parser.parse_args()

    if args.no_neo4j:
        NEO4J_AVAILABLE = False

    print("=" * 60)
    print("Reagent Tool — Self-test")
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

    # Test 1: predict_reagent — esterification example
    print("\n--- Test 1: predict_reagent (esterification) ---")
    r = predict_reagent(
        reactants=["CCO", "CC(=O)O"],
        product="CCOC(C)=O",
    )
    _test("Predict reagent for esterification", r)
    if r["success"]:
        assert "fg_analysis" in r, "Missing fg_analysis"
        assert isinstance(r["fg_analysis"]["consumed_groups"], list)
        assert isinstance(r["fg_analysis"]["formed_groups"], list)
        print(f"  Consumed: {r['fg_analysis']['consumed_groups']}")
        print(f"  Formed: {r['fg_analysis']['formed_groups']}")
        # Without Neo4j, exact_match should be None
        if args.no_neo4j:
            assert r["exact_match"] is None
            assert r["similar_reactions"] == []

    # Test 2: predict_reagent — substitution example
    print("\n--- Test 2: predict_reagent (substitution) ---")
    r = predict_reagent(
        reactants=["CN1CCNCC1", "Nc1nc(Cl)cc(C2CCCC2)n1"],
        product="CN1CCN(c2cc(C3CCCC3)nc(N)n2)CC1",
    )
    _test("Predict reagent for substitution", r)
    if r["success"]:
        assert "fg_analysis" in r
        print(f"  Reactant groups: {r['fg_analysis']['reactant_groups']}")
        print(f"  Product groups: {r['fg_analysis']['product_groups']}")

    # Test 3: Empty reactants
    print("\n--- Test 3: Empty reactants ---")
    r = predict_reagent(reactants=[], product="CCOC(C)=O")
    _test("Empty reactants fails gracefully", r, expect_success=False)

    # Test 4: Empty product
    print("\n--- Test 4: Empty product ---")
    r = predict_reagent(reactants=["CCO"], product="")
    _test("Empty product fails gracefully", r, expect_success=False)

    # Test 5: dispatch_tool_call routing
    print("\n--- Test 5: dispatch_tool_call ---")
    r = dispatch_tool_call("predict_reagent", {
        "reactants": ["CCO", "CC(=O)O"],
        "product": "CCOC(C)=O",
    })
    _test("Dispatch predict_reagent", r)

    r = dispatch_tool_call("nonexistent_tool", {})
    assert r.get("success") is False
    print(f"\n  Unknown tool: {json.dumps(r, indent=2)}")

    # Test 6: TOOL_SCHEMAS format check
    print("\n--- Test 6: TOOL_SCHEMAS format ---")
    assert isinstance(TOOL_SCHEMAS, list)
    assert len(TOOL_SCHEMAS) == 1
    for schema in TOOL_SCHEMAS:
        assert schema["type"] == "function"
        assert "name" in schema["function"]
        assert "parameters" in schema["function"]
        assert "required" in schema["function"]["parameters"]
    print("[PASS] TOOL_SCHEMAS has 1 valid entry")
    passed += 1

    print("\n" + "=" * 60)
    print(f"Results: {passed} passed, {failed} failed")
    print("=" * 60)
