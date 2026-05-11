"""
RAG method for reaction type identification questions.

This script implements a two-tier search strategy:
1. Exact Match: Query Neo4j for reactions with matching reaction SMILES,
   return the reaction type via CLASSIFIED_AS relationship
2. Fallback: Extract functional groups from reactants/products using RDKit,
   search for similar reactions in the database based on functional group
   transformations (formed/consumed groups), return top 5 similar reactions
   with their reaction SMILES and reaction types as RAG context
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


def find_functional_groups(mol: rdchem.Mol) -> Set[str]:
    """
    Find all functional groups in a molecule using SMARTS pattern matching.
    Returns a set of functional group names.
    """
    functional_groups = set()
    for name, pattern in FG_SMARTS.items():
        if pattern is None:
            continue
        if mol.HasSubstructMatch(pattern):
            functional_groups.add(name)
    return functional_groups


def extract_reaction_smiles_from_question(question: str) -> Optional[str]:
    """
    Extract reaction SMILES from question text.
    Question format: "What is the reaction type of this reaction: <SMILES> -> <SMILES>?"
    """
    match = re.search(r"reaction:\s*(.+?)\?$", question)
    if match:
        return match.group(1).strip()
    return None


def parse_reaction_smiles(reaction_smiles: str) -> Tuple[List[str], List[str]]:
    """
    Parse reaction SMILES into reactants and products.
    Format: "reactant1 + reactant2 + ... -> product1 + product2 + ..."

    Returns:
        Tuple of (reactant_smiles_list, product_smiles_list)
    """
    if "->" not in reaction_smiles:
        return [], []

    parts = reaction_smiles.split("->")
    if len(parts) != 2:
        return [], []

    reactants_str = parts[0].strip()
    products_str = parts[1].strip()

    # Split by " + " to get individual molecules
    reactants = [r.strip() for r in reactants_str.split(" + ") if r.strip()]
    products = [p.strip() for p in products_str.split(" + ") if p.strip()]

    return reactants, products


def get_functional_groups_for_molecules(smiles_list: List[str]) -> Set[str]:
    """
    Get combined functional groups for a list of molecules.
    """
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
    """
    Canonicalize a SMILES string using RDKit.
    """
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol:
            return Chem.MolToSmiles(mol)
    except Exception:
        pass
    return None


def query_molecule_id_by_smiles(driver, smiles: str) -> Optional[str]:
    """
    Query Neo4j for a Molecule node by canonical SMILES and return its molecule_id.
    """
    # First canonicalize the input SMILES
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


def query_neo4j_exact_match(driver, reaction_smiles: str) -> Optional[str]:
    """
    Query Neo4j for exact reaction match by finding molecules first,
    then matching Reaction nodes by reactant_id and product_id.

    Strategy:
    1. Parse reaction SMILES into reactants and products
    2. Canonicalize each SMILES and find corresponding molecule_id in database
    3. Search for Reaction nodes where reactant_id contains all reactant molecule_ids
       and product_id matches the product molecule_id
    4. Return the reaction type via CLASSIFIED_AS relationship

    Returns:
        Reaction type name, or None if no match found
    """
    reactants, products = parse_reaction_smiles(reaction_smiles)
    if not reactants or not products:
        return None

    # Find molecule IDs for all reactants
    reactant_mol_ids = []
    for smiles in reactants:
        mol_id = query_molecule_id_by_smiles(driver, smiles)
        if mol_id:
            reactant_mol_ids.append(mol_id)

    # Find molecule IDs for all products
    product_mol_ids = []
    for smiles in products:
        mol_id = query_molecule_id_by_smiles(driver, smiles)
        if mol_id:
            product_mol_ids.append(mol_id)

    # If we couldn't find any molecules, no exact match possible
    if not reactant_mol_ids and not product_mol_ids:
        return None

    # Query for reactions matching these molecule IDs
    # reactant_id is stored as JSON string like '["mol-xxx", "mol-yyy"]'
    # product_id is stored as a single molecule_id string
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

            # Parse the reactant_id JSON string
            try:
                import json
                db_reactant_ids = json.loads(db_reactant_id) if db_reactant_id else []
            except (json.JSONDecodeError, TypeError):
                db_reactant_ids = []

            # Check if all our reactant molecule IDs are in the database reactant list
            # and if our product molecule ID matches
            reactants_match = all(mol_id in db_reactant_ids for mol_id in reactant_mol_ids)
            products_match = any(mol_id == db_product_id for mol_id in product_mol_ids)

            # For a stricter match, also check counts
            if reactants_match and products_match:
                # Additional check: similar number of reactants
                if len(reactant_mol_ids) > 0 and len(db_reactant_ids) > 0:
                    if len(reactant_mol_ids) <= len(db_reactant_ids):
                        return record["reaction_type"]

        return None


def query_similar_reactions_by_functional_groups(
    driver,
    consumed_groups: Set[str],
    formed_groups: Set[str],
    limit: int = 5
) -> List[Dict]:
    """
    Query Neo4j for reactions with similar functional group transformations.

    Args:
        driver: Neo4j driver instance
        consumed_groups: Functional groups consumed (in reactants but not products)
        formed_groups: Functional groups formed (in products but not reactants)
        limit: Maximum number of similar reactions to return

    Returns:
        List of dicts with reaction_smiles and reaction_type
    """
    if not consumed_groups and not formed_groups:
        return []

    # Build query to find reactions with overlapping functional group transformations
    # We look for reactions where:
    # - consumed_function_group overlaps with our consumed_groups
    # - formed_function_group overlaps with our formed_groups

    consumed_list = list(consumed_groups)
    formed_list = list(formed_groups)

    query = """
    MATCH (rxn:Reaction)-[:CLASSIFIED_AS]->(rt:ReactionType)
    WHERE rxn.reaction_smiles IS NOT NULL AND rxn.reaction_smiles <> ''
    WITH rxn, rt
    OPTIONAL MATCH (fg_consumed:FunctionalGroup)-[:PARTICIPATES_IN]->(:ReactionTypeId)<-[:BELONGS_TO]-(rt)
    WHERE fg_consumed.name IN $consumed_groups
    WITH rxn, rt, COUNT(DISTINCT fg_consumed) AS consumed_match
    OPTIONAL MATCH (fg_formed:FunctionalGroup)-[:PARTICIPATES_IN]->(:ReactionTypeId)<-[:BELONGS_TO]-(rt)
    WHERE fg_formed.name IN $formed_groups
    WITH rxn, rt, consumed_match, COUNT(DISTINCT fg_formed) AS formed_match
    WHERE consumed_match > 0 OR formed_match > 0
    RETURN DISTINCT rxn.reaction_smiles AS reaction_smiles,
           rt.name AS reaction_type,
           consumed_match + formed_match AS similarity_score
    ORDER BY similarity_score DESC
    LIMIT $limit
    """

    with driver.session() as session:
        result = session.run(
            query,
            consumed_groups=consumed_list,
            formed_groups=formed_list,
            limit=limit
        )

        similar_reactions = []
        for record in result:
            similar_reactions.append({
                "reaction_smiles": record["reaction_smiles"],
                "reaction_type": record["reaction_type"],
                "similarity_score": record["similarity_score"]
            })

        return similar_reactions


def _jaccard(set_a: Set[str], set_b: Set[str]) -> float:
    """Compute Jaccard similarity between two sets. Returns 0.0 if both empty."""
    if not set_a and not set_b:
        return 0.0
    union = set_a | set_b
    if not union:
        return 0.0
    return len(set_a & set_b) / len(union)


# Minimum Jaccard similarity threshold; below this, results are discarded
SIMILARITY_THRESHOLD = 0.3
# Maximum number of results per reaction type for diversity
MAX_PER_TYPE = 2


def query_similar_by_reaction_type_groups(
    driver,
    consumed_groups: Set[str],
    formed_groups: Set[str],
    limit: int = 5
) -> List[Dict]:
    """
    Find similar reactions by matching consumed_function_group and formed_function_group.

    Improvements over the original version:
    - Uses Jaccard similarity instead of raw intersection count
    - Filters out results below SIMILARITY_THRESHOLD
    - Enforces type diversity (max MAX_PER_TYPE results per reaction type)
    """
    import json

    # Query reactions with their functional group properties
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

            # Parse JSON lists
            try:
                db_consumed = set(json.loads(consumed_fg_str)) if consumed_fg_str else set()
                db_formed = set(json.loads(formed_fg_str)) if formed_fg_str else set()
            except (json.JSONDecodeError, TypeError):
                continue

            # Calculate Jaccard similarity for consumed and formed groups separately
            consumed_sim = _jaccard(consumed_groups, db_consumed)
            formed_sim = _jaccard(formed_groups, db_formed)
            # Combined score: average of the two Jaccard similarities
            score = (consumed_sim + formed_sim) / 2.0

            if score >= SIMILARITY_THRESHOLD:
                # Clean up reaction SMILES for display (remove atom mapping)
                rxn_smiles = record["reaction_smiles"] or ""
                clean_smiles = re.sub(r':\d+', '', rxn_smiles)
                clean_smiles = clean_smiles.replace(">>", " -> ")

                candidates.append({
                    "reaction_smiles": clean_smiles,
                    "reaction_type": record["reaction_type"],
                    "similarity_score": round(score, 3),
                    "consumed_sim": round(consumed_sim, 3),
                    "formed_sim": round(formed_sim, 3),
                    "db_consumed": list(db_consumed),
                    "db_formed": list(db_formed)
                })

        # Sort by score descending
        candidates.sort(key=lambda x: x["similarity_score"], reverse=True)

        # Enforce type diversity: max MAX_PER_TYPE per reaction type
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


def get_reaction_type_rag(question: str, use_neo4j: bool = True) -> str:
    """
    Get RAG content for a reaction type identification question.

    Args:
        question: Question string, e.g., "What is the reaction type of this reaction: A + B -> C?"
        use_neo4j: Whether to use Neo4j knowledge graph (default: True)

    Returns:
        RAG content string for the LLM to use
    """
    # Initialize Neo4j driver if needed
    driver = None
    if use_neo4j and NEO4J_AVAILABLE:
        try:
            driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
            driver.verify_connectivity()
        except Exception as e:
            print(f"Could not connect to Neo4j: {e}")
            driver = None

    try:
        # Extract reaction SMILES from question
        reaction_smiles = extract_reaction_smiles_from_question(question)
        if not reaction_smiles:
            return "Error: Could not extract reaction SMILES from question."

        # Tier 1: Try exact match in Neo4j
        if driver is not None:
            try:
                reaction_type = query_neo4j_exact_match(driver, reaction_smiles)
                if reaction_type:
                    return f"[Exact Match Found]\nThe reaction type is: {reaction_type}"
            except Exception as e:
                print(f"Exact match query failed: {e}")

        # Tier 2: Functional group-based similarity search
        reactants, products = parse_reaction_smiles(reaction_smiles)
        if not reactants or not products:
            return "Error: Could not parse reaction SMILES."

        # Get functional groups
        reactant_groups = get_functional_groups_for_molecules(reactants)
        product_groups = get_functional_groups_for_molecules(products)

        # Determine consumed and formed groups
        consumed_groups = reactant_groups - product_groups
        formed_groups = product_groups - reactant_groups

        # Build context about the functional group transformation
        rag_parts = []
        rag_parts.append("[Functional Group Analysis]")
        rag_parts.append(f"Reactant functional groups: {', '.join(sorted(reactant_groups)) if reactant_groups else 'none'}")
        rag_parts.append(f"Product functional groups: {', '.join(sorted(product_groups)) if product_groups else 'none'}")
        rag_parts.append(f"Consumed (lost) groups: {', '.join(sorted(consumed_groups)) if consumed_groups else 'none'}")
        rag_parts.append(f"Formed (gained) groups: {', '.join(sorted(formed_groups)) if formed_groups else 'none'}")

        # Search for similar reactions in database
        if driver is not None:
            try:
                similar_reactions = query_similar_by_reaction_type_groups(
                    driver, consumed_groups, formed_groups, limit=5
                )

                if similar_reactions:
                    rag_parts.append("\n[Similar Reactions from Knowledge Graph]")
                    for i, rxn in enumerate(similar_reactions, 1):
                        rag_parts.append(f"{i}. Reaction: {rxn['reaction_smiles']}")
                        rag_parts.append(f"   Type: {rxn['reaction_type']}")
                        rag_parts.append(f"   Similarity: {rxn['similarity_score']:.3f} (consumed={rxn['consumed_sim']:.3f}, formed={rxn['formed_sim']:.3f})")
                        rag_parts.append(f"   Consumed groups: {', '.join(rxn['db_consumed']) if rxn['db_consumed'] else 'none'}")
                        rag_parts.append(f"   Formed groups: {', '.join(rxn['db_formed']) if rxn['db_formed'] else 'none'}")
                else:
                    rag_parts.append("\n[No confident matches found in knowledge graph (similarity below threshold)]")
                    rag_parts.append("Please rely on the functional group analysis above and your own chemical knowledge.")
            except Exception as e:
                rag_parts.append(f"\n[Error searching knowledge graph: {e}]")
        else:
            rag_parts.append("\n[Knowledge graph not available - using functional group analysis only]")

        return "\n".join(rag_parts)

    finally:
        if driver is not None:
            driver.close()


def main():
    """Main function for testing."""
    import argparse

    parser = argparse.ArgumentParser(description="RAG method for reaction type identification")
    parser.add_argument("--question", type=str, help="Single question to answer (for testing)")
    parser.add_argument("--no-neo4j", action="store_true", help="Skip Neo4j and use only RDKit")

    args = parser.parse_args()

    if args.question:
        print(f"Question: {args.question}\n")
        rag_content = get_reaction_type_rag(args.question, use_neo4j=not args.no_neo4j)
        print("RAG Content:")
        print(rag_content)
    else:
        # Test with a sample question
        test_question = "What is the reaction type of this reaction: CN1CCNCC1 + Nc1nc(Cl)cc(C2CCCC2)n1 -> CN1CCN(c2cc(C3CCCC3)nc(N)n2)CC1?"
        print(f"Test Question: {test_question}\n")
        rag_content = get_reaction_type_rag(test_question)
        print("RAG Content:")
        print(rag_content)


if __name__ == "__main__":
    main()
