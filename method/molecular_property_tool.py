"""
Molecular Property Prediction — Tool functions for LLM agent tool-use.

Provides two tool functions:
1. query_molecular_property: Look up a molecule's property value from the KG
2. predict_property_change: Predict how a functional group modification affects
   a molecular property, using KG data and similar molecule retrieval

Two-tier strategy:
- Tier 1: Query Neo4j for exact SMILES match → return stored property value
- Tier 2: Extract functional groups via RDKit, find similar molecules in KG
  that share the most functional groups, return their property values as reference

Also exports TOOL_SCHEMAS (Qwen2.5 function calling format) and dispatch_tool_call().
"""

import hashlib
from typing import Dict, List, Optional, Set, Tuple

try:
    from neo4j import GraphDatabase
    NEO4J_AVAILABLE = True
except ImportError:
    NEO4J_AVAILABLE = False

from rdkit import Chem

# ---------------------------------------------------------------------------
# Neo4j connection settings
# ---------------------------------------------------------------------------
# Neo4j connection details — see <project>/.env (loaded by _neo4j_config.py)
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent))
from _neo4j_config import NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD, NEO4J_DATABASE  # noqa: E402,F401

SIMILARITY_THRESHOLD = 0.3
MAX_SIMILAR = 5

# ---------------------------------------------------------------------------
# Functional group SMARTS patterns (same 221 patterns as functional_group_tool)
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
    "lactone": Chem.MolFromSmarts("[#6]1[#6]OC(=O)[#6]1"),
    "epoxide": Chem.MolFromSmarts("C1OC1"),
    "glycol": Chem.MolFromSmarts("[CX4]([OX2H])[CX4]([OX2H])"),
    "1_2_diol": Chem.MolFromSmarts("[CX4]([OX2H])[CX4]([OX2H])"),
    "1_3_diol": Chem.MolFromSmarts("[CX4]([OX2H])[CX4][CX4]([OX2H])"),
    "acetal_cyclic": Chem.MolFromSmarts("[CX4H1]1([OD2][#6][#6][OD2]1)"),
    "ketal_cyclic": Chem.MolFromSmarts("[CX4]1([#6])([OD2][#6][#6][OD2]1)"),
    "orthoester": Chem.MolFromSmarts("[CX4](O)(O)O"),
    "peroxo_acid": Chem.MolFromSmarts("[CX3](=O)OO"),
    "primary_amine": Chem.MolFromSmarts("[NX3H2][#6]"),
    "secondary_amine": Chem.MolFromSmarts("[NX3H1]([#6])[#6]"),
    "tertiary_amine": Chem.MolFromSmarts("[NX3]([#6])([#6])[#6]"),
    "quaternary_ammonium": Chem.MolFromSmarts("[NX4]([#6])([#6])([#6])[#6]"),
    "ammonium": Chem.MolFromSmarts("[NH4+]"),
    "alkylammonium": Chem.MolFromSmarts("[NX4H3+]"),
    "dialkylammonium": Chem.MolFromSmarts("[NX4H2+]"),
    "trialkylammonium": Chem.MolFromSmarts("[NX4H1+]"),
    "tetraalkylammonium": Chem.MolFromSmarts("[NX4+]([#6])([#6])([#6])[#6]"),
    "nitrile": Chem.MolFromSmarts("C#N"),
    "isonitrile": Chem.MolFromSmarts("[NX2]#[CX2]"),
    "nitro": Chem.MolFromSmarts("[NX3](=O)=O"),
    "nitroso": Chem.MolFromSmarts("[NX2]=O"),
    "N_oxide": Chem.MolFromSmarts("[NX3+]([#6])([#6])[O-]"),
    "hydroxylamine": Chem.MolFromSmarts("N[OX2H]"),
    "hydroxamic_acid": Chem.MolFromSmarts("[CX3](=O)N[OX2H]"),
    "amide": Chem.MolFromSmarts("[NX3][CX3](=O)[#6]"),
    "lactam": Chem.MolFromSmarts("[NX3]1[#6][#6]C(=O)1"),
    "urea": Chem.MolFromSmarts("NC(=O)N"),
    "hydrazine": Chem.MolFromSmarts("[NX3H2][NX3H2]"),
    "hydrazone": Chem.MolFromSmarts("C=N[NX3H2]"),
    "semicarbazone": Chem.MolFromSmarts("C=NNC(=O)N"),
    "carbamate": Chem.MolFromSmarts("NC(=O)O[#6]"),
    "imine": Chem.MolFromSmarts("C=N[#6]"),
    "oxime": Chem.MolFromSmarts("C=N[OX2H]"),
    "oxime_ether": Chem.MolFromSmarts("C=NO[#6]"),
    "aminal": Chem.MolFromSmarts("[CX4]([NX3])([NX3])"),
    "hemiaminal": Chem.MolFromSmarts("[CX4]([NX3])([OX2H])"),
    "azo": Chem.MolFromSmarts("[#6]N=N[#6]"),
    "azoxy": Chem.MolFromSmarts("[#6][NX2]=[NX3+]([#6])[O-]"),
    "diazo": Chem.MolFromSmarts("[#6]=[NX2+]=[NX1-]"),
    "diazonium": Chem.MolFromSmarts("[#6][NX2+]#N"),
    "diazene": Chem.MolFromSmarts("N=N"),
    "azide": Chem.MolFromSmarts("N=[N+]=[N-]"),
    "triazene": Chem.MolFromSmarts("[#6]N=NN"),
    "nitrate_ester": Chem.MolFromSmarts("[#6]O[NX3](=O)=O"),
    "isocyanate": Chem.MolFromSmarts("N=C=O"),
    "isothiocyanate": Chem.MolFromSmarts("N=C=S"),
    "cyanate": Chem.MolFromSmarts("[#6]OC#N"),
    "thiocyanate": Chem.MolFromSmarts("[#6]SC#N"),
    "carbodiimide": Chem.MolFromSmarts("N=C=N"),
    "guanidine": Chem.MolFromSmarts("NC(=N)N"),
    "amidine": Chem.MolFromSmarts("C(=N)N"),
    "N_nitrosamine": Chem.MolFromSmarts("[NX3]N=O"),
    "nitrite_ester": Chem.MolFromSmarts("[#6]ON=O"),
    "nitramine": Chem.MolFromSmarts("[NX3][NX3](=O)=O"),
    "nitrimine": Chem.MolFromSmarts("C=N[NX3](=O)=O"),
    "hydroxamic_ester": Chem.MolFromSmarts("[CX3](=O)NO[#6]"),
    "imide": Chem.MolFromSmarts("[CX3](=O)[NX3][CX3](=O)"),
    "enamide": Chem.MolFromSmarts("[CX3](=C)[NX3][CX3](=O)"),
    "ynamide": Chem.MolFromSmarts("[CX2]#C[NX3][CX3](=O)"),
    "enamine": Chem.MolFromSmarts("[CX3](=C)[NX3]"),
    "ynamino": Chem.MolFromSmarts("[CX2]#C[NX3]"),
    "sulfonamide": Chem.MolFromSmarts("S(=O)(=O)N"),
    "sulfonic_acid": Chem.MolFromSmarts("S(=O)(=O)[OX2H]"),
    "sulfonate": Chem.MolFromSmarts("S(=O)(=O)[O-]"),
    "sulfonate_ester": Chem.MolFromSmarts("S(=O)(=O)O[#6]"),
    "sulfone": Chem.MolFromSmarts("[SX4](=O)(=O)([#6])[#6]"),
    "sulfoxide": Chem.MolFromSmarts("[SX3](=O)([#6])[#6]"),
    "thiol": Chem.MolFromSmarts("[SX2H]"),
    "thiolate": Chem.MolFromSmarts("[SX1-]"),
    "thioether": Chem.MolFromSmarts("[SX2]([#6])[#6]"),
    "disulfide": Chem.MolFromSmarts("[SX2][SX2]"),
    "polysulfide": Chem.MolFromSmarts("[SX2][SX2][SX2]"),
    "thioketone": Chem.MolFromSmarts("[CX3](=S)[#6]"),
    "thioaldehyde": Chem.MolFromSmarts("[CX3H1](=S)[#6]"),
    "thiocarboxylic_acid": Chem.MolFromSmarts("[CX3](=O)[SX2H]"),
    "thioester": Chem.MolFromSmarts("[CX3](=O)S[#6]"),
    "dithiocarboxylic_acid": Chem.MolFromSmarts("[CX3](=S)[SX2H]"),
    "dithioester": Chem.MolFromSmarts("[CX3](=S)S[#6]"),
    "thioamide": Chem.MolFromSmarts("[NX3][CX3](=S)[#6]"),
    "thiourea": Chem.MolFromSmarts("NC(=S)N"),
    "sulfenic_acid": Chem.MolFromSmarts("[SX2H]O"),
    "sulfinic_acid": Chem.MolFromSmarts("S(=O)[OX2H]"),
    "sulfinamide": Chem.MolFromSmarts("[SX3](=O)N"),
    "sulfinate_ester": Chem.MolFromSmarts("S(=O)O[#6]"),
    "sulfenyl_halide": Chem.MolFromSmarts("[SX2][F,Cl,Br,I]"),
    "sulfinyl_halide": Chem.MolFromSmarts("[SX3](=O)[F,Cl,Br,I]"),
    "sulfonyl_halide": Chem.MolFromSmarts("S(=O)(=O)[F,Cl,Br,I]"),
    "arylchloride": Chem.MolFromSmarts("[c]Cl"),
    "arylbromide": Chem.MolFromSmarts("[c]Br"),
    "aryliodide": Chem.MolFromSmarts("[c]I"),
    "arylfluoride": Chem.MolFromSmarts("[c]F"),
    "alkylchloride": Chem.MolFromSmarts("[CX4]Cl"),
    "alkylbromide": Chem.MolFromSmarts("[CX4]Br"),
    "alkyliodide": Chem.MolFromSmarts("[CX4]I"),
    "alkylfluoride": Chem.MolFromSmarts("[CX4]F"),
    "vinyl_halide": Chem.MolFromSmarts("[CX3]=[CX3][F,Cl,Br,I]"),
    "acyl_halide": Chem.MolFromSmarts("[CX3](=O)[F,Cl,Br,I]"),
    "acyl_fluoride": Chem.MolFromSmarts("[CX3](=O)F"),
    "acyl_chloride": Chem.MolFromSmarts("[CX3](=O)Cl"),
    "acyl_bromide": Chem.MolFromSmarts("[CX3](=O)Br"),
    "acyl_iodide": Chem.MolFromSmarts("[CX3](=O)I"),
    "allyl_halide": Chem.MolFromSmarts("C=CC[F,Cl,Br,I]"),
    "benzyl_halide": Chem.MolFromSmarts("[c]C[F,Cl,Br,I]"),
    "phosphine": Chem.MolFromSmarts("[PX3]"),
    "phosphine_oxide": Chem.MolFromSmarts("[PX4](=O)"),
    "phosphate": Chem.MolFromSmarts("P(=O)(O)(O)O"),
    "phosphonate": Chem.MolFromSmarts("P(=O)(O)(O)[#6]"),
    "phosphinate": Chem.MolFromSmarts("P(=O)(O)([#6])[#6]"),
    "phosphoramide": Chem.MolFromSmarts("P(=O)(N)(N)N"),
    "phosphoramidate": Chem.MolFromSmarts("P(=O)(N)(O)O"),
    "phosphonium": Chem.MolFromSmarts("[PX4+]"),
    "silane": Chem.MolFromSmarts("[SiX4]"),
    "silyl_ether": Chem.MolFromSmarts("[SiX4]O[#6]"),
    "silyl_enol_ether": Chem.MolFromSmarts("[SiX4]OC=C"),
    "organotin": Chem.MolFromSmarts("[Sn]([#6])([#6])[#6]"),
    "organoboron": Chem.MolFromSmarts("[B]([#6])"),
    "organozinc": Chem.MolFromSmarts("[Zn][#6]"),
    "organocopper": Chem.MolFromSmarts("[Cu][#6]"),
    "organolithium": Chem.MolFromSmarts("[Li][#6]"),
    "grignard": Chem.MolFromSmarts("[Mg][#6]"),
    "benzene": Chem.MolFromSmarts("c1ccccc1"),
    "naphthalene": Chem.MolFromSmarts("c1ccc2ccccc2c1"),
    "anthracene": Chem.MolFromSmarts("c1ccc2cc3ccccc3cc2c1"),
    "pyridine": Chem.MolFromSmarts("c1ccncc1"),
    "pyrimidine": Chem.MolFromSmarts("c1cncnc1"),
    "pyrazine": Chem.MolFromSmarts("c1cnccn1"),
    "pyridazine": Chem.MolFromSmarts("c1ccnnc1"),
    "triazine": Chem.MolFromSmarts("c1ncncn1"),
    "pyrrole": Chem.MolFromSmarts("[nH]1cccc1"),
    "furan": Chem.MolFromSmarts("c1ccoc1"),
    "thiophene": Chem.MolFromSmarts("c1ccsc1"),
    "imidazole": Chem.MolFromSmarts("c1c[nH]cn1"),
    "pyrazole": Chem.MolFromSmarts("c1cc[nH]n1"),
    "oxazole": Chem.MolFromSmarts("c1cocn1"),
    "isoxazole": Chem.MolFromSmarts("c1conc1"),
    "thiazole": Chem.MolFromSmarts("c1cscn1"),
    "isothiazole": Chem.MolFromSmarts("c1csnc1"),
    "triazole_1_2_3": Chem.MolFromSmarts("c1cn[nH]n1"),
    "triazole_1_2_4": Chem.MolFromSmarts("c1c[nH]nn1"),
    "tetrazole": Chem.MolFromSmarts("c1n[nH]nn1"),
    "indole": Chem.MolFromSmarts("c1ccc2[nH]ccc2c1"),
    "benzimidazole": Chem.MolFromSmarts("c1ccc2[nH]cnc2c1"),
    "benzofuran": Chem.MolFromSmarts("c1ccc2occc2c1"),
    "benzothiophene": Chem.MolFromSmarts("c1ccc2sccc2c1"),
    "quinoline": Chem.MolFromSmarts("c1ccc2ncccc2c1"),
    "isoquinoline": Chem.MolFromSmarts("c1ccc2cnccc2c1"),
    "quinoxaline": Chem.MolFromSmarts("c1ccc2nccnc2c1"),
    "quinazoline": Chem.MolFromSmarts("c1ccc2ncncc2c1"),
    "cinnoline": Chem.MolFromSmarts("c1ccc2cnncc2c1"),
    "phthalazine": Chem.MolFromSmarts("c1ccc2cnncc2c1"),
    "purine": Chem.MolFromSmarts("c1ncnc2[nH]cnc12"),
    "pteridine": Chem.MolFromSmarts("c1ncc2nccnc2n1"),
    "piperidine": Chem.MolFromSmarts("C1CCNCC1"),
    "piperazine": Chem.MolFromSmarts("C1CNCCN1"),
    "morpholine": Chem.MolFromSmarts("C1COCCN1"),
    "pyrrolidine": Chem.MolFromSmarts("C1CCNC1"),
    "tetrahydrofuran": Chem.MolFromSmarts("C1CCOC1"),
    "tetrahydropyran": Chem.MolFromSmarts("C1CCOCC1"),
    "oxetane": Chem.MolFromSmarts("C1COC1"),
    "oxirane": Chem.MolFromSmarts("C1CO1"),
    "aziridine": Chem.MolFromSmarts("C1CN1"),
    "azetidine": Chem.MolFromSmarts("C1CNC1"),
    "thiirane": Chem.MolFromSmarts("C1CS1"),
    "thietane": Chem.MolFromSmarts("C1CSC1"),
    "dihydropyran": Chem.MolFromSmarts("C1=COCC=C1"),
    "dihydrofuran": Chem.MolFromSmarts("C1=COC=C1"),
    "tetrahydrothiophene": Chem.MolFromSmarts("C1CCSC1"),
    "tetrahydrothiopyran": Chem.MolFromSmarts("C1CCSCC1"),
    "lactol": Chem.MolFromSmarts("[CX4]1([OX2H])OCC1"),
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

def _canonical_smiles(smiles: str) -> str:
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is not None:
            return Chem.MolToSmiles(mol)
    except Exception:
        pass
    return smiles


def _mol_uid(smiles: str) -> str:
    can = _canonical_smiles(smiles or "")
    h = hashlib.sha1(can.encode("utf-8")).hexdigest()[:16]
    return f"mol-{h}"


def _find_functional_groups(smiles: str) -> Set[str]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return set()
    groups = set()
    for name, pattern in FG_SMARTS.items():
        if pattern is not None and mol.HasSubstructMatch(pattern):
            groups.add(name)
    return groups


def _jaccard(set_a: Set[str], set_b: Set[str]) -> float:
    if not set_a and not set_b:
        return 0.0
    union = set_a | set_b
    if not union:
        return 0.0
    return len(set_a & set_b) / len(union)


def _get_neo4j_driver():
    if not NEO4J_AVAILABLE:
        return None
    try:
        driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
        driver.verify_connectivity()
        return driver
    except Exception:
        return None


def _query_exact_property(driver, smiles: str, property_name: str, dataset: str) -> Optional[float]:
    """Tier 1: Query exact molecule property from KG."""
    can = _canonical_smiles(smiles)
    mid = _mol_uid(smiles)
    query = """
    MATCH (m:Molecule {molecule_id: $mid})-[r:HAS_PROPERTY]->(pt:PropertyTask {name: $prop_name, dataset: $dataset})
    RETURN r.value AS value
    """
    with driver.session() as session:
        result = session.run(query, mid=mid, prop_name=property_name, dataset=dataset)
        record = result.single()
        if record is not None:
            return float(record["value"])
    return None


def _query_exact_property_any_dataset(driver, smiles: str, property_name: str) -> Optional[Tuple[float, str]]:
    """Tier 1 variant: Query property without specifying dataset."""
    mid = _mol_uid(smiles)
    query = """
    MATCH (m:Molecule {molecule_id: $mid})-[r:HAS_PROPERTY]->(pt:PropertyTask {name: $prop_name})
    RETURN r.value AS value, pt.dataset AS dataset
    LIMIT 1
    """
    with driver.session() as session:
        result = session.run(query, mid=mid, prop_name=property_name)
        record = result.single()
        if record is not None:
            return float(record["value"]), record["dataset"]
    return None


def _query_similar_molecules_by_fg(
    driver,
    query_fg: Set[str],
    property_name: str,
    dataset: str,
    limit: int = MAX_SIMILAR,
) -> List[Dict]:
    """Tier 2: Find molecules with similar functional groups that have the target property."""
    # Get all molecules that have this property
    cypher = """
    MATCH (m:Molecule)-[r:HAS_PROPERTY]->(pt:PropertyTask {name: $prop_name, dataset: $dataset})
    RETURN m.molecule_id AS mid, m.smiles_canonical AS smiles, r.value AS value
    """
    candidates = []
    with driver.session() as session:
        result = session.run(cypher, prop_name=property_name, dataset=dataset)
        for record in result:
            candidates.append({
                "molecule_id": record["mid"],
                "smiles": record["smiles"],
                "value": float(record["value"]),
            })

    if not candidates:
        return []

    # Compute FG similarity for each candidate
    scored = []
    for cand in candidates:
        cand_fg = _find_functional_groups(cand["smiles"])
        sim = _jaccard(query_fg, cand_fg)
        if sim >= SIMILARITY_THRESHOLD:
            scored.append({
                "smiles": cand["smiles"],
                "value": cand["value"],
                "similarity": round(sim, 3),
                "functional_groups": sorted(cand_fg),
            })

    scored.sort(key=lambda x: x["similarity"], reverse=True)
    return scored[:limit]


# ===================================================================
# Tool functions
# ===================================================================

def query_molecular_property(smiles: str, property_name: str,
                             dataset: str = "") -> Dict:
    """Look up a molecule's property value from the knowledge graph.

    Tier 1: Exact SMILES match in Neo4j.
    Tier 2: Find similar molecules by functional group Jaccard similarity.

    Args:
        smiles: SMILES string of the molecule
        property_name: Property name (e.g. 'log-scale water solubility in mols per litre')
        dataset: Dataset name (e.g. 'esol', 'hiv'). If empty, auto-detect.

    Returns:
        dict with keys: success, smiles, property_name, value, source,
                        similar_molecules (Tier 2 only)
    """
    can = _canonical_smiles(smiles)
    driver = _get_neo4j_driver()

    try:
        if driver is not None:
            # Tier 1: Exact match
            if dataset:
                val = _query_exact_property(driver, can, property_name, dataset)
                if val is not None:
                    return {
                        "success": True,
                        "smiles": can,
                        "property_name": property_name,
                        "dataset": dataset,
                        "value": val,
                        "source": "neo4j_exact",
                    }
            else:
                result = _query_exact_property_any_dataset(driver, can, property_name)
                if result is not None:
                    val, ds = result
                    return {
                        "success": True,
                        "smiles": can,
                        "property_name": property_name,
                        "dataset": ds,
                        "value": val,
                        "source": "neo4j_exact",
                    }

            # Tier 2: Functional group similarity search
            query_fg = _find_functional_groups(can)
            if not dataset:
                # Try to infer dataset from property name
                dataset = _infer_dataset(property_name)

            if dataset:
                similar = _query_similar_molecules_by_fg(
                    driver, query_fg, property_name, dataset
                )
                if similar:
                    return {
                        "success": True,
                        "smiles": can,
                        "property_name": property_name,
                        "dataset": dataset,
                        "value": None,
                        "source": "fg_similarity",
                        "query_functional_groups": sorted(query_fg),
                        "similar_molecules": similar,
                    }

        # No Neo4j or no results: return FG analysis only
        query_fg = _find_functional_groups(can)
        return {
            "success": False,
            "smiles": can,
            "property_name": property_name,
            "dataset": dataset,
            "value": None,
            "source": "no_match",
            "query_functional_groups": sorted(query_fg),
        }

    finally:
        if driver is not None:
            driver.close()


def predict_property_change(smiles: str, modified_smiles: str,
                            property_name: str, dataset: str = "") -> Dict:
    """Predict how a functional group modification affects a molecular property.

    Looks up both the original and modified molecule in KG. If either is missing,
    falls back to similar molecule retrieval for reference.

    Args:
        smiles: Original molecule SMILES
        modified_smiles: Modified molecule SMILES (after FG edit)
        property_name: Property name
        dataset: Dataset name (optional, auto-detected if empty)

    Returns:
        dict with keys: success, original, modified, delta, source
    """
    can_orig = _canonical_smiles(smiles)
    can_mod = _canonical_smiles(modified_smiles)

    if not dataset:
        dataset = _infer_dataset(property_name)

    driver = _get_neo4j_driver()
    orig_val = None
    mod_val = None
    orig_source = "not_found"
    mod_source = "not_found"
    similar_for_orig = []
    similar_for_mod = []

    try:
        if driver is not None:
            # Try exact match for both molecules
            if dataset:
                orig_val = _query_exact_property(driver, can_orig, property_name, dataset)
                if orig_val is not None:
                    orig_source = "neo4j_exact"

                mod_val = _query_exact_property(driver, can_mod, property_name, dataset)
                if mod_val is not None:
                    mod_source = "neo4j_exact"

            # Tier 2 for any missing values
            if orig_val is None or mod_val is None:
                orig_fg = _find_functional_groups(can_orig)
                mod_fg = _find_functional_groups(can_mod)

                if dataset:
                    if orig_val is None:
                        similar_for_orig = _query_similar_molecules_by_fg(
                            driver, orig_fg, property_name, dataset
                        )
                        if similar_for_orig:
                            orig_source = "fg_similarity"

                    if mod_val is None:
                        similar_for_mod = _query_similar_molecules_by_fg(
                            driver, mod_fg, property_name, dataset
                        )
                        if similar_for_mod:
                            mod_source = "fg_similarity"

        # Build result
        orig_fg = _find_functional_groups(can_orig)
        mod_fg = _find_functional_groups(can_mod)
        added_fg = sorted(mod_fg - orig_fg)
        removed_fg = sorted(orig_fg - mod_fg)

        delta = None
        if orig_val is not None and mod_val is not None:
            delta = round(mod_val - orig_val, 6)

        result = {
            "success": orig_val is not None or mod_val is not None
                       or bool(similar_for_orig) or bool(similar_for_mod),
            "original": {
                "smiles": can_orig,
                "value": orig_val,
                "source": orig_source,
                "functional_groups": sorted(orig_fg),
            },
            "modified": {
                "smiles": can_mod,
                "value": mod_val,
                "source": mod_source,
                "functional_groups": sorted(mod_fg),
            },
            "fg_change": {
                "added": added_fg,
                "removed": removed_fg,
            },
            "delta": delta,
            "property_name": property_name,
            "dataset": dataset,
        }

        if similar_for_orig:
            result["original"]["similar_molecules"] = similar_for_orig
        if similar_for_mod:
            result["modified"]["similar_molecules"] = similar_for_mod

        return result

    finally:
        if driver is not None:
            driver.close()


# ---------------------------------------------------------------------------
# Dataset inference from property name
# ---------------------------------------------------------------------------

_PROPERTY_TO_DATASET = {
    "log-scale water solubility in mols per litre": "esol",
    "octanol/water distribution coefficient (logD at pH 7.4)": "lipo",
    "hydration free energy in water": "freesolv",
    "HIV inhibitory activity": "hiv",
    "human β-secretase 1 (BACE-1) inhibitory activity": "bace",
    "blood-brain barrier penetration": "bbbp",
    "drugs approved by the FDA and passed clinical trials": "clintox",
    "clinical trial toxicity": "clintox",
    "Dipole moment (unit: D)": "qm9",
    "Isotropic polarizability (unit: Bohr^3)": "qm9",
    "Highest occupied molecular orbital energy (unit: Hartree)": "qm9",
    "Lowest unoccupied molecular orbital energy (unit: Hartree)": "qm9",
    "Gap between HOMO and LUMO (unit: Hartree)": "qm9",
    "Electronic spatial extent (unit: Bohr^2)": "qm9",
    "Zero point vibrational energy (unit: Hartree)": "qm9",
    "Heat capavity at 298.15K (unit: cal/(mol*K))": "qm9",
    "Internal energy at 0K (unit: Hartree)": "qm9",
    "Internal energy at 298.15K (unit: Hartree)": "qm9",
    "Enthalpy at 298.15K (unit: Hartree)": "qm9",
    "Free energy at 298.15K (unit: Hartree)": "qm9",
    # Tox21
    "Androgen receptor pathway activation": "tox21",
    "Androgen receptor ligand-binding domain activation": "tox21",
    "Aryl hydrocarbon receptor activation": "tox21",
    "Inhibition of aromatase enzyme": "tox21",
    "Estrogen receptor pathway activation": "tox21",
    "Estrogen receptor ligand-binding domain activation": "tox21",
    "Activation of peroxisome proliferator-activated receptor gamma": "tox21",
    "Activation of antioxidant response element signaling": "tox21",
    "Activation of ATAD5-mediated DNA damage response": "tox21",
    "Activation of heat shock factor response element signaling": "tox21",
    "Disruption of mitochondrial membrane potential": "tox21",
    "Activation of p53 tumor suppressor pathway": "tox21",
    # SIDER
    "Cause liver and bile system disorders": "sider",
    "Cause metabolic and nutritional disorders": "sider",
    "Cause product-related issues": "sider",
    "Cause eye disorders": "sider",
    "Cause abnormal medical test results": "sider",
    "Cause muscle, bone, and connective tissue disorders": "sider",
    "Cause gastrointestinal disorders": "sider",
    "Cause adverse social circumstances": "sider",
    "Cause immune system disorders": "sider",
    "Cause reproductive system and breast disorders": "sider",
    "Cause tumors and abnormal growths (benign, malignant, or unspecified)": "sider",
    "Cause general disorders and administration site conditions": "sider",
    "Cause endocrine (hormonal) disorders": "sider",
    "Cause complications from surgical and medical procedures": "sider",
    "Cause vascular (blood vessel) disorders": "sider",
    "Cause blood and lymphatic system disorders": "sider",
    "Cause skin and subcutaneous tissue disorders": "sider",
    "Cause congenital, familial, and genetic disorders": "sider",
    "Cause infections and infestations": "sider",
    "Cause respiratory and chest disorders": "sider",
    "Cause psychiatric disorders": "sider",
    "Cause renal and urinary system disorders": "sider",
    "Cause complications during pregnancy, childbirth, or perinatal period": "sider",
    "Cause ear and balance disorders": "sider",
    "Cause cardiac disorders": "sider",
    "Cause nervous system disorders": "sider",
    "Cause injury, poisoning, and procedural complications": "sider",
}


def _infer_dataset(property_name: str) -> str:
    return _PROPERTY_TO_DATASET.get(property_name, "")


# ===================================================================
# Tool Schemas — Qwen2.5 function calling format
# ===================================================================

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "query_molecular_property",
            "description": (
                "Look up a molecule's property value from the knowledge graph. "
                "If exact match exists, returns the stored value. Otherwise, "
                "finds similar molecules by functional group similarity and "
                "returns their property values as reference."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "smiles": {
                        "type": "string",
                        "description": "SMILES string of the molecule"
                    },
                    "property_name": {
                        "type": "string",
                        "description": (
                            "Property name, e.g. 'log-scale water solubility in mols per litre', "
                            "'HIV inhibitory activity'"
                        )
                    },
                    "dataset": {
                        "type": "string",
                        "description": (
                            "Dataset name (e.g. 'esol', 'hiv', 'tox21'). "
                            "Optional - auto-detected from property_name if omitted."
                        )
                    }
                },
                "required": ["smiles", "property_name"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "predict_property_change",
            "description": (
                "Predict how a functional group modification affects a molecular property. "
                "Looks up both original and modified molecule in the KG and computes the "
                "property delta. Falls back to similar molecule retrieval if not found."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "smiles": {
                        "type": "string",
                        "description": "Original molecule SMILES"
                    },
                    "modified_smiles": {
                        "type": "string",
                        "description": "Modified molecule SMILES (after FG edit)"
                    },
                    "property_name": {
                        "type": "string",
                        "description": "Property name"
                    },
                    "dataset": {
                        "type": "string",
                        "description": "Dataset name (optional)"
                    }
                },
                "required": ["smiles", "modified_smiles", "property_name"]
            }
        }
    },
]


# ===================================================================
# Dispatcher
# ===================================================================

def dispatch_tool_call(name: str, arguments: dict) -> dict:
    router = {
        "query_molecular_property": query_molecular_property,
        "predict_property_change": predict_property_change,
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
    import json as _json

    parser = argparse.ArgumentParser(description="Molecular Property Tool — self-test")
    parser.add_argument("--no-neo4j", action="store_true",
                        help="Skip Neo4j (test without KG)")
    args = parser.parse_args()

    if args.no_neo4j:
        NEO4J_AVAILABLE = False

    print("=" * 60)
    print("Molecular Property Tool — Self-test")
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
        print(f"  Result: {_json.dumps(result, indent=2, default=str)}")

    # Test 1: Query known molecule property (pentanal in ESOL)
    print("\n--- Test 1: query_molecular_property (ESOL) ---")
    r = query_molecular_property("CCCCC=O", "log-scale water solubility in mols per litre", "esol")
    _test("Query pentanal solubility", r)

    # Test 2: Query HIV property
    print("\n--- Test 2: query_molecular_property (HIV) ---")
    r = query_molecular_property("c1ccccc1", "HIV inhibitory activity", "hiv")
    _test("Query benzene HIV activity", r)

    # Test 3: predict_property_change
    print("\n--- Test 3: predict_property_change ---")
    r = predict_property_change(
        "CCCCC=O",  # pentanal
        "CCCCCC=O",  # hexanal
        "log-scale water solubility in mols per litre",
        "esol"
    )
    _test("Predict pentanal→hexanal solubility change", r)

    # Test 4: Auto-detect dataset
    print("\n--- Test 4: Auto-detect dataset ---")
    r = query_molecular_property("CCO", "HIV inhibitory activity")
    _test("Auto-detect HIV dataset", r)

    # Test 5: dispatch_tool_call
    print("\n--- Test 5: dispatch_tool_call ---")
    r = dispatch_tool_call("query_molecular_property", {
        "smiles": "CCO",
        "property_name": "log-scale water solubility in mols per litre"
    })
    _test("Dispatch query_molecular_property", r)

    r = dispatch_tool_call("nonexistent", {})
    assert r.get("success") is False

    # Test 6: TOOL_SCHEMAS check
    print("\n--- Test 6: TOOL_SCHEMAS format ---")
    assert isinstance(TOOL_SCHEMAS, list)
    assert len(TOOL_SCHEMAS) == 2
    for schema in TOOL_SCHEMAS:
        assert schema["type"] == "function"
        assert "name" in schema["function"]
    print("[PASS] TOOL_SCHEMAS has 2 valid entries")
    passed += 1

    print("\n" + "=" * 60)
    print(f"Results: {passed} passed, {failed} failed")
    print("=" * 60)
