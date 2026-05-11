import csv
import json
from pathlib import Path
from typing import Dict, List, Set, Tuple

from rdkit import Chem
from rdkit.Chem import rdchem

BASE_DIR = Path(__file__).resolve().parent
REACTIONS_CSV = BASE_DIR / "csvfile" / "reactions.csv"
PARTICIPANTS_CSV = BASE_DIR / "csvfile" / "reaction_participants.csv"
OUTPUT_CSV = BASE_DIR / "csvfile" / "reaction_function_groups.csv"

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


def find_functional_groups(mol: rdchem.Mol) -> List[Tuple[str, Set[int]]]:
    hits: List[Tuple[str, Set[int]]] = []
    for name, pattern in FG_SMARTS.items():
        if pattern is None:
            continue
        for match in mol.GetSubstructMatches(pattern, uniquify=True):
            hits.append((name, set(match)))
    return hits


def merge_map_index(mols: List[rdchem.Mol]) -> Dict[int, List[Tuple[int, int]]]:
    by_map: Dict[int, List[Tuple[int, int]]] = {}
    for mol_idx, mol in enumerate(mols):
        for atom_idx, atom in enumerate(mol.GetAtoms()):
            map_num = atom.GetAtomMapNum()
            if map_num:
                by_map.setdefault(map_num, []).append((mol_idx, atom_idx))
    return by_map


def neighbor_signature(mols: List[rdchem.Mol], loc: Tuple[int, int]) -> Tuple[Tuple[int, int], ...]:
    mol_idx, atom_idx = loc
    atom = mols[mol_idx].GetAtomWithIdx(atom_idx)
    signature: List[Tuple[int, int]] = []
    for bond in atom.GetBonds():
        neighbor = bond.GetOtherAtom(atom)
        signature.append((neighbor.GetAtomMapNum(), int(bond.GetBondTypeAsDouble())))
    signature.sort()
    return tuple(signature)


def build_bond_index(mols: List[rdchem.Mol]) -> Dict[Tuple[int, Tuple[int, int]], int]:
    bonds: Dict[Tuple[int, Tuple[int, int]], int] = {}
    for mol_idx, mol in enumerate(mols):
        for bond in mol.GetBonds():
            a1, a2 = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            key = (mol_idx, tuple(sorted((a1, a2))))
            bonds[key] = int(bond.GetBondTypeAsDouble())
    return bonds


def map_to_loc(map_index: Dict[int, List[Tuple[int, int]]]) -> Dict[int, Tuple[int, int]]:
    return {map_num: entries[0] for map_num, entries in map_index.items()}

def atom_signature(atom: 'rdchem.Atom') -> tuple:
    """A stable local signature for an atom (excluding bond orders).

    Used to detect atom-level changes for mapped atoms between reactants/products.
    Keep this conservative to avoid false positives.
    """
    return (
        atom.GetAtomicNum(),
        atom.GetFormalCharge(),
        atom.GetTotalNumHs(includeNeighbors=True),
        atom.GetDegree(),
        int(atom.GetIsAromatic()),
        int(atom.GetHybridization()),
    )

def bond_key_from_maps(
    mols: List[rdchem.Mol],
    map_i: int,
    map_j: int,
    location_map: Dict[int, Tuple[int, int]],
) -> Tuple[int, Tuple[int, int]] | None:
    if map_i not in location_map or map_j not in location_map:
        return None
    mol_idx_i, atom_idx_i = location_map[map_i]
    mol_idx_j, atom_idx_j = location_map[map_j]
    if mol_idx_i != mol_idx_j:
        return None
    atom_pair = tuple(sorted((atom_idx_i, atom_idx_j)))
    return mol_idx_i, atom_pair


def expand_center(
    map_nums: Set[int],
    mols: List[rdchem.Mol],
    map_index: Dict[int, List[Tuple[int, int]]],
    radius: int = 1,
) -> Set[int]:
    frontier: Set[int] = set(map_nums)
    visited: Set[int] = set(map_nums)
    for _ in range(radius):
        new_frontier: Set[int] = set()
        for map_num in frontier:
            if map_num not in map_index:
                continue
            mol_idx, atom_idx = map_index[map_num][0]
            atom = mols[mol_idx].GetAtomWithIdx(atom_idx)
            for bond in atom.GetBonds():
                neighbor = bond.GetOtherAtom(atom)
                neighbor_map = neighbor.GetAtomMapNum()
                if neighbor_map and neighbor_map not in visited:
                    visited.add(neighbor_map)
                    new_frontier.add(neighbor_map)
        frontier = new_frontier
        if not frontier:
            break
    return visited


def identify_reaction_center(reactants: List[rdchem.Mol], products: List[rdchem.Mol]) -> Set[int]:
    """Return the set of atom-map numbers that are directly involved in the reaction.

    We define 'changed' atoms as those whose local atom properties or any bond order to another
    mapped atom differ between reactants and products. We also handle mapped atoms that appear
    only on one side by marking their *mapped attachment points* (neighbors) as changed.
    """
    reactant_maps = merge_map_index(reactants)
    product_maps = merge_map_index(products)

    r_maps = set(reactant_maps)
    p_maps = set(product_maps)
    common_maps = r_maps & p_maps
    if not common_maps:
        return set()

    only_r = r_maps - p_maps
    only_p = p_maps - r_maps

    changed_maps: Set[int] = set()

    reactant_bonds = build_bond_index(reactants)
    product_bonds = build_bond_index(products)

    reactant_loc = map_to_loc(reactant_maps)
    product_loc = map_to_loc(product_maps)

    # ---- Atom-level changes (element/charge/H count/degree/aromaticity/neighborhood signature) ----
    for map_num in common_maps:
        r_mol_idx, r_atom_idx = reactant_loc[map_num]
        p_mol_idx, p_atom_idx = product_loc[map_num]

        r_atom = reactants[r_mol_idx].GetAtomWithIdx(r_atom_idx)
        p_atom = products[p_mol_idx].GetAtomWithIdx(p_atom_idx)

        if atom_signature(r_atom) != atom_signature(p_atom):
            changed_maps.add(map_num)

    # ---- Bond-order changes between mapped atoms ----
    mapped_pairs: Set[Tuple[int, int]] = set()
    for map_num in common_maps:
        r_mol_idx, r_atom_idx = reactant_loc[map_num]
        r_atom = reactants[r_mol_idx].GetAtomWithIdx(r_atom_idx)
        for nb in r_atom.GetNeighbors():
            nb_map = nb.GetAtomMapNum()
            if nb_map and nb_map in common_maps:
                mapped_pairs.add(tuple(sorted((map_num, nb_map))))

    for map_i, map_j in mapped_pairs:
        reactant_key = bond_key_from_maps(reactants, map_i, map_j, reactant_loc)
        product_key = bond_key_from_maps(products, map_i, map_j, product_loc)
        reactant_order = reactant_bonds.get(reactant_key, 0)
        product_order = product_bonds.get(product_key, 0)
        if reactant_order != product_order:
            changed_maps.update([map_i, map_j])

    # ---- Handle mapped atoms that only exist on one side ----
    # The disappearing/appearing atom itself isn't comparable, but its mapped attachment point is.
    def mark_attachment_points(mols: List[rdchem.Mol], map_index: Dict[int, List[Tuple[int, int]]], missing: Set[int]) -> None:
        loc = map_to_loc(map_index)
        for m in missing:
            if m not in loc:
                continue
            mol_idx, atom_idx = loc[m]
            atom = mols[mol_idx].GetAtomWithIdx(atom_idx)
            for nb in atom.GetNeighbors():
                nb_map = nb.GetAtomMapNum()
                if nb_map and nb_map in common_maps:
                    changed_maps.add(nb_map)

    mark_attachment_points(reactants, reactant_maps, only_r)
    mark_attachment_points(products, product_maps, only_p)

    return changed_maps

def _specificity_rank() -> Dict[str, int]:
    """Higher rank = more specific (kept) when multiple FG names match the same atom-set."""
    return {
        # alcohol specificity
        "alcohol_tertiary": 40,
        "alcohol_secondary": 35,
        "alcohol_primary": 30,
        "alcohol": 10,
        # common overlaps
        "carboxylate": 35,
        "carboxylic_acid": 30,
        "ester": 30,
        "amide": 30,
        "sulfonyl_halide": 30,
        "sulfonamide": 30,
        "alkyl_halide": 25,
        "aryl_halide": 25,
        "vinyl_halide": 25,
        "bromo": 20,
        "chloro": 20,
        "fluoro": 20,
        "iodo": 20,
        "ether": 10,
        "aryl_ether": 15,
    }


def extract_participating_instances(
    mols: List[rdchem.Mol],
    changed_maps: Set[int],
) -> Dict[int, List[Tuple[str, Tuple[int, ...]]]]:
    """Return {mol_idx: [(fg_name, mapped_atom_tuple), ...]} for FG matches that overlap *changed* atom-maps.

    Key behavior:
      - Only keep FG *instances* whose mapped atoms intersect changed_maps.
      - If multiple FG names match the exact same mapped-atom-set, keep only the most-specific.

    This makes it possible to compute *formed/consumed* groups by comparing (name, atomset)
    across reactants/products.
    """
    spec = _specificity_rank()
    out: Dict[int, List[Tuple[str, Tuple[int, ...]]]] = {}

    for mol_idx, mol in enumerate(mols):
        map_numbers = {atom_idx: atom.GetAtomMapNum() for atom_idx, atom in enumerate(mol.GetAtoms())}

        raw: List[Tuple[str, Tuple[int, ...]]] = []
        for name, atom_indices in find_functional_groups(mol):
            mapped_atoms = tuple(sorted({map_numbers[idx] for idx in atom_indices if map_numbers[idx]}))
            if not mapped_atoms:
                continue
            if set(mapped_atoms) & changed_maps:
                raw.append((name, mapped_atoms))

        if not raw:
            continue

        # Deduplicate by atomset, keeping most specific label.
        best_for_atomset: Dict[Tuple[int, ...], str] = {}
        for name, atomset in raw:
            prev = best_for_atomset.get(atomset)
            if prev is None or spec.get(name, 0) > spec.get(prev, 0):
                best_for_atomset[atomset] = name

        inst = sorted([(name, atomset) for atomset, name in best_for_atomset.items()])
        out[mol_idx] = inst

    return out


def extract_participating_groups(
    mols: List[rdchem.Mol],
    changed_maps: Set[int],
) -> Dict[int, List[str]]:
    """Return {mol_idx: [fg_names]} for participating FGs (name-only view).

    This is derived from extract_participating_instances() by dropping atomset multiplicity.
    """
    inst = extract_participating_instances(mols, changed_maps)
    return {mol_idx: sorted({name for name, _ in pairs}) for mol_idx, pairs in inst.items()}

def analyze_reaction_smiles(reaction_smiles: str) -> Tuple[List[rdchem.Mol], List[rdchem.Mol], Set[int]]:
    if ">>" not in reaction_smiles:
        raise ValueError("Reaction SMILES must contain '>>'")
    left, right = reaction_smiles.split(">>", 1)
    reactant_smiles = [s for s in left.split(".") if s]
    product_smiles = [s for s in right.split(".") if s]

    reactants = [Chem.MolFromSmiles(smiles) for smiles in reactant_smiles]
    products = [Chem.MolFromSmiles(smiles) for smiles in product_smiles]
    if any(mol is None for mol in reactants + products):
        raise ValueError("Failed to parse reactant or product SMILES")

    reaction_center = identify_reaction_center(reactants, products)
    return reactants, products, reaction_center


def load_participants(path: Path) -> Dict[str, Dict[str, Dict[int, str] | List[str]]]:
    data: Dict[str, Dict[str, Dict[int, str] | List[str]]] = {}
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            reaction_id = row["reaction_id"]
            role = row["role"].upper()
            molecule_id = row["molecule_id"]
            entry = data.setdefault(reaction_id, {"reactants": {}, "products": []})
            if role == "REACTANT":
                component_index = row.get("component_index")
                if component_index == "" or component_index is None:
                    continue
                try:
                    idx = int(component_index)
                except ValueError:
                    continue
                entry["reactants"][idx] = molecule_id
            elif role == "PRODUCT":
                entry["products"].append(molecule_id)
    return data


def process_reactions() -> List[Dict[str, str]]:
    participants = load_participants(PARTICIPANTS_CSV)
    rows: List[Dict[str, str]] = []

    with REACTIONS_CSV.open(newline="") as handle:
        reader = csv.DictReader(handle)
        for reaction_row in reader:
            reaction_id = reaction_row["reaction_id"]
            reaction_smiles = reaction_row["reaction_smiles"]
            participant_entry = participants.get(reaction_id, {"reactants": {}, "products": []})
            reactant_lookup = participant_entry["reactants"]  # type: ignore[assignment]
            product_ids: List[str] = participant_entry["products"]  # type: ignore[assignment]

            # Your pipeline assumes 1 main product. If multiple products are recorded, skip.
            if len(product_ids) > 1:
                print(f"Skipping {reaction_id}: multiple products in participants ({len(product_ids)})")
                continue

            try:
                reactants, products, reaction_center = analyze_reaction_smiles(reaction_smiles)
            except ValueError as exc:
                print(f"Skipping {reaction_id}: {exc}")
                continue

            if not reaction_center:
                print(f"Skipping {reaction_id}: no mapped reaction center detected")
                continue

            # Also skip if the reaction SMILES contains multiple product components.
            if len(products) != 1:
                print(f"Skipping {reaction_id}: multiple product components in reaction SMILES ({len(products)})")
                continue

            reactant_instances = extract_participating_instances(reactants, reaction_center)
            product_instances = extract_participating_instances(products, reaction_center)

            reactant_groups = {i: sorted({n for n, _ in inst}) for i, inst in reactant_instances.items()}
            product_groups = {i: sorted({n for n, _ in inst}) for i, inst in product_instances.items()}

            reactant_ids: List[str] = []
            reactant_fg_map: Dict[str, List[str]] = {}
            for mol_idx in sorted(reactant_groups):
                molecule_id = reactant_lookup.get(mol_idx)  # type: ignore[index]
                if not molecule_id:
                    continue
                reactant_ids.append(molecule_id)
                reactant_fg_map[molecule_id] = reactant_groups[mol_idx]

            product_id = ""
            product_fg_list: List[str] = []
            if product_ids:
                product_id = product_ids[0]
                product_fg_list = product_groups.get(0, [])
            elif product_groups:
                print(f"Warning: reaction {reaction_id} has product functional groups but no product IDs")

            # ---- Formed / Consumed functional groups (instance-aware) ----
            # Compare (fg_name, mapped_atomset) rather than fg_name to distinguish
            # e.g. pre-existing bromo in a reagent vs newly formed C–Br on the substrate.
            reactant_set: Set[Tuple[str, Tuple[int, ...]]] = set()
            for inst_list in reactant_instances.values():
                reactant_set.update(inst_list)

            product_set: Set[Tuple[str, Tuple[int, ...]]] = set()
            for inst_list in product_instances.values():
                product_set.update(inst_list)

            formed_instances = product_set - reactant_set
            consumed_instances = reactant_set - product_set

            formed_fgs = sorted({name for name, _ in formed_instances})
            consumed_fgs = sorted({name for name, _ in consumed_instances})

            rows.append(
                {
                    "reaction_id": reaction_id,
                    "reactant_id": json.dumps(reactant_ids),
                    "product_id": product_id,
                    "reactant_function_group": json.dumps(reactant_fg_map),
                    "product_function_group": json.dumps(product_fg_list),
                    "formed_function_group": json.dumps(formed_fgs),
                    "consumed_function_group": json.dumps(consumed_fgs),
                }
            )

    return rows


def main() -> None:
    rows = process_reactions()
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_CSV.open("w", newline="") as handle:
        fieldnames = [
            "reaction_id",
            "reactant_id",
            "product_id",
            "reactant_function_group",
            "product_function_group",
            "formed_function_group",
            "consumed_function_group",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} reactions to {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
