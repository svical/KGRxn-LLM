"""
FG Edit Engine — Tool functions for functional group editing on molecules.

Provides four tool functions for LLM agent tool-use:
1. remove_fg: Remove a functional group from a molecule
2. add_fg: Add a functional group to a molecule
3. get_canonical: Canonicalize a SMILES string
4. validate_molecule: Check molecule validity

Also exports TOOL_SCHEMAS (Qwen2.5 function calling format) and dispatch_tool_call().
"""

from typing import Dict, List, Tuple

from rdkit import Chem
from rdkit.Chem import RWMol, rdchem


# ---------------------------------------------------------------------------
# Name aliases — normalise user-facing FG names to internal keys
# ---------------------------------------------------------------------------
_FG_NAME_ALIASES: Dict[str, str] = {
    # Hydroxy / alcohol
    "hydroxy": "alcohol",
    "hydroxyl": "alcohol",
    "oh": "alcohol",
    "-oh": "alcohol",
    "alcohol": "alcohol",
    "phenol": "phenol",
    "phenolic": "phenol",
    # Amino
    "amino": "primary_amine",
    "amine": "primary_amine",
    "-nh2": "primary_amine",
    "nh2": "primary_amine",
    "primary_amine": "primary_amine",
    "secondary_amine": "secondary_amine",
    "tertiary_amine": "tertiary_amine",
    # Halides
    "chloro": "chloro",
    "chloride": "chloro",
    "-cl": "chloro",
    "cl": "chloro",
    "bromo": "bromo",
    "bromide": "bromo",
    "-br": "bromo",
    "br": "bromo",
    "fluoro": "fluoro",
    "fluoride": "fluoro",
    "-f": "fluoro",
    "iodo": "iodo",
    "iodide": "iodo",
    "-i": "iodo",
    # Nitrile / cyano
    "nitrile": "nitrile",
    "cyano": "nitrile",
    "-cn": "nitrile",
    "cn": "nitrile",
    # Nitro
    "nitro": "nitro",
    "-no2": "nitro",
    "no2": "nitro",
    # Carbonyl derivatives
    "carboxylic_acid": "carboxylic_acid",
    "cooh": "carboxylic_acid",
    "-cooh": "carboxylic_acid",
    "aldehyde": "aldehyde",
    "-cho": "aldehyde",
    "cho": "aldehyde",
    "ketone": "ketone",
    "ester": "ester",
    "amide": "amide",
    "acyl_halide": "acyl_halide",
    # Ether
    "ether": "ether",
    "methoxy": "ether",
    "-ome": "ether",
    "ome": "ether",
    # Thiol
    "thiol": "mercaptan",
    "mercaptan": "mercaptan",
    "-sh": "mercaptan",
    "sh": "mercaptan",
    # Alkene / alkyne
    "alkene": "alkene",
    "vinyl": "alkene",
    "alkyne": "alkyne",
    # Sulfonyl / sulfonamide
    "sulfonamide": "sulfonamide",
    "sulfonic_acid": "sulfonic_acid",
    # Azide
    "azide": "azide",
    "-n3": "azide",
    "n3": "azide",
    # Isocyanate
    "isocyanate": "isocyanate",
    "-nco": "isocyanate",
}

# ---------------------------------------------------------------------------
# FG SMARTS for detection (used by remove_fg to locate the group)
# Keys must match the canonical names used in _FG_NAME_ALIASES values.
# Each entry: (SMARTS_string, core_indices)
#   core_indices = tuple of atom positions within the SMARTS match that
#                  belong to the functional group itself (will be removed).
#   Atoms NOT in core_indices are the attachment point(s) to the scaffold.
# ---------------------------------------------------------------------------
_FG_REMOVAL_SPECS: Dict[str, Tuple[str, Tuple[int, ...]]] = {
    # --- O groups ---
    "alcohol":          ("[OX2H][#6]",          (0,)),      # O is idx 0
    "phenol":           ("[c][OX2H]",           (1,)),      # O is idx 1
    "ether":            ("[OD2]([#6])[#6]",     (0,)),      # O only
    "carboxylic_acid":  ("[CX3](=O)[OX2H1]",   (0, 1, 2)), # C=O + OH
    "ester":            ("[CX3](=O)O[#6]",      (0, 1, 2)), # C(=O)O
    "aldehyde":         ("[CX3H1](=O)[#6]",     (0, 1)),    # CHO
    "ketone":           ("[CX3](=O)[#6]",       (1,)),      # =O only
    "epoxy":            ("C1OC1",               (1,)),      # O in ring
    # --- N groups ---
    "primary_amine":    ("[NX3H2][#6]",         (0,)),
    "secondary_amine":  ("[NX3H1]([#6])[#6]",   (0,)),
    "nitro":            ("[NX3](=O)=O",         (0, 1, 2)),
    "nitrile":          ("C#N",                 (0, 1)),    # C≡N
    "amide":            ("[NX3][CX3](=O)[#6]",  (0, 1, 2)),
    "azide":            ("N=[N+]=[N-]",         (0, 1, 2)),
    "isocyanate":       ("N=C=O",               (0, 1, 2)),
    "urea":             ("NC(=O)N",             (0, 1, 2, 3)),
    # --- S groups ---
    "mercaptan":        ("[SX2H]",              (0,)),
    "sulfonamide":      ("S(=O)(=O)N",          (0, 1, 2, 3)),
    "sulfonic_acid":    ("S(=O)(=O)[OX2H]",     (0, 1, 2, 3)),
    # --- Halides ---
    "fluoro":           ("[F]",                 (0,)),
    "chloro":           ("[Cl]",                (0,)),
    "bromo":            ("[Br]",                (0,)),
    "iodo":             ("[I]",                 (0,)),
    # --- C=C ---
    "alkene":           ("C=C",                 ()),        # special: break bond
    "alkyne":           ("C#C",                 ()),        # special: break bond
}

# ---------------------------------------------------------------------------
# FG fragments for add_fg — fragment SMILES with [*] as attachment dummy
# ---------------------------------------------------------------------------
_FG_FRAGMENTS: Dict[str, Tuple[str, Chem.rdchem.BondType]] = {
    # (fragment_smiles, bond_type to anchor)
    "alcohol":          ("O",       Chem.rdchem.BondType.SINGLE),
    "phenol":           ("O",       Chem.rdchem.BondType.SINGLE),
    "primary_amine":    ("N",       Chem.rdchem.BondType.SINGLE),
    "nitrile":          ("C#N",     Chem.rdchem.BondType.SINGLE),  # attach via C
    "nitro":            ("[N+](=O)[O-]", Chem.rdchem.BondType.SINGLE),
    "carboxylic_acid":  ("C(=O)O",  Chem.rdchem.BondType.SINGLE),
    "aldehyde":         ("C=O",     Chem.rdchem.BondType.SINGLE),  # -CHO
    "fluoro":           ("F",       Chem.rdchem.BondType.SINGLE),
    "chloro":           ("Cl",      Chem.rdchem.BondType.SINGLE),
    "bromo":            ("Br",      Chem.rdchem.BondType.SINGLE),
    "iodo":             ("I",       Chem.rdchem.BondType.SINGLE),
    "mercaptan":        ("S",       Chem.rdchem.BondType.SINGLE),
    "azide":            ("[N-][N+]#N", Chem.rdchem.BondType.SINGLE),
    "isocyanate":       ("N=C=O",   Chem.rdchem.BondType.SINGLE),
    "ether":            ("OC",      Chem.rdchem.BondType.SINGLE),  # -OCH3
    "amide":            ("NC(=O)",  Chem.rdchem.BondType.SINGLE),  # simplified
    "sulfonamide":      ("NS(=O)=O", Chem.rdchem.BondType.SINGLE),
}


# ---------------------------------------------------------------------------
# Helper: resolve FG name
# ---------------------------------------------------------------------------
def _resolve_fg_name(fg_name: str) -> str:
    key = fg_name.strip().lower().replace(" ", "_")
    resolved = _FG_NAME_ALIASES.get(key)
    if resolved is not None:
        return resolved
    # Try stripping leading dash (e.g. "-OH" -> "oh")
    if key.startswith("-"):
        resolved = _FG_NAME_ALIASES.get(key[1:])
        if resolved is not None:
            return resolved
    return key


def _map_num_to_idx(mol: rdchem.Mol) -> Dict[int, int]:
    """Return {atom_map_number: atom_index} for atoms with a map number."""
    result = {}
    for atom in mol.GetAtoms():
        mn = atom.GetAtomMapNum()
        if mn > 0:
            result[mn] = atom.GetIdx()
    return result


# ===================================================================
# Tool functions
# ===================================================================

def remove_fg(mapped_smiles: str, fg_name: str,
              atom_map_nums: List[int]) -> Dict:
    """Remove a functional group from a molecule at specified atom map numbers.

    Args:
        mapped_smiles: SMILES with atom map numbers, e.g. '[CH3:1][OH:2]'
        fg_name: Functional group name, e.g. 'hydroxy', 'nitrile'
        atom_map_nums: Atom map numbers indicating where the FG sits

    Returns:
        dict with keys: success, edited_smiles, canonical_smiles, log
    """
    canon_name = _resolve_fg_name(fg_name)

    # Parse molecule
    mol = Chem.MolFromSmiles(mapped_smiles)
    if mol is None:
        return {"success": False, "edited_smiles": "", "canonical_smiles": "",
                "log": f"Cannot parse SMILES: {mapped_smiles}"}

    map_to_idx = _map_num_to_idx(mol)
    seed_indices = set()
    for mn in atom_map_nums:
        if mn in map_to_idx:
            seed_indices.add(map_to_idx[mn])
    if not seed_indices:
        return {"success": False, "edited_smiles": "", "canonical_smiles": "",
                "log": f"None of atom map nums {atom_map_nums} found in molecule"}

    # Look up removal spec
    if canon_name not in _FG_REMOVAL_SPECS:
        return {"success": False, "edited_smiles": "", "canonical_smiles": "",
                "log": f"No removal spec for functional group '{canon_name}' (from '{fg_name}')"}

    smarts_str, core_idx_tuple = _FG_REMOVAL_SPECS[canon_name]
    pattern = Chem.MolFromSmarts(smarts_str)
    if pattern is None:
        return {"success": False, "edited_smiles": "", "canonical_smiles": "",
                "log": f"Invalid SMARTS for '{canon_name}': {smarts_str}"}

    # Find all matches, pick the one overlapping with seed atoms
    matches = mol.GetSubstructMatches(pattern, uniquify=True)
    if not matches:
        return {"success": False, "edited_smiles": "", "canonical_smiles": "",
                "log": f"Functional group '{canon_name}' not found in molecule"}

    chosen = None
    for match in matches:
        match_set = set(match)
        if match_set & seed_indices:
            chosen = match
            break
    if chosen is None:
        # Fallback: use first match
        chosen = matches[0]

    # Determine atoms to remove
    if core_idx_tuple:
        atoms_to_remove = sorted([chosen[i] for i in core_idx_tuple
                                   if i < len(chosen)], reverse=True)
    else:
        # Special case for alkene/alkyne: we don't remove atoms,
        # we change the bond to single
        if canon_name in ("alkene", "alkyne"):
            rw = RWMol(mol)
            a1, a2 = chosen[0], chosen[1]
            bond = rw.GetBondBetweenAtoms(a1, a2)
            if bond is not None:
                rw.RemoveBond(a1, a2)
                rw.AddBond(a1, a2, Chem.rdchem.BondType.SINGLE)
            try:
                Chem.SanitizeMol(rw)
                edited = Chem.MolToSmiles(rw)
                canon = Chem.MolToSmiles(Chem.MolFromSmiles(
                    Chem.MolToSmiles(rw, canonical=True)))
                return {"success": True, "edited_smiles": edited,
                        "canonical_smiles": canon,
                        "log": f"Converted {canon_name} bond to single bond"}
            except Exception as e:
                return {"success": False, "edited_smiles": "", "canonical_smiles": "",
                        "log": f"Sanitize failed after bond edit: {e}"}
        return {"success": False, "edited_smiles": "", "canonical_smiles": "",
                "log": f"No atoms to remove for '{canon_name}'"}

    # Collect neighbor atoms that will remain (for H-count fixup)
    remove_set = set(atoms_to_remove)
    neighbor_idxs = set()
    for idx in atoms_to_remove:
        atom = mol.GetAtomWithIdx(idx)
        for nbr in atom.GetNeighbors():
            ni = nbr.GetIdx()
            if ni not in remove_set:
                neighbor_idxs.add(ni)

    # Remove atoms (descending index order to preserve indices)
    rw = RWMol(mol)
    for idx in atoms_to_remove:
        rw.RemoveAtom(idx)

    # Fix explicit H counts on neighbor atoms whose bonds were broken.
    # Build old->new index map (removal shifts indices down).
    old_to_new = {}
    offset = 0
    for i in range(mol.GetNumAtoms()):
        if i in remove_set:
            offset += 1
        else:
            old_to_new[i] = i - offset
    for old_idx in neighbor_idxs:
        new_idx = old_to_new.get(old_idx)
        if new_idx is not None:
            atom = rw.GetAtomWithIdx(new_idx)
            atom.SetNoImplicit(False)
            atom.SetNumExplicitHs(0)

    try:
        Chem.SanitizeMol(rw)
        edited = Chem.MolToSmiles(rw)
        clean_mol = Chem.MolFromSmiles(edited)
        if clean_mol is None:
            return {"success": False, "edited_smiles": edited,
                    "canonical_smiles": "",
                    "log": "Sanitized but canonical parse failed"}
        canon = Chem.MolToSmiles(clean_mol)
        return {"success": True, "edited_smiles": edited,
                "canonical_smiles": canon,
                "log": f"Removed {canon_name} ({len(atoms_to_remove)} atoms)"}
    except Exception as e:
        return {"success": False, "edited_smiles": "", "canonical_smiles": "",
                "log": f"Sanitize failed after removal: {e}"}


def add_fg(mapped_smiles: str, fg_name: str,
           atom_map_nums: List[int]) -> Dict:
    """Add a functional group to a molecule at specified atom map numbers.

    Args:
        mapped_smiles: SMILES with atom map numbers
        fg_name: Functional group name, e.g. 'hydroxy', 'amino'
        atom_map_nums: Atom map numbers where FG should be attached

    Returns:
        dict with keys: success, edited_smiles, canonical_smiles, log
    """
    canon_name = _resolve_fg_name(fg_name)

    mol = Chem.MolFromSmiles(mapped_smiles)
    if mol is None:
        return {"success": False, "edited_smiles": "", "canonical_smiles": "",
                "log": f"Cannot parse SMILES: {mapped_smiles}"}

    if canon_name not in _FG_FRAGMENTS:
        return {"success": False, "edited_smiles": "", "canonical_smiles": "",
                "log": f"No fragment for functional group '{canon_name}' (from '{fg_name}')"}

    frag_smi, bond_type = _FG_FRAGMENTS[canon_name]
    frag = Chem.MolFromSmiles(frag_smi)
    if frag is None:
        return {"success": False, "edited_smiles": "", "canonical_smiles": "",
                "log": f"Cannot parse fragment SMILES: {frag_smi}"}

    map_to_idx = _map_num_to_idx(mol)

    # Attach to first valid atom map num
    target_idx = None
    for mn in atom_map_nums:
        if mn in map_to_idx:
            target_idx = map_to_idx[mn]
            break
    if target_idx is None:
        return {"success": False, "edited_smiles": "", "canonical_smiles": "",
                "log": f"None of atom map nums {atom_map_nums} found in molecule"}

    rw = RWMol(Chem.CombineMols(mol, frag))
    # Fragment atoms start after mol atoms
    frag_anchor_idx = mol.GetNumAtoms()  # first atom of fragment

    # Decrease explicit H on target atom so adding a bond doesn't exceed valence
    target_atom = rw.GetAtomWithIdx(target_idx)
    num_explicit_hs = target_atom.GetNumExplicitHs()
    if num_explicit_hs > 0:
        target_atom.SetNumExplicitHs(num_explicit_hs - 1)
    target_atom.SetNoImplicit(False)

    rw.AddBond(target_idx, frag_anchor_idx, bond_type)

    try:
        Chem.SanitizeMol(rw)
        edited = Chem.MolToSmiles(rw)
        clean_mol = Chem.MolFromSmiles(edited)
        if clean_mol is None:
            return {"success": False, "edited_smiles": edited,
                    "canonical_smiles": "",
                    "log": "Sanitized but canonical parse failed"}
        canon = Chem.MolToSmiles(clean_mol)
        return {"success": True, "edited_smiles": edited,
                "canonical_smiles": canon,
                "log": f"Added {canon_name} at map num {atom_map_nums[0]}"}
    except Exception as e:
        return {"success": False, "edited_smiles": "", "canonical_smiles": "",
                "log": f"Sanitize failed after addition: {e}"}


def get_canonical(smiles: str) -> Dict:
    """Canonicalize a SMILES string.

    Args:
        smiles: Any SMILES string (may contain atom maps)

    Returns:
        dict with keys: success, canonical_smiles
    """
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return {"success": False, "canonical_smiles": ""}
        # Strip atom maps for canonical form
        for atom in mol.GetAtoms():
            atom.SetAtomMapNum(0)
        canon = Chem.MolToSmiles(mol)
        return {"success": True, "canonical_smiles": canon}
    except Exception as e:
        return {"success": False, "canonical_smiles": "",
                "error": str(e)}


def validate_molecule(smiles: str) -> Dict:
    """Check if a SMILES represents a valid molecule.

    Args:
        smiles: SMILES string to validate

    Returns:
        dict with keys: valid, problems
    """
    problems = []
    try:
        mol = Chem.MolFromSmiles(smiles, sanitize=False)
        if mol is None:
            return {"valid": False, "problems": ["Cannot parse SMILES"]}
        # Try sanitization to catch valence issues
        try:
            Chem.SanitizeMol(mol)
        except Chem.rdchem.KekulizeException as e:
            problems.append(f"Kekulization error: {e}")
        except Chem.rdchem.AtomValenceException as e:
            problems.append(f"Valence error: {e}")
        except Exception as e:
            problems.append(f"Sanitization error: {e}")
        return {"valid": len(problems) == 0, "problems": problems}
    except Exception as e:
        return {"valid": False, "problems": [str(e)]}


# ===================================================================
# Tool Schemas — Qwen2.5 function calling format
# ===================================================================

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "remove_fg",
            "description": (
                "Remove a functional group from a molecule at atoms specified "
                "by their atom map numbers. Returns the edited SMILES."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "mapped_smiles": {
                        "type": "string",
                        "description": "SMILES with atom map numbers, e.g. '[CH3:1][OH:2]'"
                    },
                    "fg_name": {
                        "type": "string",
                        "description": "Functional group name, e.g. 'hydroxy', 'nitrile', 'chloro'"
                    },
                    "atom_map_nums": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "description": "Atom map numbers indicating where the FG sits"
                    }
                },
                "required": ["mapped_smiles", "fg_name", "atom_map_nums"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "add_fg",
            "description": (
                "Add a functional group to a molecule at a position specified "
                "by atom map numbers. Returns the edited SMILES."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "mapped_smiles": {
                        "type": "string",
                        "description": "SMILES with atom map numbers"
                    },
                    "fg_name": {
                        "type": "string",
                        "description": "Functional group name, e.g. 'hydroxy', 'amino', 'chloro'"
                    },
                    "atom_map_nums": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "description": "Atom map numbers where the FG should attach"
                    }
                },
                "required": ["mapped_smiles", "fg_name", "atom_map_nums"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_canonical",
            "description": (
                "Canonicalize a SMILES string, stripping atom maps. "
                "Useful as a KG retrieval key."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "smiles": {
                        "type": "string",
                        "description": "Any SMILES string"
                    }
                },
                "required": ["smiles"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "validate_molecule",
            "description": (
                "Check whether a SMILES string represents a valid molecule. "
                "Reports valence and kekulization problems."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "smiles": {
                        "type": "string",
                        "description": "SMILES string to validate"
                    }
                },
                "required": ["smiles"]
            }
        }
    },
]


# ===================================================================
# Dispatcher
# ===================================================================

def dispatch_tool_call(name: str, arguments: dict) -> dict:
    """Route a tool call to the corresponding function."""
    router = {
        "remove_fg": remove_fg,
        "add_fg": add_fg,
        "get_canonical": get_canonical,
        "validate_molecule": validate_molecule,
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
    import json as _json

    print("=" * 60)
    print("FG Edit Engine — Self-test")
    print("=" * 60)

    passed = 0
    failed = 0

    def _test(label, result, expect_success=True):
        global passed, failed
        ok = result.get("success", result.get("valid", False)) == expect_success
        status = "PASS" if ok else "FAIL"
        if ok:
            passed += 1
        else:
            failed += 1
        print(f"\n[{status}] {label}")
        print(f"  Result: {_json.dumps(result, indent=2)}")

    # Test 1: Remove -OH from ethanol  [CH3:1][CH2:2][OH:3]
    print("\n--- Test 1: Remove -OH from ethanol ---")
    r = remove_fg("[CH3:1][CH2:2][OH:3]", "hydroxy", [3])
    _test("Remove -OH from ethanol", r)

    # Test 2: Remove -Cl from chlorobenzene
    print("\n--- Test 2: Remove -Cl from chlorobenzene ---")
    r = remove_fg("[cH:1]1[cH:2][cH:3][c:4]([Cl:5])[cH:6][cH:7]1", "chloro", [5])
    _test("Remove -Cl from chlorobenzene", r)

    # Test 3: Add -OH to toluene at methyl carbon
    print("\n--- Test 3: Add -OH to toluene ---")
    r = add_fg("[CH3:1][c:2]1[cH:3][cH:4][cH:5][cH:6][cH:7]1", "hydroxy", [1])
    _test("Add -OH to toluene", r)

    # Test 4: Add -CN (nitrile) to benzene
    print("\n--- Test 4: Add -CN to benzene ---")
    r = add_fg("[cH:1]1[cH:2][cH:3][cH:4][cH:5][cH:6]1", "nitrile", [1])
    _test("Add -CN to benzene", r)

    # Test 5: Multi-step — remove -Br then add -NH2
    print("\n--- Test 5: Multi-step remove -Br, add -NH2 ---")
    r1 = remove_fg("[CH3:1][CH2:2][Br:3]", "bromo", [3])
    _test("Step 5a: Remove -Br from bromoethane", r1)
    if r1["success"]:
        # Re-map the result for add step (atom 2 is the attachment)
        intermediate = r1["edited_smiles"]
        # Parse and add map to the carbon that lost Br
        imol = Chem.MolFromSmiles(intermediate)
        if imol:
            rw = RWMol(imol)
            # The carbon that had Br should be idx ~1 in CC
            for a in rw.GetAtoms():
                a.SetAtomMapNum(a.GetIdx() + 1)
            mapped_inter = Chem.MolToSmiles(rw)
            r2 = add_fg(mapped_inter, "amino", [2])
            _test("Step 5b: Add -NH2 to ethane", r2)

    # Test 6: get_canonical
    print("\n--- Test 6: get_canonical ---")
    r = get_canonical("[CH3:1][OH:2]")
    _test("Canonicalize mapped ethanol", r)
    if r["success"]:
        assert r["canonical_smiles"] == "CO", f"Expected CO, got {r['canonical_smiles']}"
        print(f"  Canonical: {r['canonical_smiles']}")

    # Test 7: validate_molecule
    print("\n--- Test 7: validate_molecule ---")
    r = validate_molecule("CCO")
    _test("Validate ethanol", r, expect_success=True)

    r = validate_molecule("C(C)(C)(C)(C)(C)C")
    print(f"\n  Pentavalent carbon: {_json.dumps(r, indent=2)}")

    # Test 8: dispatch_tool_call routing
    print("\n--- Test 8: dispatch_tool_call ---")
    r = dispatch_tool_call("get_canonical", {"smiles": "c1ccccc1"})
    _test("Dispatch get_canonical", r)

    r = dispatch_tool_call("nonexistent_tool", {})
    print(f"\n  Unknown tool: {_json.dumps(r, indent=2)}")
    assert r.get("success") is False

    # Test 9: TOOL_SCHEMAS format check
    print("\n--- Test 9: TOOL_SCHEMAS format ---")
    assert isinstance(TOOL_SCHEMAS, list)
    assert len(TOOL_SCHEMAS) == 4
    for schema in TOOL_SCHEMAS:
        assert schema["type"] == "function"
        assert "name" in schema["function"]
        assert "parameters" in schema["function"]
    print("[PASS] TOOL_SCHEMAS has 4 valid entries")
    passed += 1

    print("\n" + "=" * 60)
    print(f"Results: {passed} passed, {failed} failed")
    print("=" * 60)
