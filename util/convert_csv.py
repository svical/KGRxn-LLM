#!/usr/bin/env python3
import json, os, sys, argparse, hashlib
from typing import Dict, Any, Iterable, List, Optional, Tuple, Set
from collections import defaultdict
import csv

# Optional RDKit canonicalization
try:
    from rdkit import Chem
    RDKit_AVAILABLE = True
except Exception:
    RDKit_AVAILABLE = False

# ----------------------------
# Helpers
# ----------------------------
print(RDKit_AVAILABLE)
def _iter_reactions_from_obj(obj: Any) -> Iterable[Dict[str, Any]]:
    """
    Normalize different ORD payload shapes into flat reaction dicts.
    Accepts either a single reaction object or a dataset object with a
    top-level "reactions" list.
    """
    if not isinstance(obj, dict):
        return
    reactions = obj.get("reactions")
    if isinstance(reactions, list):
        for rxn in reactions:
            if isinstance(rxn, dict):
                yield rxn
    else:
        yield obj


def load_reactions(path: str) -> Iterable[Dict[str, Any]]:
    """
    Accepts:
      - JSONL: one JSON object per line
      - JSON array file: [ {...}, {...} ]
      - Single JSON object
    Yields reaction dicts.
    """
    with open(path, "r", encoding="utf-8") as f:
        first = f.read(1)
        if not first:
            return
        f.seek(0)
        if first == "{":
            # single JSON object
            obj = json.load(f)
            yield from _iter_reactions_from_obj(obj)
        else:
            text = f.read().strip()
            if text.startswith("["):
                # JSON array
                arr = json.loads(text)
                for obj in arr:
                    yield from _iter_reactions_from_obj(obj)
            else:
                # JSONL
                f.seek(0)
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    yield from _iter_reactions_from_obj(obj)

def first_nonempty(*vals):
    for v in vals:
        if v is not None and v != "":
            return v
    return None

def canonical_smiles(smiles: str) -> str:
    """
    Return canonical SMILES using RDKit if available, otherwise return the given SMILES.
    """
    if not smiles:
        return smiles
    if RDKit_AVAILABLE:
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is not None:
                return Chem.MolToSmiles(mol, canonical=True)
        except Exception:
            pass
    return smiles

def mol_uid(smiles: str) -> str:
    """
    Stable molecule ID based on canonical SMILES hash (sha1). Works for KG node id.
    """
    can = canonical_smiles(smiles or "")
    h = hashlib.sha1(can.encode("utf-8")).hexdigest()[:16]
    return f"mol-{h}"

def get_identifier_value(identifiers: List[Dict[str, Any]], preferred=("SMILES","InChI","NAME")) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """
    From a list like [{"type":"SMILES","value":"..."}], pick SMILES/InChI/NAME if present.
    Returns (smiles, inchi, name).
    """
    smi = None; inchi = None; name = None
    for ident in identifiers or []:
        t = (ident.get("type") or "").upper()
        v = ident.get("value") or ""
        if t == "SMILES" and not smi:
            smi = v
        elif t == "INCHI" and not inchi:
            inchi = v
        elif t in ("NAME","IUPAC_NAME","COMMON_NAME") and not name:
            name = v
    return smi, inchi, name

def get_reaction_smiles(identifiers: List[Dict[str, Any]]) -> Tuple[Optional[str], Optional[bool]]:
    """
    Return REACTION_SMILES value and isMapped flag if present.
    """
    for ident in identifiers or []:
        if (ident.get("type") or "").upper() == "REACTION_SMILES":
            return ident.get("value"), bool(ident.get("isMapped"))
    return None, None

# ----------------------------
# Extraction
# ----------------------------
def extract_inputs(reaction: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Returns a flat list of component dicts:
      {
        'role': 'REACTANT' | 'SOLVENT' | ...,
        'smiles': '...',
        'inchi': '...',
        'name': '...',
        'source_group': '<inputs key such as from_reaction_smiles>',
        'component_index': int
      }
    """
    results = []
    inputs = reaction.get("inputs") or {}
    for group_key, group in inputs.items():
        comps = (group or {}).get("components") or []
        for i, comp in enumerate(comps):
            smi, inchi, name = get_identifier_value(comp.get("identifiers") or [])
            role = comp.get("reactionRole") or "REACTANT"
            results.append({
                "role": role,
                "smiles": smi,
                "inchi": inchi,
                "name": name,
                "source_group": group_key,
                "component_index": i,
            })
    return results

def extract_products(reaction: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Returns a flat list of product dicts across outcomes:
      {
        'role': 'PRODUCT',
        'smiles': '...',
        'inchi': '...',
        'name': '...',
        'outcome_index': int,
        'product_index': int
      }
    """
    out = []
    outcomes = reaction.get("outcomes") or []
    for oi, outcome in enumerate(outcomes):
        for pi, prod in enumerate((outcome or {}).get("products") or []):
            smi, inchi, name = get_identifier_value(prod.get("identifiers") or [])
            out.append({
                "role": "PRODUCT",
                "smiles": smi,
                "inchi": inchi,
                "name": name,
                "outcome_index": oi,
                "product_index": pi,
            })
    return out

# ----------------------------
# Main pipeline
# ----------------------------
def main():
    ap = argparse.ArgumentParser(description="Extract molecules and reaction equations from ORD JSON into CSVs.")
    ap.add_argument("--in", dest="infile", required=True, help="Input file: JSON, JSONL, or JSON array.")
    ap.add_argument("--outdir", required=True, help="Output directory.")
    ap.add_argument("--limit", type=int, default=None, help="Maximum number of reactions to process (default: no limit, process all).")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    # CSV writers
    reactions_f = open(os.path.join(args.outdir, "reactions.csv"), "w", newline="", encoding="utf-8")
    molecules_f = open(os.path.join(args.outdir, "molecules.csv"), "w", newline="", encoding="utf-8")
    participants_f = open(os.path.join(args.outdir, "reaction_participants.csv"), "w", newline="", encoding="utf-8")

    reactions_w = csv.writer(reactions_f)
    molecules_w = csv.writer(molecules_f)
    participants_w = csv.writer(participants_f)

    reactions_w.writerow(["reaction_id", "doi", "reaction_smiles", "is_mapped"])
    molecules_w.writerow(["molecule_id", "smiles_canonical", "smiles_raw", "inchi", "name"])
    participants_w.writerow([
        "reaction_id", "molecule_id", "role",
        "participant_type",      # 'INPUT' or 'PRODUCT'
        "source_group",          # inputs group key for inputs
        "component_index",       # for inputs
        "outcome_index",         # for products
        "product_index"          # for products
    ])

    # global molecule index to avoid duplicates
    seen_mols: Set[str] = set()  # molecule_id set

    # process reactions
    count = 0
    for rxn in load_reactions(args.infile):
        if args.limit and count >= args.limit:
            break  # stop after reaching the limit
        reaction_id = rxn.get("reactionId") or ""
        doi = None
        prov = rxn.get("provenance") or {}
        doi = prov.get("doi")

        rxn_smiles, is_mapped = get_reaction_smiles(rxn.get("identifiers") or [])
        reactions_w.writerow([reaction_id, doi or "", rxn_smiles or "", str(bool(is_mapped))])

        # INPUT PARTICIPANTS
        for comp in extract_inputs(rxn):
            smi_raw = comp["smiles"] or ""
            smi_can = canonical_smiles(smi_raw)
            mid = mol_uid(smi_can)
            if mid not in seen_mols:
                molecules_w.writerow([mid, smi_can, smi_raw, comp["inchi"] or "", comp["name"] or ""])
                seen_mols.add(mid)

            participants_w.writerow([
                reaction_id, mid, comp["role"] or "REACTANT",
                "INPUT",
                comp.get("source_group") or "",
                comp.get("component_index") if comp.get("component_index") is not None else "",
                "", ""  # outcome/product indices empty for inputs
            ])

        # PRODUCT PARTICIPANTS
        for prod in extract_products(rxn):
            smi_raw = prod["smiles"] or ""
            smi_can = canonical_smiles(smi_raw)
            mid = mol_uid(smi_can)
            if mid not in seen_mols:
                molecules_w.writerow([mid, smi_can, smi_raw, prod["inchi"] or "", prod["name"] or ""])
                seen_mols.add(mid)

            participants_w.writerow([
                reaction_id, mid, "PRODUCT",
                "PRODUCT",
                "", "",  # no source_group/component_index for products
                prod.get("outcome_index") if prod.get("outcome_index") is not None else "",
                prod.get("product_index") if prod.get("product_index") is not None else "",
            ])

        count += 1

    reactions_f.close()
    molecules_f.close()
    participants_f.close()

    print(f"[OK] Wrote:\n- {os.path.join(args.outdir, 'reactions.csv')}\n- {os.path.join(args.outdir, 'molecules.csv')}\n- {os.path.join(args.outdir, 'reaction_participants.csv')}")

if __name__ == "__main__":
    main()
