"""
Step 11: Load MoleculeNet molecular property data into the knowledge graph.

Downloads the 10 MoleculeNet datasets used by FGBench, canonicalizes SMILES,
computes mol_uid, and generates Cypher statements to create:
  - Molecule nodes (MERGE, won't duplicate existing ones)
  - PropertyTask nodes (dataset + task name + type)
  - HAS_PROPERTY edges (molecule -> property task, with value)

Also exports a CSV file (csvfile/molecule_properties.csv) for offline use.

Usage:
    python 11load_moleculenet_properties.py
"""

import csv
import hashlib
import math
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

BASE_DIR = Path(__file__).resolve().parent
CSV_OUT = BASE_DIR / "csvfile" / "molecule_properties.csv"
CYPHER_OUT = BASE_DIR / "cypher_files" / "molecule_properties.cypher"

# ── mol_uid: same logic as 1convertcsv.py ──────────────────────────────────

try:
    from rdkit import Chem

    def canonical_smiles(smiles: str) -> str:
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is not None:
                return Chem.MolToSmiles(mol)
        except Exception:
            pass
        return smiles
except ImportError:
    def canonical_smiles(smiles: str) -> str:
        return smiles


def mol_uid(smiles: str) -> str:
    can = canonical_smiles(smiles or "")
    h = hashlib.sha1(can.encode("utf-8")).hexdigest()[:16]
    return f"mol-{h}"


def cypher_string(value: str) -> str:
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


# ── FGBench task name mappings ──────────────────────────────────────────────
# DeepChem task name -> FGBench human-readable task name

REGRESSION_DATASETS: Dict[str, Tuple[str, List[str], List[str]]] = {
    # dataset_key: (deepchem_loader_name, deepchem_task_names, fgbench_task_names)
    "esol": ("load_delaney",
             ["measured log solubility in mols per litre"],
             ["log-scale water solubility in mols per litre"]),
    "lipo": ("load_lipo",
             ["exp"],
             ["octanol/water distribution coefficient (logD at pH 7.4)"]),
    "freesolv": ("load_freesolv",
                 ["y"],
                 ["hydration free energy in water"]),
    "qm9": ("load_qm9",
            ["mu", "alpha", "homo", "lumo", "gap", "r2", "zpve", "cv",
             "u0", "u298", "h298", "g298"],
            ["Dipole moment (unit: D)",
             "Isotropic polarizability (unit: Bohr^3)",
             "Highest occupied molecular orbital energy (unit: Hartree)",
             "Lowest unoccupied molecular orbital energy (unit: Hartree)",
             "Gap between HOMO and LUMO (unit: Hartree)",
             "Electronic spatial extent (unit: Bohr^2)",
             "Zero point vibrational energy (unit: Hartree)",
             "Heat capavity at 298.15K (unit: cal/(mol*K))",
             "Internal energy at 0K (unit: Hartree)",
             "Internal energy at 298.15K (unit: Hartree)",
             "Enthalpy at 298.15K (unit: Hartree)",
             "Free energy at 298.15K (unit: Hartree)"]),
}

CLASSIFICATION_DATASETS: Dict[str, Tuple[str, List[str], List[str]]] = {
    "hiv": ("load_hiv",
            ["HIV_active"],
            ["HIV inhibitory activity"]),
    "bace": ("load_bace_classification",
             ["Class"],
             ["human β-secretase 1 (BACE-1) inhibitory activity"]),
    "bbbp": ("load_bbbp",
             ["p_np"],
             ["blood-brain barrier penetration"]),
    "tox21": ("load_tox21",
              ["NR-AR", "NR-AR-LBD", "NR-AhR", "NR-Aromatase",
               "NR-ER", "NR-ER-LBD", "NR-PPAR-gamma",
               "SR-ARE", "SR-ATAD5", "SR-HSE", "SR-MMP", "SR-p53"],
              ["Androgen receptor pathway activation",
               "Androgen receptor ligand-binding domain activation",
               "Aryl hydrocarbon receptor activation",
               "Inhibition of aromatase enzyme",
               "Estrogen receptor pathway activation",
               "Estrogen receptor ligand-binding domain activation",
               "Activation of peroxisome proliferator-activated receptor gamma",
               "Activation of antioxidant response element signaling",
               "Activation of ATAD5-mediated DNA damage response",
               "Activation of heat shock factor response element signaling",
               "Disruption of mitochondrial membrane potential",
               "Activation of p53 tumor suppressor pathway"]),
    "sider": ("load_sider",
              ["Hepatobiliary disorders",
               "Metabolism and nutrition disorders",
               "Product issues",
               "Eye disorders",
               "Investigations",
               "Musculoskeletal and connective tissue disorders",
               "Gastrointestinal disorders",
               "Social circumstances",
               "Immune system disorders",
               "Reproductive system and breast disorders",
               "Neoplasms benign, malignant and unspecified (incl cysts and polyps)",
               "General disorders and administration site conditions",
               "Endocrine disorders",
               "Surgical and medical procedures",
               "Vascular disorders",
               "Blood and lymphatic system disorders",
               "Skin and subcutaneous tissue disorders",
               "Congenital, familial and genetic disorders",
               "Infections and infestations",
               "Respiratory, thoracic and mediastinal disorders",
               "Psychiatric disorders",
               "Renal and urinary disorders",
               "Pregnancy, puerperium and perinatal conditions",
               "Ear and labyrinth disorders",
               "Cardiac disorders",
               "Nervous system disorders",
               "Injury, poisoning and procedural complications"],
              ["Cause liver and bile system disorders",
               "Cause metabolic and nutritional disorders",
               "Cause product-related issues",
               "Cause eye disorders",
               "Cause abnormal medical test results",
               "Cause muscle, bone, and connective tissue disorders",
               "Cause gastrointestinal disorders",
               "Cause adverse social circumstances",
               "Cause immune system disorders",
               "Cause reproductive system and breast disorders",
               "Cause tumors and abnormal growths (benign, malignant, or unspecified)",
               "Cause general disorders and administration site conditions",
               "Cause endocrine (hormonal) disorders",
               "Cause complications from surgical and medical procedures",
               "Cause vascular (blood vessel) disorders",
               "Cause blood and lymphatic system disorders",
               "Cause skin and subcutaneous tissue disorders",
               "Cause congenital, familial, and genetic disorders",
               "Cause infections and infestations",
               "Cause respiratory and chest disorders",
               "Cause psychiatric disorders",
               "Cause renal and urinary system disorders",
               "Cause complications during pregnancy, childbirth, or perinatal period",
               "Cause ear and balance disorders",
               "Cause cardiac disorders",
               "Cause nervous system disorders",
               "Cause injury, poisoning, and procedural complications"]),
    "clintox": ("load_clintox",
                ["FDA_APPROVED", "CT_TOX"],
                ["drugs approved by the FDA and passed clinical trials",
                 "clinical trial toxicity"]),
}


def load_dataset(loader_name: str) -> Optional[Tuple]:
    """Load a MoleculeNet dataset via DeepChem."""
    import deepchem as dc
    loader_fn = getattr(dc.molnet, loader_name)
    tasks, datasets, _ = loader_fn(featurizer=dc.feat.DummyFeaturizer(), splitter=None)
    return tasks, datasets[0]


SKIP_DATASETS = {"qm9"}  # too large for free Neo4j (131K molecules)

# Optional Neo4j node-count cap. Set NODE_BUDGET to a positive integer (or via the
# KGRXN_NODE_BUDGET env var) to cap how many new Molecule nodes are added — useful
# only when targeting Neo4j Aura free tier (~200k node limit). Default: no cap,
# load every molecule from every dataset.
NODE_BUDGET: Optional[int] = None
_env_budget = os.environ.get("KGRXN_NODE_BUDGET")
if _env_budget and _env_budget.isdigit() and int(_env_budget) > 0:
    NODE_BUDGET = int(_env_budget)


def process_all() -> Tuple[List[dict], List[str]]:
    """Process all datasets, return (rows_for_csv, cypher_statements)."""
    rows: List[dict] = []
    cypher: List[str] = []
    seen_molecules: set = set()
    seen_tasks: set = set()
    new_node_count = 0

    all_datasets = {}
    for key, (loader, dc_tasks, fg_tasks) in REGRESSION_DATASETS.items():
        if key in SKIP_DATASETS:
            continue
        all_datasets[key] = (loader, dc_tasks, fg_tasks, "regression")
    for key, (loader, dc_tasks, fg_tasks) in CLASSIFICATION_DATASETS.items():
        if key in SKIP_DATASETS:
            continue
        all_datasets[key] = (loader, dc_tasks, fg_tasks, "classification")

    for ds_key, (loader_name, dc_task_names, fg_task_names, prop_type) in all_datasets.items():
        print(f"Loading {ds_key} ({loader_name})...")
        import time
        t0 = time.time()
        try:
            dc_tasks, dataset = load_dataset(loader_name)
        except Exception as e:
            print(f"  ERROR loading {ds_key}: {e}")
            continue
        t_load = time.time() - t0
        print(f"  download+load: {t_load:.1f}s")

        t1 = time.time()
        # Build dc_task_name -> index mapping
        task_idx_map = {t: i for i, t in enumerate(dc_tasks)}

        n_mols = len(dataset)
        n_props = 0

        for mol_i in range(n_mols):
            smiles_raw = str(dataset.ids[mol_i]).strip()
            if not smiles_raw:
                continue

            can = canonical_smiles(smiles_raw)
            mid = mol_uid(smiles_raw)

            # MERGE Molecule node (only once per molecule)
            if mid not in seen_molecules:
                if NODE_BUDGET is not None and new_node_count >= NODE_BUDGET:
                    print(f"  WARNING: node budget exhausted ({new_node_count} new nodes), stopping {ds_key}")
                    break
                seen_molecules.add(mid)
                new_node_count += 1
                cypher.append(
                    f"MERGE (m:Molecule {{molecule_id: {cypher_string(mid)}}}) "
                    f"SET m.smiles_canonical = {cypher_string(can)};"
                )

            for dc_tname, fg_tname in zip(dc_task_names, fg_task_names):
                idx = task_idx_map.get(dc_tname)
                if idx is None:
                    continue

                val = dataset.y[mol_i, idx]
                if val is None or (isinstance(val, float) and math.isnan(val)):
                    continue
                if isinstance(val, np.floating) and np.isnan(val):
                    continue

                val_float = float(val)

                # Create PropertyTask node (once per task)
                task_key = f"{ds_key}|{fg_tname}"
                if task_key not in seen_tasks:
                    seen_tasks.add(task_key)
                    new_node_count += 1
                    cypher.append(
                        f"MERGE (pt:PropertyTask {{name: {cypher_string(fg_tname)}, "
                        f"dataset: {cypher_string(ds_key)}}}) "
                        f"SET pt.type = {cypher_string(prop_type)};"
                    )

                # Create HAS_PROPERTY edge with value
                cypher.append(
                    f"MATCH (m:Molecule {{molecule_id: {cypher_string(mid)}}}) "
                    f"MATCH (pt:PropertyTask {{name: {cypher_string(fg_tname)}, "
                    f"dataset: {cypher_string(ds_key)}}}) "
                    f"MERGE (m)-[r:HAS_PROPERTY]->(pt) "
                    f"SET r.value = {val_float};"
                )

                rows.append({
                    "molecule_id": mid,
                    "smiles_canonical": can,
                    "dataset": ds_key,
                    "task_name": fg_tname,
                    "property_type": prop_type,
                    "value": val_float,
                })
                n_props += 1

        t_proc = time.time() - t1
        print(f"  {ds_key}: {n_mols} molecules, {n_props} property values, process: {t_proc:.1f}s")
        if NODE_BUDGET is not None:
            print(f"  cumulative new nodes: {new_node_count} / {NODE_BUDGET} budget")
        else:
            print(f"  cumulative new nodes: {new_node_count} (no cap)")

    return rows, cypher


def main():
    rows, cypher = process_all()

    # Write CSV
    CSV_OUT.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["molecule_id", "smiles_canonical", "dataset", "task_name",
                  "property_type", "value"]
    with CSV_OUT.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nWrote {len(rows)} rows to {CSV_OUT}")

    # Write Cypher
    CYPHER_OUT.parent.mkdir(parents=True, exist_ok=True)
    CYPHER_OUT.write_text("\n".join(cypher) + "\n", encoding="utf-8")
    print(f"Wrote {len(cypher)} Cypher statements to {CYPHER_OUT}")


if __name__ == "__main__":
    main()
