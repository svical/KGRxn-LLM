#!/usr/bin/env bash
#
# KGRxn one-click data annotation pipeline.
#
# Usage:
#   ./run_pipeline.sh <ord_input.json> [--limit N]
#
# By default every reaction in the input is annotated. Pass --limit N to
# restrict the number of reactions processed (useful for quick smoke tests).
#
# Examples:
#   ./run_pipeline.sh ord_search_results.json                # annotate all
#   ./run_pipeline.sh ord_search_results.json --limit 1000   # quick test
#
# Requirements:
#   - Python with RDKit installed
#   - Optional: cypher-shell + a running Neo4j instance to load the graph
#
set -euo pipefail

if [[ $# -lt 1 ]]; then
    echo "Usage: $0 <ord_input.json> [--limit N]"
    exit 1
fi

ORD_INPUT="$1"
shift
EXTRA_ARGS=("$@")

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
UTIL_DIR="${ROOT_DIR}/util"
CSV_DIR="${ROOT_DIR}/csvfile"
CYPHER_DIR="${ROOT_DIR}/cypher_files"

mkdir -p "${CSV_DIR}" "${CYPHER_DIR}"

run_step() {
    local name="$1"
    shift
    echo ""
    echo "===== ${name} ====="
    python "$@"
}

run_step "Step 1: Convert ORD JSON to CSVs" \
    "${UTIL_DIR}/convert_csv.py" --in "${ORD_INPUT}" --outdir "${CSV_DIR}" "${EXTRA_ARGS[@]}"

run_step "Step 2: Detect functional groups" \
    "${UTIL_DIR}/get_function_group.py"

run_step "Step 3: Annotate reaction types" \
    "${UTIL_DIR}/annotate_reaction_types.py"

run_step "Step 4: Filter participants by reaction" \
    "${UTIL_DIR}/filter_participants_by_reaction.py"

run_step "Step 5: Filter reactions by group" \
    "${UTIL_DIR}/filter_reactions_by_group.py"

run_step "Step 6: Mark solvents" \
    "${UTIL_DIR}/mark_solvents.py"

run_step "Step 7: Generate molecule + FG Cypher" \
    "${UTIL_DIR}/generate_cypher.py"

run_step "Step 8: Generate reaction-type graph Cypher" \
    "${UTIL_DIR}/generate_reaction_type_graph.py"

run_step "Step 9: Generate reaction nodes Cypher" \
    "${UTIL_DIR}/generate_reaction_nodes.py"

run_step "Step 10: Update functional group descriptions" \
    "${UTIL_DIR}/update_functional_group_descriptions.py"

run_step "Step 11: Load MoleculeNet properties" \
    "${UTIL_DIR}/load_moleculenet_properties.py"

echo ""
echo "===== Pipeline complete ====="
echo "CSV outputs:    ${CSV_DIR}"
echo "Cypher outputs: ${CYPHER_DIR}"
echo ""
echo "To load into Neo4j:"
echo "  cat ${CYPHER_DIR}/*.cypher | cypher-shell -u neo4j -p <password>"
