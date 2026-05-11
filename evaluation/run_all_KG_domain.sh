#!/usr/bin/env bash
#
# Submit KG-augmented evaluation arrays for all 5 domain models.
#
# Each model becomes a Slurm array job with 8 tasks (4 tasks x 2 splits).
# Slurm scheduler decides concurrency based on fairshare. Total jobs queued: 40.
#
# Usage:
#   bash evaluation/run_all_KG_domain.sh
#
# Optional env:
#   MAX_CONCURRENT=N    # cap concurrent tasks per model array (default: unlimited)
#                       # e.g. MAX_CONCURRENT=4 yields up to 4*5=20 GPUs in flight
#
# After submission:
#   squeue -M gpu -u $USER       # check queued/running tasks
#   ls evaluation/*/logs/        # tail per-task .out files
#   ls evaluation/*/results/     # final txt results
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

MODELS=(
    "chemllm_7b"
    "chemllm_7b_1.5_dpo"
    "chemdfm"
    "nach0_base"
    "llamsmol_mistral_7b"
)

ARRAY_FLAG=""
if [[ -n "${MAX_CONCURRENT:-}" ]]; then
    ARRAY_FLAG="--array=0-7%${MAX_CONCURRENT}"
fi

JOB_IDS=()
for model in "${MODELS[@]}"; do
    sbatch_file="evaluation/${model}/run_KG_eval.sbatch"
    if [[ ! -f "$sbatch_file" ]]; then
        echo "[WARN] missing $sbatch_file, skipping"
        continue
    fi

    # Submit; capture job id
    if [[ -n "$ARRAY_FLAG" ]]; then
        out=$(sbatch $ARRAY_FLAG "$sbatch_file")
    else
        out=$(sbatch "$sbatch_file")
    fi
    echo "$out  ($model)"
    # "Submitted batch job <id> on cluster gpu" — capture id
    jid=$(echo "$out" | grep -oE '[0-9]+' | head -1 || true)
    [[ -n "$jid" ]] && JOB_IDS+=("$jid")
done

echo ""
echo "=== Submitted ${#JOB_IDS[@]} array jobs (40 tasks total) ==="
echo "Job IDs: ${JOB_IDS[*]}"
echo ""
echo "Track progress with:"
echo "  squeue -M gpu -u \$USER"
echo "  squeue -M gpu -u \$USER -t RUNNING"
echo ""
echo "Cancel everything if needed:"
echo "  scancel --cluster=gpu ${JOB_IDS[*]}"
