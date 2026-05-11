#!/bin/bash
#SBATCH --job-name=llama-eval
#SBATCH --cluster=gpu
#SBATCH --partition=a100
#SBATCH --qos=gpu-a100-s
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --array=0-7
#SBATCH --output=evaluation/llama3.1_8b/logs/eval_%A_%a.out
#SBATCH --error=evaluation/llama3.1_8b/logs/eval_%A_%a.err
#SBATCH --account=cs2750_2025f

# Initialize and activate conda environment
eval "$(/software/rhel9/manual/install/anaconda3/2025.7.0-2-Linux-x86_64/bin/conda shell.bash hook)"
conda activate KGRXN

cd /ihome/cs2750_2025f/wel220/KGRXN

# Map array task ID to script
SCRIPTS=(
    "evaluation/llama3.1_8b/llama3.1_8b_instruct_vanilla_rp.py"
    "evaluation/llama3.1_8b/llama3.1_8b_instruct_vanilla_rp_ood.py"
    "evaluation/llama3.1_8b/llama3.1_8b_instruct_KG_rp.py"
    "evaluation/llama3.1_8b/llama3.1_8b_instruct_KG_rp_ood.py"
    "evaluation/llama3.1_8b/llama3.1_8b_instruct_vanilla_reagent.py"
    "evaluation/llama3.1_8b/llama3.1_8b_instruct_vanilla_reagent_ood.py"
    "evaluation/llama3.1_8b/llama3.1_8b_instruct_KG_reagent.py"
    "evaluation/llama3.1_8b/llama3.1_8b_instruct_KG_reagent_ood.py"
)

SCRIPT=${SCRIPTS[$SLURM_ARRAY_TASK_ID]}

echo "=== Task $SLURM_ARRAY_TASK_ID: $SCRIPT ==="
echo "Node: $(hostname), GPU: $CUDA_VISIBLE_DEVICES"
echo "Start: $(date)"

export LLAMA_GPU=0
python $SCRIPT

echo "End: $(date)"
