#!/bin/bash
#SBATCH --job-name=chemllm15-eval
#SBATCH --cluster=gpu
#SBATCH --partition=a100
#SBATCH --qos=gpu-a100-s
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --array=0-7
#SBATCH --output=evaluation/chemllm_7b_1.5_dpo/logs/eval_%A_%a.out
#SBATCH --error=evaluation/chemllm_7b_1.5_dpo/logs/eval_%A_%a.err
#SBATCH --account=cs2750_2025f

# Initialize and activate conda environment
eval "$(/software/rhel9/manual/install/anaconda3/2025.7.0-2-Linux-x86_64/bin/conda shell.bash hook)"
conda activate chemllm

cd /ihome/cs2750_2025f/wel220/KGRXN

# Map array task ID to script
SCRIPTS=(
    "evaluation/chemllm_7b_1.5_dpo/chemllm_7b_1.5_dpo_vanilla_fg.py"
    "evaluation/chemllm_7b_1.5_dpo/chemllm_7b_1.5_dpo_vanilla_fg_ood.py"
    "evaluation/chemllm_7b_1.5_dpo/chemllm_7b_1.5_dpo_vanilla_rt.py"
    "evaluation/chemllm_7b_1.5_dpo/chemllm_7b_1.5_dpo_vanilla_rt_ood.py"
    "evaluation/chemllm_7b_1.5_dpo/chemllm_7b_1.5_dpo_vanilla_rp.py"
    "evaluation/chemllm_7b_1.5_dpo/chemllm_7b_1.5_dpo_vanilla_rp_ood.py"
    "evaluation/chemllm_7b_1.5_dpo/chemllm_7b_1.5_dpo_vanilla_reagent.py"
    "evaluation/chemllm_7b_1.5_dpo/chemllm_7b_1.5_dpo_vanilla_reagent_ood.py"
)

SCRIPT=${SCRIPTS[$SLURM_ARRAY_TASK_ID]}

echo "=== Task $SLURM_ARRAY_TASK_ID: $SCRIPT ==="
echo "Node: $(hostname), GPU: $CUDA_VISIBLE_DEVICES"
echo "Start: $(date)"

export CHEMLLM15_GPU=0
python $SCRIPT

echo "End: $(date)"
