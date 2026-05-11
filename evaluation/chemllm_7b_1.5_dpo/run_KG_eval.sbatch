#!/bin/bash
#SBATCH --job-name=chemllm15-KG
#SBATCH --cluster=gpu
#SBATCH --partition=a100
#SBATCH --qos=gpu-a100-s
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --array=0-7
#SBATCH --output=evaluation/chemllm_7b_1.5_dpo/logs/KG_%A_%a.out
#SBATCH --error=evaluation/chemllm_7b_1.5_dpo/logs/KG_%A_%a.err
#SBATCH --account=cs2750_2025f

eval "$(/software/rhel9/manual/install/anaconda3/2025.7.0-2-Linux-x86_64/bin/conda shell.bash hook)"
conda activate chemllm

cd /ihome/cs2750_2025f/wel220/KGRXN_release

# Use shared HF cache on /ix (sbatch does NOT source ~/.bashrc, set explicitly)
export HF_HOME=/ix/cs2750_2025f/wel220/hf_home
export HF_HUB_ENABLE_HF_TRANSFER=1
if [[ -f "$HOME/.cache/huggingface/token" ]]; then export HF_TOKEN=$(cat "$HOME/.cache/huggingface/token"); fi
mkdir -p evaluation/chemllm_7b_1.5_dpo/logs

SCRIPTS=(
    "evaluation/chemllm_7b_1.5_dpo/chemllm_7b_1.5_dpo_KG_fg.py"
    "evaluation/chemllm_7b_1.5_dpo/chemllm_7b_1.5_dpo_KG_fg_ood.py"
    "evaluation/chemllm_7b_1.5_dpo/chemllm_7b_1.5_dpo_KG_rt.py"
    "evaluation/chemllm_7b_1.5_dpo/chemllm_7b_1.5_dpo_KG_rt_ood.py"
    "evaluation/chemllm_7b_1.5_dpo/chemllm_7b_1.5_dpo_KG_rp.py"
    "evaluation/chemllm_7b_1.5_dpo/chemllm_7b_1.5_dpo_KG_rp_ood.py"
    "evaluation/chemllm_7b_1.5_dpo/chemllm_7b_1.5_dpo_KG_reagent.py"
    "evaluation/chemllm_7b_1.5_dpo/chemllm_7b_1.5_dpo_KG_reagent_ood.py"
)

SCRIPT=${SCRIPTS[$SLURM_ARRAY_TASK_ID]}

echo "=== Task $SLURM_ARRAY_TASK_ID: $SCRIPT ==="
echo "Node: $(hostname), GPU: $CUDA_VISIBLE_DEVICES"
echo "Start: $(date)"

export CHEMLLM15_GPU=0
python $SCRIPT

echo "End: $(date)"
