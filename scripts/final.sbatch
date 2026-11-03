#!/bin/bash
#SBATCH --job-name=w7final
#SBATCH --partition=gpu1,gpu2,gpu6
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
# Runs the complete notebook ONCE, including the FINAL FID EVALUATION cell (after all training).
# Same GPU types (RTX 3090 / A10) and environment as the validation sweep.
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate ailab
cd "$HOME/ailab_w7/final"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; echo "node $(hostname)"
jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=python3 final_template.ipynb --output AILAB_w7_executed.ipynb
echo "=== end $(date) ==="
