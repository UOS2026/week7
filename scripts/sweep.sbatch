#!/bin/bash
#SBATCH --job-name=w7sweep
#SBATCH --partition=gpu1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
# Validation-only DCGAN sweep: PARALLEL kernels share one GPU (each keeps the 2.5 GB uint8
# CelebA tensor on the GPU). Never runs the FINAL FID cell (see sweep.py).
# Usage: CONFIGS=configs_s1a.json PARALLEL=3 sbatch sweep.sbatch
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate ailab
cd "$HOME/ailab_w7"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; echo "node $(hostname)"
python sweep.py "${CONFIGS:-configs_smoke.json}" "${PARALLEL:-3}"
echo "=== end $(date) ==="
