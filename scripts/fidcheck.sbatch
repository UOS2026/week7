#!/bin/bash
#SBATCH --job-name=w7fidchk
#SBATCH --partition=gpu1,gpu2,gpu6
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
# Validation-FID dtype check (float32 vs float64 Inception) on saved sweep Generators.
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate ailab
cd "$HOME/ailab_w7"
nvidia-smi --query-gpu=name --format=csv,noheader
python fid_dtype_check.py results/s1_base_G.pt results/s1_g2_G.pt results/s1_linear_G.pt
