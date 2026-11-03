#!/bin/bash
#SBATCH --job-name=w7fidnoise
#SBATCH --partition=gpu1,gpu2,gpu6
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
# 5k-vs-5k FID spread over real subsets and noise seeds (outside the FINAL reference subset), final Generator.
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate ailab
cd "$HOME/ailab_w7"
nvidia-smi --query-gpu=name --format=csv,noheader
python fid_noise.py final/DCGAN_final.pth
