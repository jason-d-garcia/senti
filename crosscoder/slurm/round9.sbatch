#!/bin/bash
#SBATCH --job-name=cc-round9
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --gpus=1
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
# Follows BYU_ORC_AGENTS.md. Round 9: graph Fourier transform of crosscoder codes (co-activation graph Laplacian).
D=$HOME/senti-cc/data; export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=8; P=$HOME/.conda/envs/senti-cc/bin/python; R=$D/runs/r4_artist
cd crosscoder
$P -u round4.py exp9 --acts $D/m4a_dedup/acts_dedup.npz --songs $D/m4a_full/acts_m4a_full_songs.csv --bert $D/va_model_state.bin \
  --out $D/results/round4/exp9_graph_fourier.json --pairs real_F4096:$R/cc_F4096_lam0.2_s0.pt songnull_F4096:$R/cc_songshuf_F4096_lam0.2_s0.pt
