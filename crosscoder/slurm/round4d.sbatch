#!/bin/bash
#SBATCH --job-name=cc-round4d
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
# Follows BYU_ORC_AGENTS.md. Round 4d (CPU): mood-pair CCA (identity-free shared subspace).
D=$HOME/senti-cc/data; export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=8; P=$HOME/.conda/envs/senti-cc/bin/python
cd crosscoder
$P -u round4.py exp4 --acts $D/m4a_dedup/acts_dedup.npz --songs $D/m4a_full/acts_m4a_full_songs.csv --cat-acts $D/acts_10s.npz \
  --cat-songs $D/songs.csv --study $D/senti_ratings.csv --bert $D/va_model_state.bin --out $D/results/round4/exp4.json \
  --settings genre_removed genre_energy_removed
