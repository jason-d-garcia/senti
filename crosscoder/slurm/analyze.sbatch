#!/bin/bash
#SBATCH --job-name=cc-analyze
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
# Follows BYU_ORC_AGENTS.md (repo top level). CPU only. Run from the repo root.
set -eo pipefail
D=$HOME/senti-cc/data; export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4; P=$HOME/.conda/envs/senti-cc/bin/python
cd crosscoder
for F in 4096 1024; do
  $P analyze.py --acts $D/acts_10s.npz --runs $D/runs/10s --songs $D/songs.csv --study $D/senti_ratings.csv --out $D/results/catalog_F${F} --F $F --lam 0.2
  $P analyze.py --acts $D/m4a/acts_m4a.npz --runs $D/runs/m4a --songs $D/m4a/songs.csv --out $D/results/m4a15k_F${F} --F $F --lam 0.2
done
