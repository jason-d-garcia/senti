#!/bin/bash
#SBATCH --job-name=cc-round6
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
# Follows BYU_ORC_AGENTS.md. Round 6 (CPU): within-song time series and cross-spectral coherence of the shared
# mood-pair CCA variates on time-aligned catalogue clips (5 s windows, 2.5 s hop).
D=$HOME/senti-cc/data; export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=8; P=$HOME/.conda/envs/senti-cc/bin/python
cd crosscoder
$P -u round4.py exp6 --acts $D/m4a_dedup/acts_dedup.npz --songs $D/m4a_full/acts_m4a_full_songs.csv --cat-acts $D/acts_5s.npz \
  --bert $D/va_model_state.bin --out $D/results/round4/exp6_spectral.json
