#!/bin/bash
#SBATCH --job-name=cc-round7b
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
# Follows BYU_ORC_AGENTS.md. Round 7 (CPU): TopK SAE inside the shared CCA space; genre centroids as sparse compositions of atoms.
D=$HOME/senti-cc/data; export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=8; P=$HOME/.conda/envs/senti-cc/bin/python
cd crosscoder
$P -u round4.py exp7 --acts $D/m4a_dedup/acts_dedup.npz --songs $D/m4a_full/acts_m4a_full_songs.csv  \
  --bert $D/va_model_state.bin --out $D/results/round4/exp7b_moodpair_sae.json --moodpair-space --dshared 16
