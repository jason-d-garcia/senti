#!/bin/bash
#SBATCH --job-name=cc-round19
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.out
# Follows BYU_ORC_AGENTS.md. Round 19 (CPU): frozen confirmatory checks from the independent review.
D=$HOME/senti-cc/data; export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=8; P=$HOME/.conda/envs/senti-cc/bin/python
cd crosscoder
$P -u round4.py exp19 --acts $D/m4a_dedup/acts_dedup.npz --songs $D/m4a_full/acts_m4a_full_songs.csv --bert $D/va_model_state.bin \
  --tags $D/m4a_full/emo_tags_year.csv --cat-acts $D/acts_10s.npz --cat-songs $D/songs.csv --study $D/senti_ratings.csv \
  --seeds-split 2027 42 --draws 50 --out $D/results/round4/exp19_confirmatory.json
