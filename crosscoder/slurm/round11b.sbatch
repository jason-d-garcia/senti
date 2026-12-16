#!/bin/bash
#SBATCH --job-name=cc-round11b
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.out
# Follows BYU_ORC_AGENTS.md. Round 11 (CPU): LEACE emotion directions in depth (3 splits, genre-matched nulls,
# cross-model transfer, one-sided erasure, human study).
D=$HOME/senti-cc/data; export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=8; P=$HOME/.conda/envs/senti-cc/bin/python
cd crosscoder
$P -u round4.py exp11 --acts $D/m4a_dedup/acts_dedup.npz --songs $D/m4a_full/acts_m4a_full_songs.csv --bert $D/va_model_state.bin \
  --tags $D/m4a_full/emo_tags_year.csv --cat-acts $D/acts_10s.npz --cat-songs $D/songs.csv --study $D/senti_ratings.csv \
  --draws 5 --out $D/results/round4/exp11b_leace_decade_pop.json --match-by genre_decade_pop --seeds-split 42 7
