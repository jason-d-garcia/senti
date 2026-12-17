#!/bin/bash
#SBATCH --job-name=cc-round18
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x_%j.out
# Follows BYU_ORC_AGENTS.md. Round 18 (CPU): explaining song picks with named emotion directions.
D=$HOME/senti-cc/data; export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=8; P=$HOME/.conda/envs/senti-cc/bin/python
cd crosscoder
$P -u round4.py exp18 --acts $D/m4a_dedup/acts_dedup.npz --songs $D/m4a_full/acts_m4a_full_songs.csv --bert $D/va_model_state.bin \
  --tag-tsv $D/m4a_full/id_tags.tsv --meta-tsv $D/m4a_full/id_metadata.tsv --seeds-split 42 7 --n-queries 2000 --n-cases 15 \
  --out $D/results/round4/exp18_emotion_explanations.json
