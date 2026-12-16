#!/bin/bash
#SBATCH --job-name=cc-round8
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gpus=1
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
# Follows BYU_ORC_AGENTS.md. Round 8: remove emotion-word directions (vector projection) vs frequency split (DC/AC).
D=$HOME/senti-cc/data; export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=8 HF_HOME=$HOME/senti-cc/hf HF_HUB_OFFLINE=1
P=$HOME/.conda/envs/senti-cc/bin/python
cd crosscoder
$P -u round4.py exp8 --acts $D/m4a_dedup/acts_dedup.npz --songs $D/m4a_full/acts_m4a_full_songs.csv --cat-acts $D/acts_5s.npz \
  --bert $D/va_model_state.bin --out $D/results/round4/exp8_word_removal.json
