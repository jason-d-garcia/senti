#!/bin/bash
#SBATCH --job-name=cc-round21
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gpus=1
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x_%j.out
# Follows BYU_ORC_AGENTS.md. Round 21: bag-of-words natural-language autoencoder baseline on MERT (NLAE stage 2a).
D=$HOME/senti-cc/data; export PYTHONNOUSERSITE=1 HF_HOME=$HOME/senti-cc/hf HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8; P=$HOME/.conda/envs/senti-cc/bin/python
cd crosscoder
$P -u round4.py exp21 --acts $D/m4a_dedup/acts_dedup.npz --songs $D/m4a_full/acts_m4a_full_songs.csv --tag-tsv $D/m4a_full/id_tags.tsv \
  --tags $D/m4a_full/emo_tags_year.csv --seeds-split 2027 --out $D/results/round4/exp21_nlae_bow.json
