#!/bin/bash
#SBATCH --job-name=cc-round23test
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gpus=1
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x_%j.out
# Follows BYU_ORC_AGENTS.md. Round 22: NLAE post-training by expert iteration toward MERT emotion directions, with controls.
D=$HOME/senti-cc/data; export PYTHONNOUSERSITE=1 HF_HOME=$HOME/senti-cc/hf HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8; P=$HOME/.conda/envs/senti-cc/bin/python
cd crosscoder
$P -u nlae_post.py --acts $D/m4a_dedup/acts_dedup.npz --songs $D/m4a_full/acts_m4a_full_songs.csv --tag-tsv $D/m4a_full/id_tags.tsv \
  --meta-tsv $D/m4a_full/id_metadata.tsv --tags $D/m4a_full/emo_tags_year.csv --adapter $D/results/round4/exp22_nlae_lm_adapter.pt --out $D/results/round4/exp23_test.json --rounds 1 --n-songs 64 --n-samples 2 --n-eval 64
