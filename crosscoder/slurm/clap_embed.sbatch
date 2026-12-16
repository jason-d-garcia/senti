#!/bin/bash
#SBATCH --job-name=cc-clap
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gpus=1
#SBATCH --time=03:00:00
#SBATCH --array=0-3
#SBATCH --output=logs/%x_%A_%a.out
# Follows BYU_ORC_AGENTS.md. CLAP embeddings of the Music4All 15k subset (4 shards).
export PYTHONNOUSERSITE=1 HF_HOME=$HOME/senti-cc/hf HF_HUB_OFFLINE=1; P=$HOME/.conda/envs/senti-cc/bin/python
cd crosscoder
$P -u extract_clap.py embed --sub $HOME/senti-cc/data/m4a ${LIMIT:+--limit $LIMIT} --shard $SLURM_ARRAY_TASK_ID --n-shards 4
