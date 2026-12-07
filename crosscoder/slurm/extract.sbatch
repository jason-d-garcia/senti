#!/bin/bash
#SBATCH --job-name=cc-extract
#SBATCH --array=0-3
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=%x_%A_%a.log
# sbatch [--account=ACCOUNT] [--partition=PART] crosscoder/slurm/extract.sbatch   (from the repo root)
set -euo pipefail
export CC=${CC:-$HOME/compute/senti_cc} HF_HOME=${CC:-$HOME/compute/senti_cc}/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
source $CC/venv/bin/activate
python crosscoder/extract.py embed --out $CC --bert $CC/va_model_state.bin --shard $SLURM_ARRAY_TASK_ID --n-shards 4
