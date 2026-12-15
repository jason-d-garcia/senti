#!/bin/bash
#SBATCH --job-name=m4a-extract
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --gpus=1
#SBATCH --time=01:00:00
#SBATCH --array=0-3
#SBATCH --output=logs/%x_%A_%a.out
# Follows BYU_ORC_AGENTS.md (repo top level). No partition on purpose. Run from the repo root:
#   sbatch crosscoder/slurm/extract.sbatch          (test first: sbatch --array=0 --export=ALL,LIMIT=20 --time=00:20:00 ...)
set -euo pipefail
export CCDATA=${CCDATA:-$HOME/senti-cc/data} PYTHONNOUSERSITE=1 HF_HOME=$HOME/senti-cc/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
type module >/dev/null 2>&1 || { set +u; source /etc/profile; set -u; }   # module() is missing when sbatch is run from a non-login shell
module purge; module load miniforge3; eval "$(conda shell.bash hook)"; conda activate senti-cc
which python; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
/apps/slurm/latest/bin/srun python crosscoder/extract_m4a.py embed --sub ${SUB:-$CCDATA/m4a} --bert $CCDATA/va_model_state.bin \
    --shard $SLURM_ARRAY_TASK_ID --n-shards ${NSHARDS:-4} --limit ${LIMIT:-0}
