#!/bin/bash
#SBATCH --job-name=cc-sweep
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gpus=1
#SBATCH --time=03:00:00
#SBATCH --array=0-3
#SBATCH --output=logs/%x_%A_%a.out
# Follows BYU_ORC_AGENTS.md (repo top level). One array task per model kind; each runs its whole F x lambda grid
# in one allocation. CLIP=5 for the 5 s ablation. Run from the repo root: sbatch crosscoder/slurm/sweep.sbatch
set -euo pipefail
export CC=${CC:-$HOME/senti-cc/data} PYTHONNOUSERSITE=1; CLIP=${CLIP:-10}
module purge; module load miniforge3; eval "$(conda shell.bash hook)"; conda activate senti-cc
KINDS=(cc cc_shuffled sae_lyrics sae_audio); K=${KINDS[$SLURM_ARRAY_TASK_ID]}
cd crosscoder
srun python train.py --acts $CC/acts_${CLIP}s.npz --out $CC/runs/${CLIP}s --kinds $K \
    --feats ${FEATS:-512 1024 2048 4096} --lams ${LAMS:-0.02 0.05 0.1 0.2 0.5} --seeds ${SEEDS:-0} --epochs ${EPOCHS:-200}
