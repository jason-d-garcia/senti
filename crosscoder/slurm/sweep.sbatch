#!/bin/bash
#SBATCH --job-name=cc-sweep
#SBATCH --array=0-3
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=%x_%A_%a.log
# One array task per model kind, all on the 10 s clips. CLIP=5 for the 5 s ablation.
# sbatch [--account=ACCOUNT] [--partition=PART] crosscoder/slurm/sweep.sbatch   (from the repo root)
set -euo pipefail
export CC=${CC:-$HOME/compute/senti_cc}; CLIP=${CLIP:-10}
source $CC/venv/bin/activate
KINDS=(cc cc_shuffled sae_lyrics sae_audio); K=${KINDS[$SLURM_ARRAY_TASK_ID]}
cd crosscoder
python train.py --acts $CC/acts_${CLIP}s.npz --out $CC/runs/${CLIP}s --kinds $K \
    --feats 512 1024 2048 4096 --lams ${LAMS:-0.02 0.05 0.1 0.2 0.5} --seeds ${SEEDS:-0}
