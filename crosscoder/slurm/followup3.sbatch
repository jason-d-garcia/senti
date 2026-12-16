#!/bin/bash
#SBATCH --job-name=cc-follow3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=80G
#SBATCH --gpus=1
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.out
# Follows BYU_ORC_AGENTS.md. Stacking on the deduplicated level-1 crosscoder (runs/dedup, F4096 lam0.2):
# (1) level-2 crosscoder whose inputs are level-1 lyrics-specific vs audio-specific feature activations;
# (2) cluster clips on the full level-1 code and train a level-2 crosscoder inside each cluster.
set -eo pipefail
D=$HOME/senti-cc/data; export PYTHONNOUSERSITE=1; P=$HOME/.conda/envs/senti-cc/bin/python
SONGS=$D/m4a_full/acts_m4a_full_songs.csv; O=$D/m4a_dedup; CK=$D/runs/dedup/cc_F4096_lam0.2_s0.pt
cd crosscoder
$P followup.py codes --acts $O/acts_dedup.npz --ckpt $CK --lo .3 --hi .7 --out $O/acts_codes.npz
$P train.py --acts $O/acts_codes.npz --out $D/runs/codes --kinds cc cc_shuffled --feats 1024 4096 --lams 0.1 0.2 0.5 --epochs 15
rm -rf $O/stack; $P followup.py stack --acts $O/acts_dedup.npz --ckpt $CK --songs $SONGS --on all --k 6 --out-dir $O/stack
for f in $O/stack/acts_c*.npz; do c=$(basename $f .npz); c=${c#acts_}
  $P train.py --acts $f --out $D/runs/stack_$c --kinds cc cc_shuffled --feats 1024 --lams 0.1 0.2 0.5 --epochs 30; done
