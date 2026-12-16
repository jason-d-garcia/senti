#!/bin/bash
#SBATCH --job-name=cc-level3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gpus=1
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
# Follows BYU_ORC_AGENTS.md. Level 3 of the stack: cluster level-2 cluster c0 on its own crosscoder's code, train a
# crosscoder + null inside each sub-cluster, and analyse.
set -eo pipefail
D=$HOME/senti-cc/data; export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=8; P=$HOME/.conda/envs/senti-cc/bin/python
SONGS=$D/m4a_full/acts_m4a_full_songs.csv; O=$D/m4a_dedup/stack
cd crosscoder
$P followup.py stack --acts $O/acts_c0.npz --ckpt $D/runs/stack_c0/cc_F1024_lam0.2_s0.pt --songs $SONGS --on all --k 4 --min-clips 5000 --out-dir $O/c0
for f in $O/c0/acts_c*.npz; do c=$(basename $f .npz); c=c0${c#acts_}
  $P train.py --acts $f --out $D/runs/stack_$c --kinds cc cc_shuffled --feats 512 1024 --lams 0.2 --epochs 40
  $P -u analyze.py --acts $f --runs $D/runs/stack_$c --songs $SONGS --out $D/results/stack_${c}_F512 --F 512 --lam 0.2 --labels fused_v fused_a
done
