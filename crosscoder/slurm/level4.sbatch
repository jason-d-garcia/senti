#!/bin/bash
#SBATCH --job-name=cc-level4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gpus=1
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.out
# Follows BYU_ORC_AGENTS.md. Deeper hierarchical stacking.
# Path A: level 4 inside level-3 sub-cluster c0.1 (rock -> generic middle).
# Path B: a second branch, levels 3 and 4 inside level-2 cluster c5 (pop/rock/electronic).
set -eo pipefail
D=$HOME/senti-cc/data; export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=8; P=$HOME/.conda/envs/senti-cc/bin/python
SONGS=$D/m4a_full/acts_m4a_full_songs.csv; O=$D/m4a_dedup/stack
cd crosscoder
# lvl ACTS CKPT OUTDIR K F MINCLIPS PREFIX
lvl() {
  $P followup.py stack --acts $1 --ckpt $2 --songs $SONGS --on all --k $4 --min-clips $6 --out-dir $3
  for f in $3/acts_c*.npz; do c=$(basename $f .npz); c=$7${c#acts_}
    $P train.py --acts $f --out $D/runs/stack_$c --kinds cc cc_shuffled --feats $5 --lams 0.2 --epochs 60
    $P -u analyze.py --acts $f --runs $D/runs/stack_$c --songs $SONGS --out $D/results/stack_${c}_F$5 --F $5 --lam 0.2 --labels fused_v fused_a
  done
}
lvl $O/c0/acts_c1.npz $D/runs/stack_c0c1/cc_F512_lam0.2_s0.pt $O/c0/c1 3 256 3000 c0c1c
lvl $O/acts_c5.npz $D/runs/stack_c5/cc_F1024_lam0.2_s0.pt $O/c5 4 512 5000 c5c
big=$(for f in $O/c5/acts_c*.npz; do echo "$(stat -c %s $f) $f"; done | sort -n | tail -1 | cut -d' ' -f2); b=$(basename $big .npz); b=${b#acts_}
lvl $big $D/runs/stack_c5$b/cc_F512_lam0.2_s0.pt $O/c5/$b 3 256 3000 c5${b}c
