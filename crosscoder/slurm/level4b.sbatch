#!/bin/bash
#SBATCH --job-name=cc-level4b
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gpus=1
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
# Follows BYU_ORC_AGENTS.md. Level 4 on branch c5 (level-3 sub-cluster c5.0, the largest), then fixed probes for the
# whole c5 branch (levels 3 and 4).
set -eo pipefail
D=$HOME/senti-cc/data; export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=8; P=$HOME/.conda/envs/senti-cc/bin/python
SONGS=$D/m4a_full/acts_m4a_full_songs.csv; O=$D/m4a_dedup/stack; R=$D/runs
cd crosscoder
$P followup.py stack --acts $O/c5/acts_c0.npz --ckpt $R/stack_c5cc0/cc_F512_lam0.2_s0.pt --songs $SONGS --on all --k 3 --min-clips 3000 --out-dir $O/c5/c0
for f in $O/c5/c0/acts_c*.npz; do c=$(basename $f .npz); c=c5c0${c#acts_}
  $P train.py --acts $f --out $R/stack_$c --kinds cc cc_shuffled --feats 256 --lams 0.2 --epochs 60; done
M=$D/results/reprobe_manifest_c5.txt; : > $M
for c in 0 1 2 3; do echo "L3_c5c$c $O/c5/acts_c$c.npz $R/stack_c5cc$c/cc_F512_lam0.2_s0.pt $R/stack_c5cc$c/cc_shuffled_F512_lam0.2_s0.pt" >> $M; done
for f in $O/c5/c0/acts_c*.npz; do c=$(basename $f .npz); c=${c#acts_}; echo "L4_c5c0$c $f $R/stack_c5c0$c/cc_F256_lam0.2_s0.pt $R/stack_c5c0$c/cc_shuffled_F256_lam0.2_s0.pt" >> $M; done
rm -f $D/results/reprobe_c5.jsonl
$P -u reprobe.py --manifest $M --songs $SONGS --out $D/results/reprobe_c5.jsonl
