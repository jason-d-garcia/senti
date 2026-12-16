#!/bin/bash
#SBATCH --job-name=cc-follow2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --gpus=1
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.out
# Follows BYU_ORC_AGENTS.md. TEST=1 runs every step on the 15k subset with short training, as a smoke test.
# Full run: deduplicate the 84k set, train the level-1 crosscoder on it, then (a) project out its shared directions,
# (b) stack: cluster clips by level-1 shared code and train a level-2 crosscoder per cluster, (c) meta-SAE.
set -eo pipefail
D=$HOME/senti-cc/data; export PYTHONNOUSERSITE=1; P=$HOME/.conda/envs/senti-cc/bin/python
cd crosscoder
if [ "${TEST:-0}" = 1 ]; then
  A=$D/m4a/acts_m4a.npz; SONGS=$D/m4a/songs.csv; O=$D/test2; rm -rf $O; mkdir -p $O
  $P followup.py dedup --acts $A --songs $SONGS --out $O/acts_dedup.npz
  $P train.py --acts $O/acts_dedup.npz --out $O/runs/dedup --kinds cc --feats 1024 --lams 0.2 --epochs 2
  CK=$O/runs/dedup/cc_F1024_lam0.2_s0.pt
  $P followup.py project --acts $O/acts_dedup.npz --ckpt $CK --k 16 --out-dir $O
  $P followup.py stack --acts $O/acts_dedup.npz --ckpt $CK --songs $SONGS --k 4 --min-clips 2000 --out-dir $O/stack
  $P followup.py meta --acts $O/acts_dedup.npz --ckpt $CK --songs $SONGS --meta-f 64 --meta-steps 500 --out-dir $O
  ls -la $O $O/stack; exit 0
fi
A=$D/m4a_full/acts_m4a_full.npz; SONGS=$D/m4a_full/acts_m4a_full_songs.csv; O=$D/m4a_dedup; mkdir -p $O
[ -f $O/acts_dedup.npz ] || $P followup.py dedup --acts $A --songs $SONGS --out $O/acts_dedup.npz
$P train.py --acts $O/acts_dedup.npz --out $D/runs/dedup --kinds cc cc_shuffled --feats 4096 --lams 0.1 0.2 0.5 --epochs 15
CK=$D/runs/dedup/cc_F4096_lam0.2_s0.pt
$P followup.py meta --acts $O/acts_dedup.npz --ckpt $CK --songs $SONGS --out-dir $D/results/meta_sae
$P followup.py project --acts $O/acts_dedup.npz --ckpt $CK --k 2 8 32 --out-dir $O
for k in 2 8 32; do $P train.py --acts $O/acts_proj_k$k.npz --out $D/runs/proj_k$k --kinds cc cc_shuffled --feats 4096 --lams 0.2 --epochs 15; done
$P followup.py stack --acts $O/acts_dedup.npz --ckpt $CK --songs $SONGS --k 6 --out-dir $O/stack
for f in $O/stack/acts_c*.npz; do c=$(basename $f .npz); c=${c#acts_}
  $P train.py --acts $f --out $D/runs/stack_$c --kinds cc cc_shuffled --feats 1024 --lams 0.1 0.2 0.5 --epochs 30; done
