#!/bin/bash
#SBATCH --job-name=cc-an2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.out
# Follows BYU_ORC_AGENTS.md. Analysis for followup2.sbatch. PART=main (dedup + projections) or PART=stack (clusters).
set -eo pipefail
D=$HOME/senti-cc/data; export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=8; P=$HOME/.conda/envs/senti-cc/bin/python
SONGS=$D/m4a_full/acts_m4a_full_songs.csv; O=$D/m4a_dedup
cd crosscoder
an() { $P -u analyze.py --acts $1 --runs $2 --songs $SONGS --out $3 --F $4 --lam 0.2 --labels fused_v fused_a; }
if [ "$PART" = main ]; then
  an $O/acts_dedup.npz $D/runs/dedup $D/results/dedup_F4096 4096
  for k in 2 8 32; do an $O/acts_proj_k$k.npz $D/runs/proj_k$k $D/results/proj_k${k}_F4096 4096; done
else
  an $O/acts_codes.npz $D/runs/codes $D/results/codes_F4096 4096; an $O/acts_codes.npz $D/runs/codes $D/results/codes_F1024 1024
  for f in $O/stack/acts_c*.npz; do c=$(basename $f .npz); c=${c#acts_}; an $f $D/runs/stack_$c $D/results/stack_${c}_F1024 1024; done
fi
