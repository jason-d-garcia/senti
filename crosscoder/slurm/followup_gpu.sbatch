#!/bin/bash
#SBATCH --job-name=cc-followup
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --gpus=1
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
# Follows BYU_ORC_AGENTS.md. Builds the residual and within-genre datasets from the full Music4All run and trains
# crosscoders + shuffled-pair nulls on each, in one allocation. Run from the repo root.
set -eo pipefail
D=$HOME/senti-cc/data; export PYTHONNOUSERSITE=1; P=$HOME/.conda/envs/senti-cc/bin/python
cd crosscoder
$P followup.py residual --acts $D/m4a_full/acts_m4a_full.npz --ckpt $D/runs/m4a_full/cc_F4096_lam0.2_s0.pt --out $D/m4a_full/acts_residual.npz
$P followup.py genre --acts $D/m4a_full/acts_m4a_full.npz --songs $D/m4a_full/acts_m4a_full_songs.csv --top 4 --out-dir $D/m4a_full/genre
$P train.py --acts $D/m4a_full/acts_residual.npz --out $D/runs/residual --kinds cc cc_shuffled --feats 1024 4096 --lams 0.1 0.2 0.5 --epochs 10
for f in $D/m4a_full/genre/acts_*.npz; do
  g=$(basename $f .npz); g=${g#acts_}
  $P train.py --acts $f --out $D/runs/genre_$g --kinds cc cc_shuffled --feats 1024 --lams 0.1 0.2 0.5 --epochs 40
done
