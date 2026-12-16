#!/bin/bash
#SBATCH --job-name=cc-round5
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --gpus=1
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.out
# Follows BYU_ORC_AGENTS.md. Round 5: mood-pair crosscoder (sparse analogue of the mood-pair CCA), with a
# genre-only-pair twin as its null; scored by held-out agreement on real pairs (round4.py exp3).
D=$HOME/senti-cc/data; export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=8; P=$HOME/.conda/envs/senti-cc/bin/python
A=$D/m4a_dedup/acts_dedup.npz; SONGS=$D/m4a_full/acts_m4a_full_songs.csv; R=$D/runs/r5; OUT=$D/results/round4; mkdir -p $R
CAT="--cat-acts $D/acts_10s.npz --cat-songs $D/songs.csv --study $D/senti_ratings.csv"
set -e; cd crosscoder
$P -u round4.py pairs --acts $A --songs $SONGS --bert $D/va_model_state.bin --out $R/pairs.npz
$P train.py --acts $A --out $R --artist-split $SONGS --pair-file $R/pairs.npz --kinds cc_pf_mood cc_pf_genre cc_drop_pf_mood cc_drop_pf_genre --feats 256 1024 --lams 0.2 --epochs 15
pairs=""
for F in 256 1024; do for k in cc cc_drop; do pairs="$pairs ${k}_F${F}:$R/${k}_pf_mood_F${F}_lam0.2_s0.pt:$R/${k}_pf_genre_F${F}_lam0.2_s0.pt"; done; done
$P -u round4.py exp3 --acts $A --songs $SONGS $CAT --out $OUT/exp5_moodpair_cc.json --pairs $pairs
