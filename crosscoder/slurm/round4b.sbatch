#!/bin/bash
#SBATCH --job-name=cc-round4b
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --gpus=1
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
# Follows BYU_ORC_AGENTS.md. Round 4b: exp1 (fixed); refutation of exp3 (genre- and mood-matched song nulls,
# second seed, human zero-shot test).
D=$HOME/senti-cc/data; export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=8; P=$HOME/.conda/envs/senti-cc/bin/python
A=$D/m4a_dedup/acts_dedup.npz; SONGS=$D/m4a_full/acts_m4a_full_songs.csv; R=$D/runs/r4_artist; OUT=$D/results/round4
CAT="--cat-acts $D/acts_10s.npz --cat-songs $D/songs.csv --study $D/senti_ratings.csv"
cd crosscoder
$P -u round4.py exp1 --acts $A --songs $SONGS $CAT --bert $D/va_model_state.bin --out $OUT/exp1.json || echo EXP1 FAILED
set -e
$P train.py --acts $A --out $R --artist-split $SONGS --kinds cc_drop_genreshuf cc_drop_moodshuf --feats 1024 4096 --lams 0.2 --epochs 15
$P train.py --acts $A --out $R --artist-split $SONGS --kinds cc_drop cc_drop_songshuf --feats 1024 --lams 0.2 --epochs 15 --seeds 1
pairs=""
for F in 1024 4096; do for n in songshuf genreshuf moodshuf; do pairs="$pairs drop_F${F}_vs_${n}:$R/cc_drop_F${F}_lam0.2_s0.pt:$R/cc_drop_${n}_F${F}_lam0.2_s0.pt"; done; done
pairs="$pairs drop_F1024_seed1_vs_songshuf:$R/cc_drop_F1024_lam0.2_s1.pt:$R/cc_drop_songshuf_F1024_lam0.2_s1.pt"
$P -u round4.py exp3 --acts $A --songs $SONGS $CAT --out $OUT/exp3b.json --pairs $pairs
