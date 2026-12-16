#!/bin/bash
#SBATCH --job-name=cc-round4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --gpus=1
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
# Follows BYU_ORC_AGENTS.md. Round 4: CCA pairing ladder (exp1), BERT-readout predictability (exp2),
# modality-dropout crosscoders + held-out encoder agreement (exp3). Artist-disjoint splits throughout.
D=$HOME/senti-cc/data; export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=8; P=$HOME/.conda/envs/senti-cc/bin/python
A=$D/m4a_dedup/acts_dedup.npz; SONGS=$D/m4a_full/acts_m4a_full_songs.csv; R=$D/runs; OUT=$D/results/round4; mkdir -p $OUT
COMMON="--acts $A --songs $SONGS --cat-acts $D/acts_10s.npz --cat-songs $D/songs.csv --study $D/senti_ratings.csv --bert $D/va_model_state.bin"
cd crosscoder
$P -u round4.py exp1 $COMMON --out $OUT/exp1.json || echo EXP1 FAILED
$P -u round4.py exp2 $COMMON --out $OUT/exp2.json || echo EXP2 FAILED
set -e
$P train.py --acts $A --out $R/r4_artist --artist-split $SONGS --kinds cc_drop cc_drop_songshuf --feats 1024 4096 --lams 0.2 --epochs 15
$P train.py --acts $A --out $R/r4_artist --artist-split $SONGS --kinds cc cc_songshuf --feats 4096 --lams 0.2 --epochs 15
$P -u round4.py exp3 --acts $A --songs $SONGS --out $OUT/exp3.json --pairs \
  drop_F4096:$R/r4_artist/cc_drop_F4096_lam0.2_s0.pt:$R/r4_artist/cc_drop_songshuf_F4096_lam0.2_s0.pt \
  drop_F1024:$R/r4_artist/cc_drop_F1024_lam0.2_s0.pt:$R/r4_artist/cc_drop_songshuf_F1024_lam0.2_s0.pt \
  plain_F4096:$R/r4_artist/cc_F4096_lam0.2_s0.pt:$R/r4_artist/cc_songshuf_F4096_lam0.2_s0.pt \
  plain_songsplit_F4096:$R/dedup/cc_F4096_lam0.2_s0.pt:$R/dedup/cc_songshuf_F4096_lam0.2_s0.pt
