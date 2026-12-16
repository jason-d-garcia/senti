#!/bin/bash
#SBATCH --job-name=cc-clap-an
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gpus=1
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
# Follows BYU_ORC_AGENTS.md. Round 15: CLAP (jointly trained audio-text) vs BERT x MERT on the same 15k songs.
# Dropout crosscoders with song / genre / mood-matched nulls scored by held-out agreement (exp3), and the
# emotion-direction transfer with the genre+decade+popularity null (exp11).
D=$HOME/senti-cc/data; export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=8; P=$HOME/.conda/envs/senti-cc/bin/python
S=$D/m4a/songs.csv; OUT=$D/results/round4; cd crosscoder
$P extract_clap.py merge --sub $D/m4a
for M in clap bertmert; do
  if [ $M = clap ]; then A=$D/m4a/acts_clap.npz; X="--ref-acts $D/m4a/acts_m4a.npz"
  else A=$D/m4a/acts_m4a.npz; X="--cat-acts $D/acts_10s.npz --cat-songs $D/songs.csv --study $D/senti_ratings.csv"; fi
  R=$D/runs/r15_$M; mkdir -p $R
  $P train.py --acts $A --out $R --artist-split $S --kinds cc_drop cc_drop_songshuf cc_drop_genreshuf cc_drop_moodshuf --feats 1024 --lams 0.2 --epochs 30
  pairs=""; for n in songshuf genreshuf moodshuf; do pairs="$pairs ${M}_vs_${n}:$R/cc_drop_F1024_lam0.2_s0.pt:$R/cc_drop_${n}_F1024_lam0.2_s0.pt"; done
  $P -u round4.py exp3 --acts $A --songs $S --out $OUT/exp15_${M}_agreement.json --pairs $pairs || echo EXP3 $M FAILED
  $P -u round4.py exp11 --acts $A --songs $S --bert $D/va_model_state.bin --tags $D/m4a_full/emo_tags_year.csv \
     $X --match-by genre_decade_pop \
     --seeds-split 42 7 --draws 5 --k 128 --out $OUT/exp15_${M}_directions.json || echo EXP11 $M FAILED
done
