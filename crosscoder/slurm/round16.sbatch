#!/bin/bash
#SBATCH --job-name=cc-round16
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --gpus=1
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
# Follows BYU_ORC_AGENTS.md. Round 16: crosscoder explanations of song picks (real, song-null, genre-null crosscoders).
# Round 17: more emotions than valence x arousal (every Last.fm mood tag, beyond-plane transfer, geometry).
D=$HOME/senti-cc/data; export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=8; P=$HOME/.conda/envs/senti-cc/bin/python
A=$D/m4a_dedup/acts_dedup.npz; S=$D/m4a_full/acts_m4a_full_songs.csv; R=$D/runs/r4_artist; OUT=$D/results/round4; cd crosscoder
$P -u round4.py exp17 --acts $A --songs $S --bert $D/va_model_state.bin --tag-tsv $D/m4a_full/id_tags.tsv --meta-tsv $D/m4a_full/id_metadata.tsv \
  --seeds-split 42 7 --draws 5 --out $OUT/exp17_more_emotions.json || echo EXP17 FAILED
$P -u round4.py exp16 --acts $A --songs $S --tag-tsv $D/m4a_full/id_tags.tsv --tags $D/m4a_full/emo_tags_year.csv --out $OUT/exp16_explanations.json \
  --pairs real:$R/cc_drop_F1024_lam0.2_s0.pt song_null:$R/cc_drop_songshuf_F1024_lam0.2_s0.pt genre_null:$R/cc_drop_genreshuf_F1024_lam0.2_s0.pt || echo EXP16 FAILED
