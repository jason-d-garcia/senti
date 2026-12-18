#!/bin/bash
#SBATCH --job-name=cc-basetext
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --gpus=1
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out
# Follows BYU_ORC_AGENTS.md. Lyrics embeddings from base (never emotion-trained) text models, then the frozen
# confirmatory protocol (exp19) on each, unchanged.
D=$HOME/senti-cc/data; export PYTHONNOUSERSITE=1 HF_HOME=$HOME/senti-cc/hf HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8; P=$HOME/.conda/envs/senti-cc/bin/python
T=$D/m4a/m4a.tar; for i in 0 1 2 3 4 5 6 7 8; do T=$T,$D/m4a_full/c$i/m4a.tar; done
cd crosscoder
for M in bert-base-cased sentence-transformers/all-mpnet-base-v2; do
  N=$(basename $M); A=$D/m4a_dedup/acts_$N.npz
  [ -f $A ] || $P -u extract_text.py --acts $D/m4a_dedup/acts_dedup.npz --songs $D/m4a_full/acts_m4a_full_songs.csv --tars $T --model $M --out $A
  $P -u round4.py exp19 --acts $A --songs $D/m4a_full/acts_m4a_full_songs.csv --bert $D/va_model_state.bin \
    --tags $D/m4a_full/emo_tags_year.csv --seeds-split 2027 42 --draws 50 --skip-human --out $D/results/round4/exp20_${N}.json || echo EXP19 $N FAILED
done
