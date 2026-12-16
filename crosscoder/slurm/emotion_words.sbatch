#!/bin/bash
#SBATCH --job-name=cc-emowords
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --gpus=1
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x_%j.out
# Follows BYU_ORC_AGENTS.md. Emotion words through every level of the crosscoder stack.
set -eo pipefail
D=$HOME/senti-cc/data; export PYTHONNOUSERSITE=1 HF_HOME=$HOME/senti-cc/hf HF_HUB_OFFLINE=1; P=$HOME/.conda/envs/senti-cc/bin/python
cd crosscoder
CK="$D/runs/dedup/cc_F4096_lam0.2_s0.pt"
for c in 0 1 2 3 4 5; do CK="$CK $D/runs/stack_c$c/cc_F1024_lam0.2_s0.pt"; done
for c in 0 1 2 3; do CK="$CK $D/runs/stack_c0c$c/cc_F512_lam0.2_s0.pt"; done
for f in $D/runs/stack_c0c1c*/cc_F256_lam0.2_s0.pt $D/runs/stack_c5c*/cc_F*_lam0.2_s0.pt; do [ -f "$f" ] && CK="$CK $f"; done
mkdir -p $D/results/emotion_words
$P emotion_words.py --bert $D/va_model_state.bin --ckpts $CK --out $D/results/emotion_words/emotion_words${TAG:-}.json
