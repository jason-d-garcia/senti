#!/bin/bash
#SBATCH --job-name=cc-controls
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --gpus=1
#SBATCH --time=05:00:00
#SBATCH --output=logs/%x_%j.out
# Follows BYU_ORC_AGENTS.md. Controls asked for by the review:
#  (1) random (unclustered) song subsets of the dedup set at the clip counts of stacking levels 2/3/4, same F/epochs;
#  (2) song-level shuffled null (keeps within-song repetition) for level 1 and two stacked runs;
#  (3) fixed probes + random-subset and null-shared controls on every run (reprobe.py); emotion words on level 4.
set -eo pipefail
D=$HOME/senti-cc/data; export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=8 HF_HOME=$HOME/senti-cc/hf HF_HUB_OFFLINE=1
P=$HOME/.conda/envs/senti-cc/bin/python; SONGS=$D/m4a_full/acts_m4a_full_songs.csv; O=$D/m4a_dedup; R=$D/runs
cd crosscoder
$P followup.py subset --acts $O/acts_dedup.npz --n-clips 40000 15000 6000 --reps 2 --out-dir $O/rand
for f in $O/rand/acts_rand40k_*.npz; do n=$(basename $f .npz); $P train.py --acts $f --out $R/${n#acts_} --kinds cc cc_shuffled --feats 1024 --lams 0.2 --epochs 30; done
for f in $O/rand/acts_rand15k_*.npz $O/rand/acts_rand6k_*.npz; do n=$(basename $f .npz); $P train.py --acts $f --out $R/${n#acts_} --kinds cc cc_shuffled --feats 512 --lams 0.2 --epochs 40; done
$P train.py --acts $O/acts_dedup.npz --out $R/dedup --kinds cc_songshuf --feats 4096 --lams 0.2 --epochs 15
$P train.py --acts $O/stack/acts_c0.npz --out $R/stack_c0 --kinds cc_songshuf --feats 1024 --lams 0.2 --epochs 30
$P train.py --acts $O/stack/c0/acts_c2.npz --out $R/stack_c0c2 --kinds cc_songshuf --feats 512 --lams 0.2 --epochs 40
M=$D/results/reprobe_manifest.txt; : > $M
echo "L1_dedup $O/acts_dedup.npz $R/dedup/cc_F4096_lam0.2_s0.pt $R/dedup/cc_shuffled_F4096_lam0.2_s0.pt" >> $M
echo "L1_dedup_songnull $O/acts_dedup.npz $R/dedup/cc_F4096_lam0.2_s0.pt $R/dedup/cc_songshuf_F4096_lam0.2_s0.pt" >> $M
for n in rand40k_r0 rand40k_r1; do echo "$n $O/rand/acts_$n.npz $R/$n/cc_F1024_lam0.2_s0.pt $R/$n/cc_shuffled_F1024_lam0.2_s0.pt" >> $M; done
for n in rand15k_r0 rand15k_r1 rand6k_r0 rand6k_r1; do echo "$n $O/rand/acts_$n.npz $R/$n/cc_F512_lam0.2_s0.pt $R/$n/cc_shuffled_F512_lam0.2_s0.pt" >> $M; done
for c in 0 1 2 3 4 5; do echo "L2_c$c $O/stack/acts_c$c.npz $R/stack_c$c/cc_F1024_lam0.2_s0.pt $R/stack_c$c/cc_shuffled_F1024_lam0.2_s0.pt" >> $M; done
echo "L2_c0_songnull $O/stack/acts_c0.npz $R/stack_c0/cc_F1024_lam0.2_s0.pt $R/stack_c0/cc_songshuf_F1024_lam0.2_s0.pt" >> $M
for c in 0 1 2 3; do echo "L3_c0c$c $O/stack/c0/acts_c$c.npz $R/stack_c0c$c/cc_F512_lam0.2_s0.pt $R/stack_c0c$c/cc_shuffled_F512_lam0.2_s0.pt" >> $M; done
echo "L3_c0c2_songnull $O/stack/c0/acts_c2.npz $R/stack_c0c2/cc_F512_lam0.2_s0.pt $R/stack_c0c2/cc_songshuf_F512_lam0.2_s0.pt" >> $M
for f in $O/c5/acts_c*.npz; do c=$(basename $f .npz); c=${c#acts_}; [ -f $R/stack_c5$c/cc_F512_lam0.2_s0.pt ] && echo "L3_c5$c $f $R/stack_c5$c/cc_F512_lam0.2_s0.pt $R/stack_c5$c/cc_shuffled_F512_lam0.2_s0.pt" >> $M; done
for f in $O/stack/c0/c1/acts_c*.npz; do c=$(basename $f .npz); c=${c#acts_}; [ -f $R/stack_c0c1c$c/cc_F256_lam0.2_s0.pt ] && echo "L4_c0c1$c $f $R/stack_c0c1c$c/cc_F256_lam0.2_s0.pt $R/stack_c0c1c$c/cc_shuffled_F256_lam0.2_s0.pt" >> $M; done
for d in $O/c5/c*/; do b=$(basename $d); for f in $d/acts_c*.npz; do c=$(basename $f .npz); c=${c#acts_}; [ -f $R/stack_c5${b}c$c/cc_F256_lam0.2_s0.pt ] && echo "L4_c5${b}$c $f $R/stack_c5${b}c$c/cc_F256_lam0.2_s0.pt $R/stack_c5${b}c$c/cc_shuffled_F256_lam0.2_s0.pt" >> $M; done; done
cat $M | cut -d' ' -f1
rm -f $D/results/reprobe.jsonl
$P -u reprobe.py --manifest $M --songs $SONGS --out $D/results/reprobe.jsonl
CK="$R/dedup/cc_F4096_lam0.2_s0.pt"; for f in $R/stack_c0c1c*/cc_F256_lam0.2_s0.pt $R/stack_c5c*/cc_F*_lam0.2_s0.pt $R/rand*/cc_F*_lam0.2_s0.pt; do [ -f "$f" ] && CK="$CK $f"; done
$P emotion_words.py --bert $D/va_model_state.bin --ckpts $CK --out $D/results/emotion_words/emotion_words_round3.json
