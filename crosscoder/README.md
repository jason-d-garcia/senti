# Crosscoder: shared vs model-only features in Senti's lyrics and audio models

Advanced DL final project (smaller version of proposal 5). A crosscoder (Lindsey et al., 2024) is trained on
paired clip-level activations from Senti's two live models, and each learned feature is classed as shared,
lyrics-only or audio-only by its relative decoder norm. Compared against separate SAEs on each model and a
shuffled-pair crosscoder (null), over a sweep of dictionary size and sparsity, then checked against emotion labels.

| Step | Script | Where |
|---|---|---|
| Download 30 s previews, cache models | `slurm/setup_login.sh` | ORC login node |
| Whisper word timestamps; clip into 10 s/5 s hop (and 5 s/2.5 s); MERT L6 + BERT pooler per clip | `extract.py` via `slurm/extract.sbatch` | ORC GPU, 4-way array |
| Sweep F x lambda for `cc`, `cc_shuffled`, `sae_lyrics`, `sae_audio` | `train.py` via `slurm/sweep.sbatch` | ORC GPU |
| Classes, null, SAE matching, emotion probes, top songs, figures | `analyze.py` | anywhere (CPU) |
| Sanity check with planted shared/private factors | `synthetic_check.py` | anywhere (CPU) |

On BYU ORC, read and follow [BYU_ORC_AGENTS.md](../BYU_ORC_AGENTS.md) first; it overrides everything here.

Data: the 2,568 catalogue songs with audio scores (`data/catalog_audio_scores.csv`, `data/previews.jsonl`).
Labels: catalogue valence/arousal (fused, lyrics, audio; note these come from the same two models) and the
100-song listening study (independent human placements). Songs are split 80/10/10 so no song spans splits.
Audio, transcripts and lyrics stay on the cluster's scratch space and are never committed; only numbers are.

Synthetic check (40 shared + 40 per-source factors, F=256, lambda=0.05): 105 shared features vs 40 in the
shuffled-pair null; a probe on shared features recovers the planted valence at r 0.97, private features r < 0.
