# Crosscoder results (first pass: catalogue and 15k-song Music4All subset)

Run on BYU ORC, 2026-12-14. Per-run numbers: `results/sweep_*.jsonl`; per-dataset reports, figures and top songs:
`results/<dataset>_F<size>/`. Full Music4All (84k English songs) is running and will be added.

## Setup in one paragraph
Paired activations per clip: MERT-v1-95M layer 6 (mean over a 10 s clip, 5 s hop) and Senti's BERT valence-arousal
model (pooler output). **Catalogue**: 2,568 songs, 10,272 clips; lyrics are the Whisper words sung inside each clip
(time-aligned); clips with < 3 words dropped (about 8,650 left). **Music4All**: 15,000 random English songs, 74,962 clips;
lyrics are whole-song text, so each clip is paired with one 160-token window of the same song (not time-aligned).
Models: acausal L1 crosscoder (decoder-norm-weighted sparsity), the same objective on one source (SAE), and a
crosscoder on shuffled pairs (each clip's lyrics from another song) as the null. Sweep: F ∈ {512, 1024, 2048, 4096} ×
λ ∈ {0.02, 0.05, 0.1, 0.2, 0.5}, 80 runs per dataset. Songs split 80/10/10. A feature is lyrics-only if its lyrics
share of decoder norm is > 0.9, audio-only if < 0.1, shared if 0.3 to 0.7.

## 1. A crosscoder finds shared features beyond chance, much more clearly with more data

| Data, F, λ (val L0) | shared | shuffled-pair null | lyrics-only | audio-only |
|---|---|---|---|---|
| Music4All 15k, 4096, 0.2 (38) | **1,109** | 256 | 637 | 1,885 |
| Music4All 15k, 1024, 0.2 (36) | 52 | 17 | 289 | 635 |
| Catalogue, 4096, 0.2 (88) | 1,194 | 893 | 460 | 1,865 |
| Catalogue, 1024, 0.2 (58) | 158 | 110 | 166 | 606 |

On Music4All the paired crosscoder has 4.3x the null's shared features at F=4096, and the excess holds at every λ
(e.g. 816 vs 199 at λ=0.1). On the catalogue (7k training clips) the excess is only ~1.3x: too little data. Most
features are model-specific, and audio-only features outnumber lyrics-only ~3:1 everywhere.

## 2. Reconstruction cost of sharing a dictionary
At matched L0 the crosscoder's per-model FVU is close to the separate SAEs' (Pareto plots in
`fig_relnorm_pareto.png`): slightly worse on lyrics, about equal on audio. Sharing costs little.

## 3. Shared features do not line up with emotion
Median |r| between a feature's song-mean activation and valence/arousal (catalogue: Senti's fused scores; Music4All:
Spotify valence/energy). Shared features are the *least* emotional class (one-sided Mann-Whitney shared > other: p ≈ 1).

| | shared | lyrics-only | audio-only |
|---|---|---|---|
| Music4All 15k, F=4096 | 0.012 | 0.033 | 0.042 |
| Catalogue, F=4096 | 0.036 | 0.084 | 0.051 |

Linear probes on song-mean activations of one class, test songs (Pearson r):

| Target | shared | lyrics-only | audio-only | all |
|---|---|---|---|---|
| Music4All Spotify valence | 0.25 | 0.36 | 0.60 | 0.61 |
| Music4All Spotify energy | 0.31 | 0.44 | 0.75 | 0.76 |
| Catalogue listening study, valence (human) | 0.48 | 0.56 | 0.51 | 0.59 |
| Catalogue listening study, arousal (human) | 0.67 | 0.59 | 0.78 | 0.78 |

(The listening-study probes are trained on catalogue scores and tested on the human means for the study songs.
Catalogue scores come from these same two models, so the catalogue rows are partly circular; the human rows and the
Spotify rows are not.)

## 4. What the shared features are: genre and era
Top songs of Music4All shared features are tight genre clusters: death metal (Obituary, Cannibal Corpse, Gorguts),
thrash/black metal (Slayer, Destruction, Celtic Frost), metalcore/nu metal, Sinatra-era swing, bebop/vocal jazz,
folk/alt-country. Catalogue shared features pick out 1960s to 80s soft ballads and love songs. This matches the earlier
SAE-transplant result: what the two models share is style, not mood.

## 5. Separate SAEs as the baseline
Matching features across separately trained SAEs (best activation correlation, threshold = 99th percentile of a
shuffled-pair null) also finds many cross-model pairs (Music4All F=4096: 879 of 3,864 lyrics features matched), and
those matched features are no more emotional than the rest (median |r| 0.017 vs 0.022). The crosscoder gives a
direct per-feature shared/specific label and a null to compare against, which post-hoc matching does not.

## Caveats
- Music4All pairing is within-song, not time-aligned; the catalogue's is time-aligned but small.
- One seed per configuration so far; F=4096 on the catalogue is heavily overcomplete for 7k clips.
- The relative-norm thresholds (0.1 / 0.3 / 0.7 / 0.9) are a convention; the null comparison is what carries weight.
