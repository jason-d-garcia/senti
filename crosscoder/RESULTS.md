# Crosscoder results: catalogue, Music4All (15k and full 84k), and two follow-ups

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

## 6. Full Music4All (84,075 English songs, 420,206 clips)
Trimmed sweep (F 1024/4096, λ 0.1/0.2/0.5, 10 epochs). Shared features vs the shuffled-pair null:

| F | λ | shared (real) | shared (null) |
|---|---|---|---|
| 4096 | 0.1 | 499 | 184 |
| 4096 | 0.2 | 808 | 110 |
| 4096 | 0.5 | 431 | 15 |
| 1024 | 0.2 | 15 | 0 |
| 1024 | 0.5 | 87 | 1 |

The excess over the null is the clearest of any run (7x at F=4096, λ=0.2). But these shared features carry almost no
emotion: median |r| with Spotify valence/energy is 0.004 (lyrics-only 0.035, audio-only 0.046), and a probe on the
shared class alone predicts valence at r=0.02 and energy at r=0.03 (lyrics-only 0.41/0.46, audio-only 0.63/0.79).
Their top songs show why: at this scale many shared features are **song-identity detectors**. They fire on one song
and its remasters, live takes and covers ("Are You Lonesome Tonight?" x4, "Why Don't We Do It in the Road?" x4,
"I Fall in Love Too Easily" by Chet Baker and Miles Davis) or on one artist ($uicideboy$, Bob Dylan). Music4All holds
many versions of the same song with identical lyrics and near-identical audio, so "this song" is the cheapest thing
both models agree on. Separate SAEs agree: 454 of 3,247 lyrics features match an audio feature above the null, and
those matched features are less emotional than the rest (median |r| 0.008 vs 0.014).

## 7. Follow-up A: hierarchical / residual crosscoder
Idea: if the first crosscoder's shared layer is genre, subtract what it reconstructs from both models and train a
second crosscoder on the residual to find finer shared structure (related to feature splitting, Matryoshka SAEs and
stacked/residual SAEs). Result: the first layer's 1,170 shared features (relative norm 0.3 to 0.7, F=4096, λ=0.2)
explain only 0.6% of lyrics variance and 0.8% of audio variance. Removing them barely changes the data, and the
second crosscoder finds almost the same picture again: 767 shared vs 102 null, shared-class probes r≈0 for valence and
energy. So the shared layer is a sparse set of rare, specific features rather than a broad genre subspace, and linear
subtraction does not peel it off. A version that works would need to remove the *direction* of shared features from
the inputs (projection) or train the second layer on the first layer's codes; that is the natural next step.

## 8. Follow-up B: crosscoders within one genre
Same pipeline on songs whose first Music4All genre tag is pop (11,258 songs), rock (7,672), electronic (3,951) or
indie rock (3,745); F=1024, 40 epochs, each with its own null.

| Genre | shared (real, λ=0.2) | shared (null) | probe valence: shared / lyrics / audio / all | probe energy: shared / lyrics / audio / all |
|---|---|---|---|---|
| pop | 91 | 29 | 0.27 / 0.32 / 0.65 / 0.64 | 0.28 / 0.39 / 0.73 / 0.74 |
| rock | 129 | 54 | 0.27 / 0.28 / 0.56 / 0.57 | 0.39 / 0.36 / 0.73 / 0.74 |
| electronic | 244 | 120 | 0.37 / 0.25 / 0.58 / 0.59 | 0.37 / 0.23 / 0.65 / 0.65 |
| indie rock | 236 | 120 | 0.30 / 0.17 / 0.53 / 0.52 | 0.47 / 0.17 / 0.71 / 0.70 |

With genre held fixed the two models still share 2 to 3 times more features than chance, and here the shared features
do carry some emotion: their probes match or beat the lyrics-only features in every genre (electronic and indie rock
clearly), though the audio-only features stay best. Top songs of within-genre shared features look like quiet,
acoustic, low-energy subclusters (Vanessa Carlton, Billie Marten, Everything But the Girl in pop; Simon & Garfunkel,
an acoustic Deftones, Matt Maltese in rock), with mostly negative correlation to energy. Taking genre out of the
picture therefore lets a softness/intensity axis show up as shared, which is the closest thing to a shared
emotion feature in this project.

## Overall
1. Lyrics BERT and audio MERT share real, sparse features (every data set beats the shuffled null).
2. Across the whole collection, those features are style and song identity, not mood: genre on the 15k subset, specific
   songs and artists on the full 84k set.
3. Emotion lives mostly in model-specific features, the audio side especially.
4. Holding genre fixed exposes shared features with some arousal content; peeling off the first layer by subtraction
   does not.

## Caveats
- Music4All pairing is within-song, not time-aligned; the catalogue's is time-aligned but small.
- One seed per configuration so far; F=4096 on the catalogue is heavily overcomplete for 7k clips.
- The relative-norm thresholds (0.1 / 0.3 / 0.7 / 0.9) are a convention; the null comparison is what carries weight.
- Music4All has many duplicate recordings of one song (remasters, live takes, covers). They were not deduplicated,
  and they drive many of the 84k shared features; deduplicating by title before training is the obvious fix.
- The 84k and residual sweeps ran 10 epochs; the within-genre ones 40.
