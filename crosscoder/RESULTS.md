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

## 9. Round 2: deduplication, projection, and stacked crosscoders (all on the deduplicated 84k set)

### 9a. Deduplicating song versions
Two songs count as versions of each other if their song-mean lyrics embeddings are near-identical (cosine > 0.995),
or if their normalised titles match and cosine > 0.9. That removed 4,975 songs (84,075 to 79,100; 395,348 clips).
It catches covers and remasters ("Wicked Game" x10 across Chris Isaak, Stone Sour and others; "Knockin' on Heaven's
Door" by Dylan and Clapton). It also over-merges some unrelated songs with numeric or non-English titles, and
same-title love songs (five different "I Want You"s), which costs some songs but cannot add duplicates.

| F=4096 | λ=0.1 | λ=0.2 | λ=0.5 |
|---|---|---|---|
| shared, real | 356 | 741 | 546 |
| shared, shuffled null | 178 | 123 | 18 |

The excess over the null survives deduplication (741 vs 123), so duplicates were not what made features shared.
What changes is what the shared features pick out: one artist or a tight scene instead of one song (Cannibal Corpse
and Malevolent Creation; $uicideboy$; Pink Floyd's "A New Machine"; K-pop). Shared-class probes stay at r≈0.01 for
valence and energy, while lyrics-only reach 0.40/0.44 and audio-only 0.64/0.78.

### 9b. Projecting out the shared directions
For each model, the activation-weighted decoder vectors of the level-1 shared features were stacked, and their top k
singular directions were projected out of that model's activations before training a fresh crosscoder (with a null).

| k removed | variance removed (lyrics / audio) | shared, real | shared, null | shared-class probe (valence / energy) |
|---|---|---|---|---|
| 0 (dedup) | 0 / 0 | 741 | 123 | 0.01 / -0.01 |
| 2 | 29% / 5% | 764 | 153 | 0.02 / 0.01 |
| 8 | 64% / 20% | 814 | 225 | 0.02 / 0.00 |
| 32 | 87% / 44% | 964 | 228 | 0.02 / 0.01 |

The shared directions are the lyrics model's dominant directions: two of them hold 29% of BERT's variance. Yet
removing them does not remove sharing. Each new crosscoder finds as many shared features as before, or more, still 3
to 6 times the null and still with no emotion content. So sharing is not confined to a low-dimensional subspace that
can be cut out. The models agree on song and artist identity in many directions at once.

### 9c. Stacking, version 1: a crosscoder on the crosscoder's codes
The literal version of "train another crosscoder on the first one". The second crosscoder's two inputs are the first
crosscoder's own feature activations: the 705 lyrics-specific level-1 features as one source and the 2,328
audio-specific ones as the other. Shared and mixed features are left out, so nothing is shared by construction. A
level-2 shared feature would be a systematic pairing between features that each model holds privately.

| F | λ | shared, real | shared, null |
|---|---|---|---|
| 1024 | 0.2 | 35 | 26 |
| 1024 | 0.5 | 97 | 54 |
| 4096 | 0.2 | 1,408 | 832 |

There is a small excess (1.3 to 1.8x) and no emotion signal in it (shared-class probes ≈0). The private features of
the two models do not pair up much beyond chance.

### 9d. Stacking, version 2: hierarchical conditioning on the level-1 code
Clips were clustered (k-means, k=6) on their full level-1 code, and a level-2 crosscoder plus null was trained inside
each cluster. Each level conditions on the structure the level above found, so the level below can only find what
varies within it. (Clustering on the shared features alone does not work: 97% of clips activate none of them.)

| Cluster | clips / songs | character | shared, real | shared, null | shared-class probe (valence / energy) |
|---|---|---|---|---|---|
| c0 | 37,868 / 11,336 | rock, post-hardcore | 127 | 49 | 0.24 / 0.33 |
| c1 | 177,912 / 46,786 | the generic middle | 22 | 0 | 0.05 / 0.06 |
| c2 | 41,645 / 11,936 | pop and soul, happiest (mean valence +0.16) | 154 | 49 | 0.20 / 0.27 |
| c3 | 45,445 / 12,847 | pop, folk, calmest (energy +0.23) | 115 | 39 | 0.17 / 0.28 |
| c4 | 48,798 / 13,353 | rap and extreme metal, most energetic (+0.66) | 106 | 38 | 0.26 / 0.31 |
| c5 | 43,680 / 14,056 | pop, rock, electronic | 132 | 49 | 0.25 / 0.25 |

Inside each data-driven cluster, the second-level shared features beat the null about 3x. Unlike the level-1 shared
features, they carry real emotion information (probes 0.17 to 0.26 for valence and 0.25 to 0.33 for energy, against
≈0 at level 1). This matches the within-genre result in section 8, now with the groups found by the crosscoder
itself rather than by genre tags. Their top songs are finer than genre. In the rock cluster they are quiet, sad
ballads (Tindersticks, Jackson C. Frank, Mount Eerie, Bat for Lashes) and outlaw country/power pop. In the rap/metal
cluster they split mumble rap (Young Nudy, Sheck Wes), $uicideboy$, and black metal (Watain, Sargeist). In the
pop/soul cluster they are slow love songs (Bruno Mars, Robin Thicke, Floetry, Al Green). All have mostly negative
energy correlations, so the axis that becomes shared once the coarse style is conditioned away is calm vs intense.

### 9e. Stacking, version 3: a meta-SAE on the level-1 feature directions
Following Bussmann et al. (2024), a TopK SAE (512 meta-features, k=4) was trained on the 3,793 live level-1
decoder directions (both models concatenated, unit norm). It reconstructs them with FVU 0.40. Meta-features are
individually a little more emotion-aligned than random groupings of the same features (median |r| 0.069 vs 0.054),
and the most emotional ones are energy groupings built almost entirely from audio-only features (soft folk such as
Vashti Bunyan and Big Thief at r(energy) = -0.48; extreme metal at +0.34). Only 17% of meta-features draw mostly on
shared features. (The ridge probe on all 512 meta-features scored below the shuffled grouping, 0.08 vs 0.54. Summing
correlated features loses information that random groupings keep, so that probe says little about the meta-features.)

### 9f. Level 3: going one level deeper in the rock cluster
The level-2 crosscoder of cluster c0 (rock/post-hardcore) was used the same way. Its clips were clustered (k=4) on
its code, and a level-3 crosscoder plus null was trained in each sub-cluster (F=512 and 1024, λ=0.2, 40 epochs).

| Sub-cluster | clips / songs | character | shared, real (F512 / F1024) | shared, null | shared-class probe (valence / energy) | lyrics-only probe (valence / energy) |
|---|---|---|---|---|---|---|
| c0.0 | 5,738 / 2,430 | mixed pop/rock | 148 / 397 | 50 / 134 | 0.28 / 0.49 | 0.10 / 0.24 |
| c0.1 | 18,888 / 6,717 | the generic middle | 88 / 231 | 44 / 107 | 0.31 / 0.40 | 0.29 / 0.22 |
| c0.2 | 5,016 / 1,605 | quiet pop/folk | 157 / 461 | 53 / 155 | 0.33 / 0.56 | 0.17 / 0.36 |
| c0.3 | 8,226 / 2,995 | metalcore, post-hardcore (energy +0.82) | 120 / 368 | 34 / 90 | 0.27 / 0.25 | 0.30 / 0.05 |

Level 3 still beats the null about 3x, and the shared features carry more emotion information than at level 2:
energy probes of 0.40 to 0.56 in three of four sub-clusters (level 2: 0.25 to 0.33; level 1: ≈0). They also clearly
beat the lyrics-only features there. Their top songs are moods rather than styles: torch songs and loneliness
(Billie Holiday "Solitude", Chet Baker "Alone Together", Nancy Sinatra "As Tears Go By"), soft heartbreak R&B (Mariah
Carey, Brandy, Dolly Parton "Heartbreaker"), and hushed indie (Lucy Rose, Cat Power, Jackson C. Frank), all with
negative energy correlation. These sub-clusters are small (1.6k to 6.7k songs, about 160 to 670 test songs), so
the probe values are noisy. The trend across levels is the clearest finding of round 2: each level of conditioning
moves the shared features from identity (level 1) toward style within a group (level 2) toward mood (level 3).

### What round 2 adds
- Duplicate versions inflated nothing: sharing is real after deduplication. It is about who and what scene, not mood.
- That sharing cannot be cut out with a few directions; it is spread across many.
- Stacking works in the conditioning form. Once a level-1 crosscoder has sorted clips into coarse groups, a level-2
  crosscoder inside each group finds shared features that carry valence and energy, and a level-3 crosscoder inside
  sub-groups finds shared features that carry more (energy probes up to 0.56, above the lyrics-only features).
  Feeding the level-1 codes into a second crosscoder directly finds little beyond chance.

## Overall
1. Lyrics BERT and audio MERT share real, sparse features (every data set beats the shuffled null).
2. Across the whole collection, those features are style and song identity, not mood: genre on the 15k subset, specific
   songs and artists on the full 84k set.
3. Emotion lives mostly in model-specific features, the audio side especially.
4. Holding genre fixed exposes shared features with some arousal content. Peeling off the first layer by subtraction or
   projection does not.
5. Hierarchical stacking (cluster on the level-above crosscoder's code, retrain inside each cluster) refines the
   shared features level by level, from song and artist identity to style within a group to calm vs intense mood.

## Caveats
- Music4All pairing is within-song, not time-aligned; the catalogue's is time-aligned but small.
- One seed per configuration so far; F=4096 on the catalogue is heavily overcomplete for 7k clips.
- The relative-norm thresholds (0.1 / 0.3 / 0.7 / 0.9) are a convention; the null comparison is what carries weight.
- Music4All has many duplicate recordings of one song (remasters, live takes, covers). They were not deduplicated,
  and they drive many of the 84k shared features; deduplicating by title before training is the obvious fix.
- The 84k and residual sweeps ran 10 epochs; the within-genre ones 40.
- The "all features" probe on the 84k-scale runs subsamples 20k training songs and is unstable when there are more
  live features than that supports (it sometimes falls below a single class); compare the class probes instead.
- One seed per configuration; level-3 probes rest on a few hundred test songs each.
