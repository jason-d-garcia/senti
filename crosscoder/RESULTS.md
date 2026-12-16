# Crosscoder results: catalogue, Music4All (15k and full 84k), and two follow-ups

Run on BYU ORC, 2026-12-14. Per-run numbers: `results/sweep_*.jsonl`; per-dataset reports, figures and top songs:
`results/<dataset>_F<size>/`. Later sections were run on 2026-12-15/16 (see each section).

> **Read section 10 first.** Controls run on 2026-12-16 after an independent review overturn two headline claims of
> sections 1 to 9: (a) most of the "shared beyond chance" excess disappears against a song-level shuffled null, and
> (b) the stacking-level trend in emotion content is explained by training-set size. The sections below are kept as
> the record of what was run; section 10 and "Overall" give the corrected conclusions.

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
Catalogue scores come from these same two models, so the catalogue rows are partly circular. The human rows are less so but not clean: the probe is trained on fused
catalogue labels and about 80% of the 165 study songs are among its training songs, so treat them as optimistic; the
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
stacked/residual SAEs). Result: the first layer's 1,170 features with relative norm 0.3 to 0.7 (808 of them alive; F=4096, λ=0.2)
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
do carry some emotion: their probes match or beat the lyrics-only features in rock, electronic and indie rock, not in pop (electronic and indie rock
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
crosscoder's own feature activations: the 705 lyrics-leaning level-1 features (relative norm > 0.7) as one source and
the 2,328 audio-leaning ones (< 0.3) as the other. Shared features (0.3 to 0.7) are left out, but the mixed bands
(0.1 to 0.3 and 0.7 to 0.9) are included, so some cross-model overlap is present by construction. A
level-2 shared feature would be a systematic pairing between features that each model holds privately.

| F | λ | shared, real | shared, null |
|---|---|---|---|
| 1024 | 0.2 | 35 | 26 |
| 1024 | 0.5 | 97 | 54 |
| 4096 | 0.2 | 1,408 | 832 |
| 4096 | 0.1 | 815 | 1,181 |
| 4096 | 0.5 | 1,310 | 1,222 |
| 1024 | 0.1 | 1 | 5 |

There is no consistent excess over the null (it ranges from 0.2x to 1.8x across settings, and the null wins at
λ=0.1), and no emotion signal (shared-class probes ≈0). The private features of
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
| c5 | 43,680 / 14,056 | pop, rock, electronic | 132 | 38 | 0.25 / 0.25 |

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

## 10. Controls (round 3): what survives

An independent review of sections 1 to 9 raised three problems. All three were tested on 2026-12-16.
1. Every stacking level also trains on fewer clips.
2. The clip-level null cannot memorise songs the way the real model can.
3. The probe was unstable on rare features, and nothing compared the shared class to a random feature set.

Probes here come from `reprobe.py`: float64 ridge, features active in fewer than 20 training songs dropped, held-out
songs only. Each model is compared with (i) a random subset of its own live features the same size as its shared class
(mean of 5 draws) and (ii) the shared class of its null. Everything (clustering, nulls, splits, probes) is computed
inside each cluster or subset. Numbers: `results/round3/reprobe.jsonl`, `results/round3/metrics_round3.jsonl`.

### 10a. Song-level null: most "sharing" is song binding, not cross-model agreement
The clip-level null gives each clip lyrics from a random other song. That breaks within-song repetition, so the real
model can memorise "this song's audio goes with this song's lyrics" and the null cannot. The song-level null pairs
every clip of song A with the lyrics of one fixed partner song B, which keeps the repetition and breaks only the
semantic pairing.

| Run | shared, real | shared, clip-level null | shared, song-level null | val FVU lyrics/audio, real vs song null |
|---|---|---|---|---|
| Level 1, dedup 84k, F4096 | 741 | 123 | **666** | 0.213/0.428 vs 0.211/0.429 |
| Level 2, cluster c0, F1024 | 127 | 49 | **156** | 0.318/0.463 vs 0.321/0.459 |
| Level 3, c0.2, F512 | 157 | 53 | **158** | — |

Against the song-level null the excess is about 1.1x at level 1 and gone at levels 2 and 3, and held-out
reconstruction is the same. Most features the decoder-norm criterion calls "shared" bind song identity across the
two models, and an arbitrary song-to-song pairing produces them just as well. The 4-7x excess in sections 1, 6 and 9
measures within-song repetition, not agreement between what BERT and MERT encode. Only a small residue (about 75 of
741 at level 1) could be genuine cross-model structure.

### 10b. Stacking vs random subsets of the same size

| Training set | clips | shared-class probe, energy | random same-size subset | null's shared class |
|---|---|---|---|---|
| Level 1 (dedup, F4096) | 395k | 0.03 | 0.28 | 0.00 |
| Random subsets (F1024), 2 draws | 40k | 0.42, 0.41 | 0.63, 0.58 | 0.24, 0.20 |
| Level-2 clusters c0, c2-c5 (F1024) | 38-49k | 0.25 to 0.33 | 0.52 to 0.58 | 0.13 to 0.20 |
| Random subsets (F512), 2 draws | 15k | 0.65, 0.51 | 0.67, 0.62 | 0.37, 0.15 |
| Level-3 sub-clusters, two branches (F512) | 5-19k | 0.25 to 0.59 | 0.40 to 0.67 | 0.04 to 0.39 |
| Random subsets (F512), 2 draws | 6k | 0.44, 0.69 | 0.59, 0.73 | 0.28, 0.48 |
| Level-4 sub-clusters, two branches (F256) | 4-7k | 0.26 to 0.48 | 0.41 to 0.51 | 0.00 to 0.22 |

Valence shows the same pattern. Unclustered random subsets of the same size reach the same or higher shared-class
probes than the stacked clusters at every level. The rise from level 1 to levels 2 and 3 is a data-size effect:
smaller sets give denser, more frequently firing features (median shared-feature firing rate is 0.02% of clips at
level 1 and 3 to 5% at level 3). Conditioning on the level above adds nothing measurable. The shared class also
never beats a random subset of the same size, so shared features are not especially emotional at any level. They are
somewhat more emotional than the null's shared class, but that comparison is size-confounded as well. Level 4 (two
branches) continues the same pattern.

### 10c. Emotion words, controlled
Template-embedded words (I feel ___), clustered on each crosscoder's code; ARI against 16 categories.

| Encoder | full code | shared features only |
|---|---|---|
| Raw BERT pooler (baseline) | 0.19 | — |
| Level 1 (dedup, F4096) | 0.13 | 0.05 |
| Level 2 clusters | 0.19 to 0.24 | 0.07 to 0.24 |
| Level 3 and 4 sub-clusters | 0.17 to 0.22 | 0.15 to 0.21 |
| Random subsets 40k / 15k / 6k | 0.20 to 0.21 | 0.10 to 0.21 |

(The null-label 99th percentile is ARI 0.015, so every row is far above chance.) The level-2 code does give visibly
clean word clusters: an anger cluster (angry, furious, enraged, livid, seething, fuming), a calm one (calm, peaceful,
serene, tranquil, mellow), a love one, a grief one, and a loneliness one (`results/emotion_words/`). But random subsets
of the same size do as well, and no crosscoder beats raw BERT by much. The level-1 code is worse than raw BERT
because its 4,096 features are so sparse on single words. This experiment repeats 10b: what looks like progress with
depth is the smaller, denser dictionary.

### 10d. Corrections to earlier sections
- 9c: the inputs include the mixed relative-norm bands, and there is no consistent excess over the null (fixed above).
- Section 3's human-rating probes overlap the probe's training songs and are optimistic (fixed above).
- 9e: the meta-SAE probe explanation was wrong; the old probe was unstable. Individual meta-features do carry energy
  (|r| up to 0.48), but no claim rests on the 512-feature probe.
- The old "all features" probe values on the 84k-scale runs are unreliable; with the fixed probe "all" is at or above
  every class (dedup: energy 0.78).

## Overall (corrected after section 10)
1. Emotion (Spotify valence and energy, human valence and arousal) is carried mostly by model-specific features,
   above all audio-only MERT features (energy probe 0.75 to 0.79). This holds in every run and every control.
2. A crosscoder's decoder-norm "shared" class is not evidence of cross-model agreement on its own. Against a
   song-level null, which keeps within-song repetition, most of the apparent sharing (4-7x over a clip-level null)
   disappears: 741 vs 666 at level 1, none at levels 2 and 3. Most shared features bind song or artist identity.
3. The few shared features carry no more emotion information than a random feature subset of the same size.
4. Hierarchical stacking (cluster on the level-above code, retrain inside each cluster, to level 4 on two branches)
   gives shared features with more emotion signal at each level. But size-matched random subsets do the same, so
   the trend comes from dataset size, not conditioning. Within-genre crosscoders (section 8) are open to the same
   confound.
5. Removing the shared layer by subtraction or projection does not remove sharing, which is consistent with point 2:
   sharing is song binding spread across many directions, not a subspace.
6. Methodological takeaways: crosscoder studies across models of the same items need an item-level null (not just a
   sample-level one) and size-matched controls for any subsetting or hierarchy, or they will overstate sharing and
   find spurious refinement.

## Caveats
- Music4All pairing is within-song, not time-aligned; the catalogue's is time-aligned but small.
- One seed per configuration so far; F=4096 on the catalogue is heavily overcomplete for 7k clips.
- The relative-norm thresholds (0.1 / 0.3 / 0.7 / 0.9) are a convention; the null comparison is what carries weight.
- Sections 6 to 8 use the raw 84k set, which holds many versions of one song; section 9 onward uses the deduplicated set.
- The 84k and residual sweeps ran 10 epochs; the within-genre ones 40.
- The "all features" probe on the 84k-scale runs subsamples 20k training songs and is unstable when there are more
  live features than that supports (it sometimes falls below a single class); compare the class probes instead.
- Level-3 probes rest on a few hundred test songs each.
