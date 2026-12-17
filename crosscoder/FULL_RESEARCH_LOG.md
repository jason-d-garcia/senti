# Senti crosscoder: full research log (rounds 0 to 19)

*DL final project (proposal 5, the smaller version). Compiled 2026-12-16 evening (America/Denver). Due Thu 2026-12-17
at midnight MT.*

**Question.** Do Senti's lyrics model (BERT fine-tuned for valence/arousal, pooler, 768-d) and audio model
(MERT-v1-95M, layer 6, mean-pooled) share features? Do any of those shared features encode emotion?

**Data.**
- Senti catalogue: 2,568 songs with Whisper-aligned lyrics, and an 83-song human listening study.
- Music4All: 15k subset, then the full English set, deduplicated to 79,100 songs and 395,348 clips. Last.fm tags,
  Spotify metadata, artist-disjoint splits.

**Compute:** BYU ORC (P100). **Code:** `crosscoder/` on branch `claude/project-thread-w7c447`
(`train.py`, `round4.py` exp1 to exp18, `extract_m4a.py`, `extract_clap.py`, `slurm/`). **Raw results:** `crosscoder/results/`.

How this document is organized:
- **Part 0:** the bottom line and a one-row-per-round ledger.
- **Part A:** the original results report (rounds 0 to 3, with corrections).
- **Part B:** the chronological research log (standards, rounds 4 to 18, open directions).
- **Part C:** the literature review.
- **Part D:** file index.

---

## Part 0. Bottom line

> **Update 2026-12-17 (round 19, confirmatory).**
> - An independent review flagged several claims as overstated. See its claim audit in
>   `reviews/REVIEW_research_directions_2026-12-16.md` and adopt its wording for points 2 to 7 below.
> - A frozen run on a never-used artist split, with a stricter null (full genre tag set + decade + popularity,
>   mood-tagged negatives), confirms the core result:
>   - Audio predicts BERT's V/A readout: R² 0.08 [0.06, 0.10] and 0.11 [0.09, 0.13].
>   - **Sad, calm, love and happy** tag directions transfer zero-shot from lyrics to audio under every null.
>   - Energetic and dark fail.
> - The human-study arousal correlations are matched by a plain MERT energy probe (0.74), so they show the
>   directions are arousal, not something beyond it.

1. **Crosscoders mostly share song identity and genre, not emotion.**
   - Most of a crosscoder's "shared" features disappear against a song-level null, which keeps within-song
     repetition.
   - The features that survive it are genre and scene detectors. Only 3 to 12 beat a genre- or mood-matched null.
   - Hierarchical stacking looked like it refined emotion, but size-matched random subsets do the same.
   - (Rounds 1 to 5.)
2. **There is a real shared emotion signal, and it is dense and low-dimensional.**
   - CCA on mood-matched pairs finds an arousal axis: r 0.90 with BERT arousal, 0.52 to 0.75 with human arousal.
   - Emotion-tag directions transfer from lyrics to audio with genre removed (sad 0.76, calm 0.72, happy 0.65).
     Sad, calm, happy, love and energetic survive a genre + decade + popularity matched null.
   - The six emotion directions sit in circumplex order: circular correlation 0.93 with Spotify valence/energy,
     p = 1/720.
   - The plane cannot be split into independent or sparse 1-D parts. This is why SAEs and crosscoders split it into
     genre pieces.
   - (Rounds 4, 8, 10, 11, 11b, 14.)
3. **Valence is shared only when lyrics and music agree in mood; arousal is shared regardless.** For incongruent
   songs, "happy" transfer falls to chance. Sad and calm barely move. (Round 14.)
4. **Beyond valence × arousal, five more shared emotion families exist:** sensual/party, epic, tender/melancholic,
   chill and dreamy/psychedelic. Each survives a matched null on both splits after the plane is projected out, and
   lyrics and audio agree on the tag geometry (RSA 0.54 to 0.59 vs 0.22 to 0.26 null). (Round 17.)
5. **Label-free discovery** (CCA with confounds removed; UMAP + HDBSCAN):
   - It recovers valence and arousal first.
   - It finds two non-emotion shared axes: vocalist gender and how vocal or wordy a track is.
   - It finds a coarse cluster map of circumplex corners, with about 75% of songs in no cluster.
   - (Rounds 12 and 13.)
6. **A jointly trained model (CLAP) gives a few sparse shared features that survive strict nulls**, but they encode
   heaviness and intensity. CLAP carries *less* shared emotion than BERT × MERT. (Round 15.)
7. **Explanations of song picks:**
   - Crosscoder-feature explanations are faithful but genre-level, and the null crosscoders explain picks equally
     well (round 16).
   - Named-emotion explanations are valid against Spotify metadata (71 to 73% vs 51%) and give readable stories.
     They describe the pick rather than cause it (round 18).
8. **Refuted along the way:**
   - stacking refinement
   - emotion-word directions
   - a valence-specific CCA axis
   - mood-pair crosscoders
   - within-song (time-course) coupling
   - finer concepts in high graph-Fourier bands
   - engram atoms
   - "dark" under the strict null
   - new emotions from clustering (only "sensual", later confirmed in round 17)
9. **Methods contribution:** cross-model crosscoder studies need an item-level null, matched-pairing nulls (genre,
   mood, decade, popularity), size-matched subsets, random-feature baselines and held-out agreement. Without them,
   sharing and refinement are overstated.

## Round ledger

| Round | What | Verdict |
|---|---|---|
| 0 (12-07 to 12-14) | Pipeline; catalogue + Music4All 15k crosscoder sweeps | Shared features beat a clip-level null (later overturned) |
| 1 (12-14/15) | Full Music4All 84k; follow-ups A (residual) and B (within-genre) | Emotion is mostly in audio-only features |
| 2 (12-15/16) | Deduplication, projection, stacked crosscoders to level 4 (Jason's idea) | Apparent refinement with depth |
| 3 (12-16) | Independent review + controls | Song-level null removes most sharing; stacking trend = dataset size |
| 4 | CCA pairing ladder; BERT-readout predictability; held-out agreement; mood-pair CCA | **Arousal axis**; agreeing features are genre detectors |
| 5 | Mood-pair crosscoder | Negative |
| 6 | Fourier / within-song spectra (Jason) | Negative: sharing is between songs, not over time |
| 7 / 7b | SAE inside the shared space (Jason) | Genres compose from stable sub-scene atoms; no emotion atoms |
| 8 | Emotion-word vs BERT-readout removal; DC/AC split | Words do nothing; BERT's readout removes 60% of mood-pair sharing |
| 9 | Graph Fourier transform (Jason) | Low band = genre/energy; high bands carry nothing finer |
| 10 | Emotion-tag engrams vs LEACE (Jason) | Engrams fail; LEACE erases emotions selectively |
| 11 / 11b | LEACE emotion directions in depth; strict matched null | **Zero-shot lyrics->audio transfer; circumplex**; survives for sad, calm, happy, love, energetic |
| 12 | Label-free CCA discovery (Jason) | Valence + arousal recovered; new non-emotion axes (voice, vocal-ness) |
| 13 | UMAP + HDBSCAN (Jason) | Stable coarse map; no new emotions beyond tentative "sensual" |
| 14 | Irreducibility, circumplex order, congruence (lit review) | **Irreducible 2-D feature; circumplex p = 1/720; valence needs congruence** |
| 15 | CLAP vs BERT × MERT | Sparse shared features = intensity; less emotion than BERT × MERT |
| 16 | Crosscoder explanations of picks (Jason) | Faithful but genre-level; nulls equal |
| 17 | More emotions beyond V × A (Jason) | **5 more shared families on both splits** |
| 18 | Named-emotion explanations of picks (Jason) | Valid vs metadata; descriptive, not causal (review: baseline circular) |
| 19 (12-17) | Frozen confirmatory checks from the review: fresh split, strict null, human baselines | **Core result confirmed for sad, calm, love, happy**; human arousal r is generic |

---

# Part A. Original results report (rounds 0 to 3)


Run on BYU ORC, 2026-12-14. Per-run numbers: `results/sweep_*.jsonl`; per-dataset reports, figures and top songs:
`results/<dataset>_F<size>/`. Later sections were run on 2026-12-15/16 (see each section).

> **Read section 10 first.** Controls run on 2026-12-16 after an independent review overturn two headline claims of
> sections 1 to 9: (a) most of the "shared beyond chance" excess disappears against a song-level shuffled null, and
> (b) the stacking-level trend in emotion content is explained by training-set size. The sections below are kept as
> the record of what was run; section 10 and "Overall" give the corrected conclusions.

## A. Setup in one paragraph
Paired activations per clip: MERT-v1-95M layer 6 (mean over a 10 s clip, 5 s hop) and Senti's BERT valence-arousal
model (pooler output). **Catalogue**: 2,568 songs, 10,272 clips; lyrics are the Whisper words sung inside each clip
(time-aligned); clips with < 3 words dropped (about 8,650 left). **Music4All**: 15,000 random English songs, 74,962 clips;
lyrics are whole-song text, so each clip is paired with one 160-token window of the same song (not time-aligned).
Models: acausal L1 crosscoder (decoder-norm-weighted sparsity), the same objective on one source (SAE), and a
crosscoder on shuffled pairs (each clip's lyrics from another song) as the null. Sweep: F ∈ {512, 1024, 2048, 4096} ×
λ ∈ {0.02, 0.05, 0.1, 0.2, 0.5}, 80 runs per dataset. Songs split 80/10/10. A feature is lyrics-only if its lyrics
share of decoder norm is > 0.9, audio-only if < 0.1, shared if 0.3 to 0.7.

## A. 1. A crosscoder finds shared features beyond chance, much more clearly with more data

| Data, F, λ (val L0) | shared | shuffled-pair null | lyrics-only | audio-only |
|---|---|---|---|---|
| Music4All 15k, 4096, 0.2 (38) | **1,109** | 256 | 637 | 1,885 |
| Music4All 15k, 1024, 0.2 (36) | 52 | 17 | 289 | 635 |
| Catalogue, 4096, 0.2 (88) | 1,194 | 893 | 460 | 1,865 |
| Catalogue, 1024, 0.2 (58) | 158 | 110 | 166 | 606 |

On Music4All the paired crosscoder has 4.3x the null's shared features at F=4096, and the excess holds at every λ
(e.g. 816 vs 199 at λ=0.1). On the catalogue (7k training clips) the excess is only ~1.3x: too little data. Most
features are model-specific, and audio-only features outnumber lyrics-only ~3:1 everywhere.

## A. 2. Reconstruction cost of sharing a dictionary
At matched L0 the crosscoder's per-model FVU is close to the separate SAEs' (Pareto plots in
`fig_relnorm_pareto.png`): slightly worse on lyrics, about equal on audio. Sharing costs little.

## A. 3. Shared features do not line up with emotion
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

## A. 4. What the shared features are: genre and era
Top songs of Music4All shared features are tight genre clusters: death metal (Obituary, Cannibal Corpse, Gorguts),
thrash/black metal (Slayer, Destruction, Celtic Frost), metalcore/nu metal, Sinatra-era swing, bebop/vocal jazz,
folk/alt-country. Catalogue shared features pick out 1960s to 80s soft ballads and love songs. This matches the earlier
SAE-transplant result: what the two models share is style, not mood.

## A. 5. Separate SAEs as the baseline
Matching features across separately trained SAEs (best activation correlation, threshold = 99th percentile of a
shuffled-pair null) also finds many cross-model pairs (Music4All F=4096: 879 of 3,864 lyrics features matched), and
those matched features are no more emotional than the rest (median |r| 0.017 vs 0.022). The crosscoder gives a
direct per-feature shared/specific label and a null to compare against, which post-hoc matching does not.

## A. 6. Full Music4All (84,075 English songs, 420,206 clips)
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

## A. 7. Follow-up A: hierarchical / residual crosscoder
Idea: if the first crosscoder's shared layer is genre, subtract what it reconstructs from both models and train a
second crosscoder on the residual to find finer shared structure (related to feature splitting, Matryoshka SAEs and
stacked/residual SAEs). Result: the first layer's 1,170 features with relative norm 0.3 to 0.7 (808 of them alive; F=4096, λ=0.2)
explain only 0.6% of lyrics variance and 0.8% of audio variance. Removing them barely changes the data, and the
second crosscoder finds almost the same picture again: 767 shared vs 102 null, shared-class probes r≈0 for valence and
energy. So the shared layer is a sparse set of rare, specific features rather than a broad genre subspace, and linear
subtraction does not peel it off. A version that works would need to remove the *direction* of shared features from
the inputs (projection) or train the second layer on the first layer's codes; that is the natural next step.

## A. 8. Follow-up B: crosscoders within one genre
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

## A. 9. Round 2: deduplication, projection, and stacked crosscoders (all on the deduplicated 84k set)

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

## A. 10. Controls (round 3): what survives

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

## A. Overall (corrected after section 10)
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

## A. Caveats
- Music4All pairing is within-song, not time-aligned; the catalogue's is time-aligned but small.
- One seed per configuration so far; F=4096 on the catalogue is heavily overcomplete for 7k clips.
- The relative-norm thresholds (0.1 / 0.3 / 0.7 / 0.9) are a convention; the null comparison is what carries weight.
- Sections 6 to 8 use the raw 84k set, which holds many versions of one song; section 9 onward uses the deduplicated set.
- The 84k and residual sweeps ran 10 epochs; the within-genre ones 40.
- The "all features" probe on the 84k-scale runs subsamples 20k training songs and is unstable when there are more
  live features than that supports (it sometimes falls below a single class); compare the class probes instead.
- Level-3 probes rest on a few hundred test songs each.

---

# Part B. Research log (chronological)


Question: do Senti's lyrics model and audio model share features, and do any shared features encode emotion
(valence, arousal/energy)? This log records what was tried, in order, what each step showed, what was refuted, and why
the next step was chosen. Detailed numbers live in `RESULTS.md` and `results/`.
Times are America/Denver.

## Standing standards (adopted 2026-12-16 after round 3)
Every claim of cross-model sharing or emotion content must pass:
1. **Song-level null.** Each song's clips are paired with one fixed other song's lyrics (`train.py --kinds cc_songshuf`).
   This keeps within-song repetition. A sample-level null is not enough.
2. **Size-matched controls.** Any subset, cluster or hierarchy is compared with random song subsets of the same clip
   count, with the same F and epochs (`followup.py subset`).
3. **Random-feature baselines.** Any probe on a feature class is compared with a random subset of the model's own live
   features of the same size, and with the null model's same class (`reprobe.py`).
4. **Held-out songs only**, float64 ridge, rare features (fewer than 20 training songs) dropped (`reprobe.py`).
5. **An independent check** (a separate agent or a refutation test) before a positive finding goes into RESULTS.md.

## Timeline

### 2026-12-07: pipeline
- Built extraction (catalogue: Whisper word timestamps, 10 s / 5 s clips), crosscoder + SAE + clip-shuffled null, and
  analysis. Synthetic check with planted shared, lyrics-only and audio-only factors: 105 shared vs 40 null; planted
  valence recovered at r 0.97. The method can find shared structure when it exists.

### 2026-12-14: catalogue and Music4All 15k
- Catalogue (10k clips): 1,194 shared vs 893 clip-null. Music4All 15k (75k clips): 1,109 vs 256.
- Shared features looked like genre clusters (death metal, swing, jazz). Emotion was mostly in model-specific features.
- *Later refuted in part:* the clip-level null overstated sharing (see round 3).

### 2026-12-14/15: full Music4All 84k (420k clips)
- 808 shared vs 110 clip-null (7x). Shared features were song-identity detectors (remasters and covers of one song).
- First OOM fixed by batched evaluation; first analysis timeout fixed by `reduceat` song means and trimmed labels.

### 2026-12-15: follow-ups A/B
- Residual crosscoder (subtract the shared layer's reconstruction): it explains under 1% of variance, and the same
  picture returns.
- Within-genre crosscoders: 2-3x clip-null, with shared-class probes up to 0.47 energy.
- *Later refuted:* size confound (genre subsets are small) plus the clip-null problem.

### 2026-12-15/16: round 2 (Jason's stacking idea, projection, dedup)
- Dedup: 4,975 versions removed. 741 vs 123 clip-null; shared features became artist or scene identity.
- Projection of the top 2/8/32 shared directions: sharing survives.
- Stacking v1, a crosscoder on level-1 codes: no consistent excess.
- Stacking v2, k-means on the level-1 code then a crosscoder per cluster: level 2 at about 3x clip-null, shared-class
  energy probe 0.25-0.33. Level 3: 0.40-0.56. Interpreted as "identity -> style -> mood".
- Meta-SAE on decoder directions: meta-features group into energy axes, mostly from audio-only features.
- *Refuted in round 3.*

### 2026-12-16 (early morning): round 3, review and controls
- Independent review (Fable agent) flagged: the size confound, the clip-level null, unstable probe, no random-feature
  baseline, human-probe overlap with training songs, and several number and description errors. All text errors were
  fixed.
- **Song-level null:** 666 shared vs 741 real at level 1; 156 vs 127 at level 2; 158 vs 157 at level 3. Held-out FVU
  was identical. **Refutes** "shared beyond chance" as cross-model agreement; it is song binding.
- **Size-matched random subsets:** shared-class probes on 40k / 15k / 6k random subsets (energy 0.41-0.69) match or
  beat the stacked clusters of the same size. **Refutes** the stacking trend; it is a data-size effect.
- **Random-feature baseline:** the shared class never beats a random same-size subset.
- **Emotion words** (240 words, 16 categories): stacked codes reach ARI about 0.2, the same as random subsets and as
  raw BERT. **Refutes** "cleaner emotion clustering with depth".
- Level 4 (two branches) followed the same size-driven pattern.
- **What survives:** emotion is mostly in audio-only features (energy probe about 0.78). There is also a methods
  lesson: item-level nulls and size-matched controls are required for crosscoders between models of the same items.

### 2026-12-16 (night to early morning): round 4, three experiments judged by held-out agreement
A Fable agent proposed three designs. All three replace the decoder-norm definition of "shared" with agreement on
held-out songs. A song-level null scores about zero on that by construction.
- New standard from here: **artist-disjoint splits** (`train.py --artist-split`; 63k/8k/8k songs). Since dedup, the
  binding happens at artist level, so a song split still leaks.
- New nulls: genre-matched and mood-matched song pairings, always with a different artist
  (`train.py` kinds `*_genreshuf`, `*_moodshuf`; `round4.partners`).
- Human test: zero-shot on the catalogue listening study. Songs whose title appears in Music4All training are dropped,
  which leaves 83 songs. 95% bootstrap CIs.
Code: `round4.py`, `slurm/round4*.sbatch`. Numbers: `results/round4/`.

**Exp 1: CCA on song means with a ladder of pairing nulls.** Each side is PCA-whitened to 128 dims, then ridge CCA.
The score is the sum of the top 10 held-out canonical correlations (seed sd at most 0.05).

| Pairing | raw | genre regressed out |
|---|---|---|
| a. random partner song | -0.02 | -0.02 |
| b. same first genre tag | 1.14 | 0.03 |
| c. same genre + same Spotify valence x energy quintile | 1.62 | 0.57 |
| c2. same genre + same BERT-predicted (lyrics) valence x arousal quintile | 1.89 | 0.91 |
| d. real pairing | 3.50 | 2.73 |

- Matching songs on mood alone, within genre and across artists, reproduces a clear part of the cross-model
  correlation: 0.57 to 0.91 out of 2.73 after genre is removed. Genre alone gives nothing once it is regressed out.
  Mood measured from the lyrics model only (c2) works better than Spotify's audio-derived mood, so this is not just
  audio loudness leaking.
- The top 8 lyrics-side canonical variates predict Spotify valence better than the top 8 lyrics PCs (held-out r 0.44
  vs 0.36; genre removed 0.36 vs 0.28; random 8-dim projections 0.11).
- Zero-shot on human ratings (n=83):
  - Audio-side CCA variates to human valence: r 0.38 (CI 0.16 to 0.56), vs 0.24 for audio PCs.
  - Lyrics-side variates to human arousal: r 0.38, about the same as PCs (0.42).
  - Lyrics-side variates to human valence: r 0.12 (CI crosses 0).
- About 1.8 of the 2.73 remains unexplained by genre or mood (d minus c2). That share is song, scene or topic
  agreement beyond the first genre tag.
- **Refutation (round 4c).** Two stricter checks. First, partners must share the song's *full* genre tag set, not
  just the first tag. Second, genre *and* Spotify energy are regressed out of both sides.

  | Pairing | genre removed | genre + energy removed |
  |---|---|---|
  | b2. same full tag set | 0.52 | 0.49 |
  | c3. same full tag set + same BERT mood bin | 1.00 | 0.90 |
  | c. same first genre + same Spotify mood bin | 0.57 | 0.34 |
  | c2. same first genre + same BERT mood bin | 0.91 | 0.78 |
  | d. real | 2.73 | 2.60 |

  - Fine genre explains more than the first tag does (0.52). Lyric mood still adds about 0.4 to 0.5 on top of it
    (c3 minus b2), with seed sd 0.03. c3 has fewer matched pairs (39k vs 51k train), which would lower its score,
    not raise it.
  - Removing energy cuts the Spotify-mood rung (0.57 to 0.34) but barely touches the lyric-mood rung (0.91 to 0.78).
  - **Survives:** songs whose *lyrics* carry the same valence/arousal share cross-model structure beyond fine genre
    and beyond audio energy.

**Exp 2: is BERT's own valence/arousal readout unusually predictable from audio?** BERT's V/A head is applied to the
pooler, and ridge predicts it from MERT song means. This is compared with 200 random whitened directions, 200 random
raw directions and the top 50 PCs.
- Valence R2 0.17 and arousal R2 0.24. Both are above 100% of random whitened directions (median 0.01) and above 96%
  of the PCs.
- With genre and Spotify energy regressed out: 0.09 and 0.13, still above 100% of random directions. With the top two
  pooler PCs projected out: 0.08 and 0.26.
- Human test (n=83): audio predicting BERT arousal gives r 0.76 with human arousal. Its partial correlation given the
  audio-to-Spotify-energy path is 0.47. For valence it is 0.21 (CI -0.00 to 0.40), with partial 0.08.
- Reading: the direction the lyrics model uses for arousal is strongly and specifically encoded in audio, and the
  audio projection onto it tracks human arousal beyond Spotify energy. Valence is weaker and not established on human
  labels.
- *Caveat:* BERT's arousal head was trained on lyrics-only labels, but lyric arousal may itself correlate with genre
  loudness. The genre and energy covariate test lowers it but does not remove it.

**Exp 3: modality-dropout crosscoders, features selected by held-out agreement between the two encoder halves.**

| Model | selected vs song-level null | vs genre-matched null | vs mood-matched null |
|---|---|---|---|
| dropout F1024, seed 0 | 111 vs 3 | 11 vs 3 | 7 vs 3 |
| dropout F1024, seed 1 | 59 vs 3 | — | — |
| dropout F4096 | 33 vs 3 | 12 vs 3 | 3 vs 3 |
| plain crosscoder F4096 (artist split) | 24 vs 29 | — | — |

- Cross-reconstruction (encode from one model, decode the other) on held-out artists gives FVU 0.93 to 0.96, against
  1.00 for the null. That is real but small.
- Against the song-level null, dropout crosscoders find many agreeing features, and these beat same-size random
  features on Spotify probes (energy 0.75 vs 0.63). But the top features are genre and scene detectors: death metal,
  drill and rap, girl-group pop. Against a genre-matched null only about 11 survive, and against a mood-matched null
  essentially none.
- **Verdict:** sparse dictionary features capture cross-model agreement at the genre level. They do not isolate an
  emotion feature beyond genre and mood. The plain crosscoder finds no held-out-agreeing features at all.

**Follow-up (exp 4): mood-pair CCA, an identity-free shared subspace.** Exp 1 showed that mood-matched pairs carry
shared structure, so this fits CCA *only* on pairs of different songs by different artists. Each pair shares the full
genre tag set and the lyric-mood bin, with genre regressed out. No direction it finds can come from song or artist
identity. The control is the same fit on pairs matched on genre only.
- Applied to the real held-out pairs, its top two variates still correlate across models at 0.45 and 0.46.
- **Variate 1 is an arousal axis.** On the lyrics side it correlates 0.90 with BERT's arousal readout. On the audio
  side it correlates 0.37 with Spotify energy and 0.38 with Spotify valence.
  - Zero-shot on human ratings, n=83: lyrics side r 0.52 with human arousal; audio side r 0.75.
  - Its extremes are ballads (Westlife, Sheryl Crow, Within Temptation) at one end and Eurodance and J-pop (Alexandra
    Stan, Noisuf-X) at the other.
  - The genre-only control's first variate is instead a metal-vs-pop axis (Misery Index and Pig Destroyer vs SHINee),
    with BERT correlations of only -0.43 and -0.02.
- **Variate 2 is valence-flavoured.** It correlates 0.56 with BERT valence and -0.24 with BERT arousal. Its
  human-valence correlation is weak (0.14).
- The audio-side variates predict human valence at r 0.31 (CI 0.10 to 0.49), vs 0.12 (CI -0.09 to 0.32) for the
  genre-only control. The lyrics side does not reach significance on human valence (0.19, CI -0.01 to 0.38).
- With Spotify energy also regressed out, variate 1 still correlates -0.59 with BERT valence and -0.62 with BERT
  arousal, and 0.45 across models.
- *Caveats:*
  - The catalogue songs have no genre tags, so the human tests use un-residualized catalogue activations.
  - The "probe energy" rows in the energy-removed setting predict a target that was regressed out, so they are
    meaningless and should be ignored.
  - n=83 is small.

**Lessons so far**
1. Shared emotion structure exists, but it lives in a low-rank linear subspace (exp 1, exp 2), not in individual
   sparse features. The sparsity objective spends its features on genre and identity first.
2. The arousal direction is the most robust cross-model emotion signal: audio predicts the lyrics model's arousal
   readout specifically, and the human study confirms it. Valence is weaker throughout.
3. Matched-pairing nulls (genre, then mood) are the right ladder for any cross-model sharing claim. The song-level
   null alone still overstates sharing for dropout crosscoders by about 10x.
4. Training on mood-matched pairs of *different* songs turns the identity problem around: identity cannot be shared,
   so what the two models agree on is mood. This recovers a clean cross-model arousal axis that transfers to human
   ratings, and a weaker valence axis.

**Replication and valence check (round 4e)**
- *Second artist split (seed 7):* exp 4 replicates.
  - Variate 1 correlates 0.89 with BERT arousal; human arousal r 0.51 (lyrics side) and 0.76 (audio side).
  - Held-out real-pair canonical correlations are 0.47 and 0.43.
  - Extremes: Sara Bareilles and Annie Lennox ballads vs LMFAO, 2NE1 and Skrillex.
  - The genre-only control again gives a metal axis (Wolfheart, Abigor).
- *Valence-specific pairs:* partners matched on genre and arousal, compared with partners also matched on valence.
  - Arousal-only pairs already produce the arousal axis (0.94 with BERT arousal) and a variate tied to BERT valence
    (-0.45).
  - Adding valence matching barely changes the human-valence probe: 0.31 vs 0.25, with overlapping CIs.
  - **Refuted:** a valence-specific shared axis. The valence-looking variate is not driven by valence matching.
- **Final round-4 conclusion:** the lyrics model and the audio model share an *arousal* axis that is not song or
  artist identity, not genre (beyond full tag sets) and not just Spotify energy. It replicates across splits and
  predicts human arousal ratings zero-shot. Valence sharing is weak and not established.

### 2026-12-16 (early morning): round 5, mood-pair crosscoder (the sparse analogue of exp 4)
- Partners were matched within each artist split, always by a different artist.
  - *Mood pairs:* same full genre tag set and same BERT valence x arousal bin. 45k of 79k songs found a partner.
  - *Genre-only twin, used as the null:* same full genre tag set only. 61k songs found a partner.
- Plain and modality-dropout crosscoders were trained at F256 and F1024. Features were scored by held-out
  agreement between the two encoder halves on *real* pairs (`round4.py exp3`). Numbers:
  `results/round4/exp5_moodpair_cc.json`.
- Agreeing features, mood vs genre twin: 1 vs 3 (F256), 2 vs 3 (dropout F256), 4 vs 11 (F1024), 2 vs 3 (dropout
  F1024).
- Cross-reconstruction FVU: 0.95 to 0.98 vs 0.98 for the twin.
- The few agreeing features are again metal and death-metal detectors.
- **Negative.** Training a sparse crosscoder on mood-matched pairs does not produce sparse emotion features. The
  arousal axis that CCA finds on the same pairs is spread over many features, not concentrated in a few.
- *Caveat:* mood matching drops 43% of songs, so the mood model trains on fewer clips (226k vs 304k).

**Overall lesson after rounds 4 and 5:** Cross-model emotion sharing is real for arousal, and it is low-rank and
linear. With identity removed, CCA recovers it. Sparse dictionary objectives (crosscoders, with or without dropout,
on real or mood-matched pairs) do not isolate it. They spend their capacity on genre and identity.

**Proposed next directions after round 4**
- A. ~~(done in round 5, negative)~~ *Mood-pair crosscoder.* Train the sparse crosscoder on the exp-4 mood-matched pairs instead of real pairs, with
  a genre-only-pair twin as its null, and test whether sparse features now separate emotions (for example sad
  ballad vs angry metal). This is the direct sparse analogue of exp 4. About 1 h.
- B. ~~Replication on a second split~~ (done, replicates). C. ~~Valence-specific pairs~~ (done, refuted).

### 2026-12-16 (morning): round 6, Jason's signal-analysis idea (Fourier decomposition)
- *Where it applies:* feature indices have no order, so a Fourier transform across features is undefined in any
  useful sense. Time is ordered. The catalogue has 5 s clips at a 2.5 s hop with Whisper-aligned lyrics, so lyrics and
  audio are paired moment by moment. There are 10 clips (about 25 s) per song, for 2,191 songs.
- *Method (`round4.py exp6`):*
  - Project every clip onto the top 4 mood-pair CCA variates (fit on Music4All as in exp 4), giving a lyrics-side and
    an audio-side time series per song.
  - (1) Pooled within-song correlation of the two series, with song means removed.
  - (2) DFT cross-spectral coherence per frequency bin.
  - Nulls: circular shifts of the lyrics series, and another song's series. The genre-only-pair CCA is the control.
- *Result:* within-song correlation is 0.02 for the arousal variate. The circular-shift nulls range from -0.017 to
  0.021, and the other-song null is -0.025. All variates and both CCAs give |r| at most 0.04, and coherence is at most
  0.005 in every bin.
- **Negative.** The shared arousal axis is a between-song property (what kind of song it is). It does not track
  moment-to-moment changes within a 25 s excerpt.
- *Caveats:*
  - Excerpts are short (10 points per song), so only 5 frequency bins exist and slow section-level changes (verse to
    chorus) are mostly out of reach.
  - The circular-shift null is uninformative for coherence: a common shift changes only phase, so its coherence equals
    the real one by construction. The within-song correlation is the valid test.
  - Lyrics windows within a song overlap heavily, which damps lyric variation.
- Other readings of the idea, not run: spectral (graph) decomposition of the feature co-activation matrix would mostly
  recover the genre clusters seen in the meta-SAE. CCA is already the spectral decomposition of the cross-covariance.

### 2026-12-16 (morning): round 8, removing emotion-word directions (vector vs frequency removal)
Jason asked whether emotion words give something that can be subtracted out, and whether a Fourier-style removal works
better than plain vector subtraction (`round4.py exp8`, `results/round4/exp8_word_removal.json`).

**(a) Vector removal.** The 240 emotion words were run through Senti's BERT using the "I feel ___" templates. In the
lyrics model's whitened song-mean space, directions were built and projected out of the lyrics side. Three things
were then re-measured: real-pair CCA (top-10 sum), mood-pair CCA (the identity-free emotion sharing) and lyrics probes.

| Removed | real CCA | mood-pair CCA | lyrics to Spotify energy | lyrics to BERT arousal |
|---|---|---|---|---|
| nothing | 3.50 | 1.00 | 0.42 | 1.00 |
| 2 word directions (valence +/-, arousal high/low) | 3.47 | 1.01 | 0.42 | 0.98 |
| 2 random directions (10 draws) | 3.46 | 0.98 | 0.41 | 0.99 |
| 15 word-category directions | 3.38 | 0.97 | 0.41 | 0.97 |
| 15 random directions | 3.25 | 0.88 | 0.38 | 0.92 |
| 15 directions, word labels shuffled | 3.40 | 0.99 | 0.41 | 0.98 |
| **BERT's own V/A readout (2 directions)** | **2.97** | **0.40** | **0.20** | 0.00 |

- **Emotion-word directions remove nothing beyond chance.** The 15 category directions remove even less than random
  directions. The directions emotion words occupy (as short sentences) are not where the model stores the emotion of
  whole songs' lyrics.
- The model's own 2-dimensional V/A readout removes 60% of the identity-free mood-pair sharing and halves the
  lyrics-to-energy probe. Random 2-direction removal costs 2%.
- **Conclusion:** the shared emotion signal sits on the lyrics model's trained V/A readout axes, and word probes do
  not find those axes.

**(b) Frequency-domain removal.** The only ordered axis is time (catalogue 5 s clips), so each song's series of the
top real-pair CCA variates was split into its DC component (song mean) and the AC remainder.
- Cross-model correlation in the DC part: 0.27, 0.47, 0.20, 0.16 (variates 1 to 4). In the AC part: 0.07, 0.04,
  0.01, 0.11.
- The DC part holds 70 to 84% of the audio-side variance but only 28 to 37% of the lyrics side (lyric windows change
  more within a song).
- **Conclusion:** a low-pass filter (keep the song mean) keeps the shared signal, and a high-pass filter removes almost
  all of it. As a removal tool, frequency filtering separates "what kind of song" (shared) from "what happens in the
  moment" (mostly not shared). It does not isolate emotion from genre, because both are DC.
- *Caveat:* these are 25 s excerpts. The small AC correlations (up to 0.11) were not compared with a time-shift null
  here; round 6 found the mood-pair variates' AC correlation inside the null range.

### 2026-12-16 (morning): round 7, SAE inside the shared space (Jason's composition idea)
Question: can a higher-order concept such as a genre be broken into a few smaller shared concepts (Jason's
illustrative example: punk = "angry" + "guitar")? Code: `round4.py exp7`. Data: `results/round4/exp7_shared_sae.json`.
- *Shared space:* the mean of the two models' top-32 real-pairing canonical variates per song, with genre kept.
- *Model:* a TopK SAE (k=3; 32 or 64 atoms; two seeds) trained on training songs.
- *Test:* on held-out songs, each genre's centroid is decomposed with nonnegative greedy pursuit into 1 to 3 atoms.
- *Controls:* random unit atoms; random song groups of the same size; the same SAE trained on a single model's top-32
  PCA space (lyrics only, audio only).

| Space, atoms | genre centroid R2 with 1 / 2 / 3 atoms | random atoms | random song groups | atoms reused by 2+ genres | seed stability (median cos) |
|---|---|---|---|---|---|
| shared, 32 | 0.31 / 0.39 / 0.41 | 0.10 / 0.18 / 0.23 | 0.13 / 0.19 / 0.23 | 22 of 28 | 0.95 |
| shared, 64 | 0.38 / 0.47 / 0.50 | 0.14 / 0.25 / 0.34 | 0.17 / 0.28 / 0.35 | 27 of 40 | 0.74 |
| lyrics only, 64 | 0.25 / 0.35 / 0.39 | 0.18 / 0.31 / 0.40 | 0.17 / 0.28 / 0.33 | 27 of 47 | 0.86 |
| audio only, 64 | 0.34 / 0.43 / 0.48 | 0.15 / 0.26 / 0.35 | 0.19 / 0.31 / 0.40 | 23 of 45 | 0.96 |

- **Composition holds.** In the shared space, genres decompose into a few stable atoms that are reused across genres.
  This beats random atoms and random groups, and the lyrics-only space. It is only slightly better than the
  audio-only space.
  - Punk = atom 19 (enriched in punk, thrash metal, post-punk) + atom 18 (punk, pop punk, indie rock) + a third atom.
  - Metal = atom 27 (metalcore, death metal) + atom 6 (hard rock, classic rock) + atom 33 (post-hardcore, pop punk).
  - Hip hop = 3 atoms, R2 0.75. Death metal = R2 0.88.
- **But the constituents are sub-scenes, not emotions.**
  - Median |r| of the used atoms with BERT arousal is 0.06 to 0.08, *lower* than for the lyrics-only space's atoms
    (0.13).
  - Only two atoms read as emotional. Atom 30 (pop, hip hop, soul) has r 0.26 with BERT valence and 0.31 with BERT
    arousal. Atom 51 (folk, jazz, singer-songwriter) has r -0.31 with Spotify energy.
  - "Punk" is closer to "raw thrash/post-punk scene" + "pop-punk/indie scene" than to "angry" + "guitar".
- **Verdict:** partial support. Higher-order concepts *are* sparse compositions of shared parts, and those parts are
  stable and reusable. The parts are finer stylistic clusters, though, not affect + instrumentation. With genre left
  in the space, style dominates the SAE's budget, the same lesson as the crosscoders.

**Round 7b: the same SAE on the genre-removed mood-pair space** (16 dims, the exp-4 CCA). Data:
`results/round4/exp7b_moodpair_sae.json`.
- Genre centroids decompose no better than with random atoms (R2 with 3 atoms: 0.62 vs 0.54 to 0.58). That is
  expected once genre has been regressed out.
- Emotion atoms are still weak. The median |r| of used atoms with BERT arousal is 0.05. A few atoms lean emotional:
  - atom 14 (synthpop, new wave): BERT arousal -0.35, Spotify energy -0.30
  - atom 6 (alternative rock, post-hardcore, punk): BERT valence -0.26
  - atom 10 (metal, rap): BERT arousal 0.28
- **Verdict:** even in the identity-free, genre-removed shared space, a sparse dictionary slices the arousal axis into
  stylistic pieces instead of naming it. The shared arousal signal is best described as one dense linear direction.
  This is consistent with rounds 3 to 5.

### 2026-12-16 (morning): round 9, graph Fourier transform of the codes (Jason's Fourier idea, at one instant)
Code: `round4.py exp9`. Data: `results/round4/exp9_graph_fourier.json`.
- *Graph:* nodes are the 2,875 live features of the artist-split F4096 crosscoder. Edges link each feature to its
  10 nearest neighbours by co-activation across training songs.
- *Basis:* eigenvectors of the normalized Laplacian. Low eigenvalues are modes that are smooth over the graph (broad);
  high eigenvalues are sharp (specific).
- *Method:* each held-out song's standardized code is transformed and split into 5 equal-size bands.
- *Controls:* the same basis with nodes permuted (same spectrum, wrong graph); a random orthonormal basis; and the
  song-level-null crosscoder's own graph.

| Band (low to high) | genre accuracy (chance 0.19) | Spotify valence r | Spotify energy r | share of code energy |
|---|---|---|---|---|
| 0 (lowest) | 0.35 | 0.65 | 0.78 | 0.31 |
| 1 | 0.22 | 0.35 | 0.42 | 0.20 |
| 2 | 0.21 | 0.31 | 0.39 | 0.18 |
| 3 | 0.21 | 0.34 | 0.41 | 0.16 |
| 4 (highest) | 0.20 | 0.31 | 0.37 | 0.15 |
| any band, permuted graph or random basis | 0.29 to 0.30 | 0.52 to 0.56 | 0.66 to 0.69 | 0.20 |

- The graph basis is real structure. The low band concentrates genre and emotion well above any random band, and
  genre centroids put 60% of their energy in it (random: 20%).
- The lowest modes are broad axes:
  - Mode 1 is mellow indie vs Americana (valence r 0.33).
  - Mode 2 is extreme metal vs dance and rap (energy r -0.55).
  - Mode 3 is trap vs folk (energy r -0.36).
- **The hoped-for split did not appear.** The high-frequency bands do not carry finer emotional or instrumental
  concepts. They carry *less* of everything, below random bands. Genre and emotion sit together in the same
  low-frequency modes.
- **The song-level null's graph gives the same picture** (band 0: genre 0.35, energy 0.77). The co-activation graph's
  spectrum reflects how each model's features co-fire. It is not cross-model sharing.
- **Verdict:** the graph Fourier transform is a good *coarse-graining* tool, with broad axes in the low band. It does
  not decompose concepts into emotion and instrument parts, and it is not specific to cross-model structure.

### 2026-12-16 (midday): round 10, emotion-tag "engrams" and concept erasure (Jason's last idea)
- *Labels:* Music4All's Last.fm tags (`id_tags.csv`) were grouped into six emotion families by regex. Tagged songs in
  the dedup set: sad 1,066, calm 2,110, love 2,451, dark 518, energetic 811, happy 473.
- *Space:* the cross-model space, i.e. the top-32 real-pairing canonical variates for lyrics (u) and audio (v), as
  song means with the artist split.
- *Method,* for each emotion E (`round4.py exp10`, `results/round4/exp10_engram.json`):
  - **Engram:** a TopK SAE (32 atoms) is trained *only* on E's training songs. The 3 atoms that best pick out E on
    validation songs are E's engram, and their decoder span is projected out of both u and v.
  - **LEACE:** linear concept erasure of E. The variates are whitened, so this means removing the E-vs-rest
    mean-difference direction, separately in u and v.
- *Measured on held-out songs:* detection AUC for every family, which shows selectivity; cross-model CCA (top-10
  sum); and probes for Spotify valence/energy and BERT arousal.
- *Controls:* the same two pipelines with E replaced by random songs of the same size (3 draws), and 3 random
  directions.

| Erase | own-emotion AUC (before 0.76 to 0.85) | cross-model CCA (before 3.50) | random-song control CCA |
|---|---|---|---|
| engram, 3 SAE atoms | drops 0.01 to 0.07 | 3.04 to 3.40 | 3.16 to 3.21 (random dirs 3.14 to 3.25) |
| LEACE, 1 direction per side | to 0.46 to 0.55 (chance) | 3.11 to 3.34 | 3.36 to 3.45 |

- **The engram idea does not work as an eraser.** Engram atoms barely separate their emotion (validation AUC 0.53 to
  0.60). Removing them lowers detection of the target by only 0.01 to 0.07, and lowers cross-model sharing no more
  than random directions do.
  - The "happy" and "energetic" engram atoms lean toward arousal (r 0.17 to 0.33) and fire on disco, house, hip hop
    and reggae.
  - The "sad", "calm" and "dark" engram atoms are scene atoms (shoegaze, doom metal, post-punk).
  - The same lesson as rounds 3 to 9: a sparse dictionary on one emotion's songs learns that subset's sub-styles.
- **LEACE does work, selectively, and its side effects map the emotions.** One direction per side removes each
  emotion to chance while leaving most other emotions detectable. Each emotion's direction also carries 0.1 to 0.4 of
  cross-model correlation, against 0.05 to 0.14 when a random-song direction is erased.
  - Erasing **sad** or **calm** also takes out arousal: the BERT-arousal probe goes from 0.91 to 0.57 or 0.61, and the
    energy probe from 0.78 to 0.57 or 0.48. These tags sit on the shared arousal axis.
  - Erasing **happy** or **dark** takes out valence (probe 0.44 to 0.32) but not arousal.
  - Erasing **love** leaves both valence and arousal intact, yet still removes 0.38 of cross-model correlation. This
    is a third shared direction, probably lyrical topic rather than affect.
  - Erasing **energetic** removes the least shared structure (0.15).
- *Caveat:* LEACE detection going to chance is guaranteed by construction for linear probes. The informative results
  are the side effects (other emotions, V/A probes, cross-model CCA) and their comparison with random-song erasure.
- **Verdict:** emotions are linearly erasable from the shared space, one direction each, and that erasure is
  selective. Sparse "engrams" are not a reliable way to find or remove them. The shared space holds at least three
  emotion-related directions: arousal (sad, calm), valence (happy, dark) and love/topic.

### 2026-12-16 (afternoon): round 11, the emotion directions in depth
This round probes and tries to refute round 10 (`round4.py exp11`, `results/round4/exp11_leace.json`).
- *Setup:* three artist splits (seeds 42, 7, 13), the same 32-d canonical space, and the Last.fm emotion families.
  Each emotion's direction is its train-set mean difference (binary LEACE), taken separately on the lyrics side (u)
  and the audio side (v).
- *New null:* **genre-matched random songs**, i.e. random untagged songs with the same first-genre distribution as
  the emotion's songs (5 draws per split). This is stronger than round 10's plain random-song null.

**1. Erasure vs genre.** Erasing a direction from both sides lowers cross-model CCA (top-10 sum, base 3.40 to 3.50).
Values are the mean over 3 splits; spread across splits is at most 0.04.

| Emotion (songs) | drop, raw space | genre-matched null | plain random null | drop, genre regressed out | genre-matched null |
|---|---|---|---|---|---|
| sad (1,066) | 0.36 | 0.29 | 0.12 | **0.31** | 0.16 |
| dark (518) | 0.33 | 0.28 | 0.12 | **0.26** | 0.19 |
| happy (473) | 0.30 | 0.43 | 0.09 | **0.22** | 0.17 |
| love (2,451) | 0.38 | 0.48 | 0.11 | 0.24 | 0.21 |
| calm (2,110) | 0.34 | 0.38 | 0.12 | 0.27 | 0.28 |
| energetic (811) | 0.18 | 0.27 | 0.11 | 0.14 | 0.20 |

- **Refutation, partial:** in the raw space, round 10's "2 to 3x random" erasure effect is mostly genre. Genre-matched
  random songs remove as much or more for happy, love, calm and energetic.
- With genre regressed out, *sad* (about 2x its null), *dark* and *happy* still remove more shared correlation than
  genre-matched songs. Calm, love and energetic do not.

**2. Cross-model zero-shot transfer: the strongest result.** A logistic classifier for the emotion is trained on the
*lyrics-side* coordinates of training songs, then scored on the *audio-side* coordinates of held-out songs. The
canonical axes are paired, so this asks whether the emotion sits on the same shared axis in both models.

| Emotion | lyrics to audio AUC | audio to lyrics | lyrics to audio, genre removed | genre-matched null (genre removed) | plain random null |
|---|---|---|---|---|---|
| sad | 0.79 | 0.73 | **0.76** | 0.52 | 0.50 |
| calm | 0.77 | 0.68 | **0.72** | 0.54 | 0.51 |
| dark | 0.71 | 0.65 | 0.67 | 0.61 | 0.51 |
| happy | 0.71 | 0.68 | **0.65** | 0.54 | 0.51 |
| love | 0.73 | 0.71 | **0.63** | 0.51 | 0.50 |
| energetic | 0.67 | 0.66 | **0.63** | 0.53 | 0.51 |

- All six emotions transfer zero-shot from the lyrics model to the audio model above genre-matched nulls, on all
  three splits. Sad and calm transfer best (0.76 and 0.72 with genre removed, vs a null of about 0.53). Dark is the
  weakest relative to its null.

**3. Do the directions form an emotion map?** Cosines with reference directions are averaged over splits. BERT
directions are on the lyrics side; Spotify directions are on the audio side.

| Direction | BERT valence | BERT arousal | Spotify valence | Spotify energy | reading |
|---|---|---|---|---|---|
| sad | -0.44 | -0.76 | -0.67 | -0.67 | low arousal, negative |
| calm | 0.30 | -0.76 | -0.26 | -0.78 | low arousal, mildly positive |
| happy | 0.73 | 0.37 | 0.72 | 0.17 | positive valence |
| dark | -0.44 | -0.13 | -0.55 | -0.16 | negative valence |
| love | 0.43 | -0.20 | 0.06 | -0.40 | positive *lyrics*, soft *music* |
| energetic | 0.21 | 0.29 | -0.01 | 0.29 | weakly aroused |

- Cosines between emotion directions (lyrics side, seed 42): sad-calm 0.45, sad-dark 0.45, sad-happy -0.44,
  happy-dark -0.45, calm-energetic -0.21. On the audio side: sad-calm 0.59, sad-happy -0.46.
- Read together, this is a **valence x arousal circumplex in the shared space**: happy opposite sad and dark, calm
  near sad on the low-arousal side, and energetic opposite calm.
- **Love** is positive only on the lyrics model's valence (0.43) and is neutral on Spotify valence (0.06). Musically
  it leans soft (energy -0.40). That fits "love" being a lyrical *topic* with a typical soft sound, not an affect.

**4. Erasing from one model only.** Erasing from the lyrics side alone removes 70 to 90% of the cross-model CCA drop
of two-sided erasure. The direction is mostly the part of the shared axis that the lyrics model contributes.

**5. Human listening study (n=83, zero-shot, consistent across splits).**
- Audio side: sad r -0.73 with human arousal and -0.33 with human valence; calm r -0.69 with arousal; happy r 0.49
  with valence and 0.56 with arousal; love r -0.56 with arousal.
- Lyrics side, same signs and weaker: sad -0.53 with arousal; calm -0.49.
- Dark and energetic are weak (|r| up to 0.40).

**Verdict after round 11:**
- *Survives:* Last.fm emotion categories correspond to directions in the shared lyrics-audio space that transfer
  zero-shot from one model to the other beyond genre (AUC 0.63 to 0.76 vs about 0.53), replicate on three splits,
  line up as a valence x arousal circumplex, and predict human ratings.
- *Refuted:* the large raw erasure effect as evidence of emotion; it is mostly genre. Beyond genre, erasure is clear
  only for sad, and modest for dark and happy.
- *Caveats:*
  - Tags are sparse and noisy (regex families over user tags).
  - The genre-matched null controls the first genre tag only. Era, language and vocal style could still confound.
  - The human tests use un-residualized catalogue activations.

**Round 11b: a stricter null matching genre, decade and popularity.** The null now draws random songs with the same
first genre, release decade and popularity tercile (Music4All `id_metadata.csv`), on splits 42 and 7
(`results/round4/exp11b_leace_decade_pop.json`). All numbers are with genre regressed out.

| Emotion | lyrics to audio transfer AUC | stricter null | CCA drop on erasure | stricter null |
|---|---|---|---|---|
| sad | 0.76, 0.78 | 0.55, 0.57 | 0.31, 0.32 | 0.22, 0.22 |
| calm | 0.73, 0.72 | 0.53, 0.53 | 0.26, 0.29 | 0.26, 0.27 |
| happy | 0.63, 0.64 | 0.50, 0.53 | 0.21, 0.20 | 0.14, 0.12 |
| love | 0.65, 0.63 | 0.53, 0.51 | 0.23, 0.23 | 0.20, 0.27 |
| energetic | 0.64, 0.62 | 0.52, 0.53 | 0.11, 0.17 | 0.22, 0.19 |
| dark | 0.72, 0.58 | 0.65, 0.55 | 0.25, 0.28 | 0.20, 0.25 |

- **Cross-model transfer survives** for sad, calm, happy, love and energetic (0.10 to 0.23 above the null on both
  splits). Dark does not reliably beat its null.
- **Erasure beyond the null holds only for sad and happy.**
- **Final claim for the report:** emotion categories are encoded along shared, aligned directions in the two models.
  A detector learned from lyrics representations works zero-shot on audio representations. This goes beyond genre,
  era and popularity, and the directions organize as a valence x arousal circumplex that predicts human ratings.
  Removing a single direction is a weak tool for removing shared structure, except for sad.

### 2026-12-16 (afternoon): round 12, label-free discovery of shared axes (Jason's question)
Jason's question was whether this technique can discover *new* labels. None of the models saw the Last.fm tags:
MERT is self-supervised, BERT was trained on valence/arousal only, and CCA uses no labels.
- *Method (`round4.py exp12`, `results/round4/exp12_discovery.json`):*
  - Regress genre (top-30 first tags), release decade and popularity out of both models' song means.
  - Use artist splits and whiten each side, then run CCA on real pairs and keep the top 12 components.
  - *Check:* held-out canonical r, the same axes scored on matched pairs of different songs (same genre, decade and
    popularity tercile), a CCA fit on matched pairs, and stability across splits 42 and 7.
  - *Naming afterwards:* the Last.fm tags (all of them) most enriched at each end of each axis, metadata
    correlations, and top songs.
- *Generalization:* held-out r is 0.49, 0.47, 0.33, 0.32, then 0.20 or below (split 7: 0.53, 0.46, 0.34, 0.31).
  Scored on matched different-song pairs, these axes keep only 0.10 to 0.19 (comps 1 and 2) and under 0.09 after
  that. Most of their strength is specific to the song (topic, voice, scene), not to its covariate cell.
  - Components past 4 are weak (r 0.12 to 0.21) and unstable across splits (match |cos| 0.45 to 0.8), so only the
    first four are interpreted.

| Axis | held-out r | low end (enriched tags; songs) | high end | correlates | reading |
|---|---|---|---|---|---|
| 1 | 0.49 | black, death and doom metal | reggae, house, disco, dance, big beat | Spotify valence 0.43, danceability 0.39, BERT arousal 0.45 | **valence / dark-vs-danceable** (known) |
| 2 | 0.47 | black metal, nu metal, thrash | chillout, downtempo, soundtrack, soft rock, jazz (Opeth acoustic, Astrud Gilberto) | BERT arousal -0.51, Spotify energy -0.40 | **arousal / intensity** (known) |
| 3 | 0.33 | female-fronted, symphonic and gothic metal; Taylor Swift (Within Temptation, Flyleaf) | lo-fi, garage, blues rock, emo; "male vocalists" | weak | **new, not an emotion: vocalist gender and vocal style** |
| 4 | 0.32 | techno, house, industrial, electronica, post-rock (Daft Punk, Martin Garrix) | emo, math rock, pop punk, pop rock (The Get Up Kids, Michelle Branch) | BERT valence -0.24 | **new, not an emotion: instrumental/electronic vs wordy guitar-vocal songs** |

- **Recovered:** the two known emotion axes, valence and arousal, come out first with no labels at all. Even with
  first-genre regressed out, both are still entangled with subgenre (extreme metal sits at one end of each).
- **New:** two non-emotional shared axes, *voice* (female vs male, singer style) and *how vocal or wordy* a track is.
  Both make sense as things a lyrics model and an audio model would agree on.
- **Not found:** no new emotion category such as nostalgia or tension appears as a stable shared axis. The love/topic
  direction from round 10 is not among the top 4 unsupervised axes.
- *Caveats:*
  - Last.fm tags are mostly genre names, so the naming leans toward genre words.
  - Regressing out the first tag leaves subgenre.
  - The love/topic direction from round 10 may lie within the weak, unstable components.

### 2026-12-16 (afternoon): round 13, UMAP + HDBSCAN candidate concepts (Jason's clustering idea)
- *Method (`round4.py exp13`, `results/round4/exp13_clusters.json`):*
  - Same confound-removed shared space as round 12 (top 8 canonical variates; Z = mean of the standardized lyrics and
    audio sides).
  - UMAP to 10 dims on 30k training songs, then HDBSCAN (min cluster 150).
  - Held-out songs are assigned by kNN using Z, using the lyrics side only, and using the audio side only.
  - *Cross-model test:* agreement between the lyrics-only and audio-only assignments (Cohen kappa).
  - *Nulls:* CCA fit on random partner songs, and on matched different-song pairs (genre + decade + popularity).
  - *Stability:* a second UMAP seed and a second split.
  - *Naming afterwards:* enriched tags (all tags, and mood tags only), metadata, and songs near each cluster centre.
- *Global results:*

| | clusters | noise | UMAP-seed ARI | lyrics vs audio kappa |
|---|---|---|---|---|
| real, split 42 | 7 | 79% | 0.93 | 0.19 |
| real, split 7 | 5 | 74% | 0.93 | 0.20 |
| random-pair null | 2 | 98 to 99% | — | 0.00 |
| matched null (42 / 7) | 2 | 0% | 1.00 | 0.09 / 0.32 |

- *Clusters found on both splits (names are interpretations):*
  1. **Mellow / melancholy** (about 3,000 test songs, the largest). Tags: ambient, ballad, piano, chillout,
     beautiful, mellow, melancholy. Low BERT arousal (-0.55 to -0.65 sd) and low energy. Kappa 0.22 to 0.24.
  2. **Dance / party** (700 to 2,250). Tags: dance, house, techno, disco, k-pop; mood tag "sexy". High valence,
     arousal and danceability (BERT arousal +0.6 to +1.0 sd). Kappa 0.18 to 0.27.
  3. **Extreme metal / dark-aggressive** (700 to 950). Tags: black and death metal. Negative valence (BERT -0.7 sd),
     high energy, low danceability. Kappa 0.18 to 0.25.
  4. **Blues / reggae / garage / oldies** (470 to 720). Positive Spotify valence (+0.5 sd). Kappa 0.10 to 0.14.
  5. **Gothic / female-fronted metal** (580 to 950). Negative lyric valence (-0.6 sd), high energy; mood tag "epic".
     Kappa 0.13 to 0.16.
  - Split 42 only: **R&B / neo-soul / "sexy"** (980). High danceability and arousal.
- **Reading:**
  - Unsupervised clustering recovers a stable coarse emotion map: the corners of the valence x arousal circumplex
    (mellow/melancholy = low arousal; dance = positive and high; extreme metal = negative and high), plus two style
    pockets (blues/oldies, gothic metal).
  - The only new candidate mood is "sexy/sensual" (dance and R&B clusters), and it is not stable across splits.
- **Refutation:**
  - Most songs (74 to 79%) belong to no cluster. The shared space is a continuum with a few dense pockets, not
    discrete concepts.
  - The clusters' cross-model agreement (kappa about 0.2) clearly beats random pairing (0). It does *not* robustly
    beat the strict matched null, which forms one coarse two-way split with kappa 0.09 on one split and 0.32 on the
    other.
  - So the discrete clusters are a useful *map*, but cluster membership is not itself strong evidence of cross-model
    emotion. Round 11's continuous directions, with their zero-shot transfer, remain the stronger result.

### 2026-12-16 (evening): round 14, the shared emotion feature as one 2-D feature; valence congruence
These are lit-review directions 1 and 2 (`research/` lit review; `round4.py exp14`, `results/round4/exp14_plane.json`,
split 42). Plane = the mood-pair CCA variates 1 and 2 with genre removed (as exp4), on held-out songs.
- **(1a) Irreducibility.** Can any rotation split the plane into two independent 1-D parts, or into "one axis at a
  time" sparse support?

| plane | min mutual information over rotations | max mixture index |
|---|---|---|
| mood-pair plane | 0.039 | 0.19 |
| genre-only-pair plane | 0.030 | 0.19 |
| random 2-D planes of the shared space | 0.021 | 0.17 |
| Gaussian, same covariance | 0.017 | 0.16 |

  - No rotation makes the two coordinates independent. The emotion plane has the *most* leftover dependence of any
    plane tested.
  - No rotation gives sparse support either: the mixture index is at the Gaussian or genre level.
  - So it is a dense, irreducible 2-D feature in the sense of Engels et al. This is why SAEs and crosscoders split it
    into genre and scene pieces instead of finding "a valence latent" (rounds 5, 7b and 10).
  - Caveat: binned mutual information is crude, and the effect is modest.
- **(1b) Circumplex order.** Angles of the six tag directions in the plane are compared with the angles of the same
  tagged songs in metadata space. The comparison is Fisher-Lee circular correlation, with an exact permutation null
  over all 720 label orders.
  - Against Spotify (valence, energy), which is independent of both embeddings: **0.93, p = 0.0014** (1/720, the best
    possible).
  - Against BERT (valence, arousal): **0.75, p = 0.014**.
  - The plane arranges the six emotions in circumplex order (sad, dark, energetic, happy, love, calm around the
    circle).
- **(2) Valence congruence.** Held-out songs are split by whether lyric valence (BERT) and audio valence (Spotify)
  agree, defined as both in the top tercile or both in the bottom (n = 2,305), or sit at opposite extremes (n = 1,333).

| | congruent | incongruent | random, same size | energy-matched |
|---|---|---|---|---|
| mood-plane cross-model r, variates 1 / 2 | 0.54 / 0.60 | 0.35 / 0.29 | 0.44 to 0.45 / 0.46 to 0.47 | 0.44 to 0.45 / 0.46 to 0.48 |
| lyrics->audio transfer AUC, happy | 0.66 | **0.52** | 0.65 | 0.64 (congruent), 0.71 (incongruent) |
| dark | 0.78 | **0.61** | 0.71 | 0.73 |
| sad | 0.79 | 0.74 | 0.76 to 0.78 | 0.75 to 0.78 |
| calm | 0.67 | 0.77 | 0.72 to 0.74 | 0.74 |

  - **Valence transfer depends on congruence; arousal does not.** For the valence directions, happy falls to chance
    and dark drops 0.17 when lyrics and music disagree. The sad and calm directions, which load on arousal
    (round 11), barely move.
  - Energy matching does not explain this: energy-matched groups stay at 0.64 to 0.73.
  - This fits the music-psychology account: arousal is carried by both lyrics and sound, while valence is often set
    against the music.
  - *Caveat:* the groups are selected on valence agreement, so any valence-loaded axis gains correlation in the
    congruent group mechanically. The clean part is the contrast with the arousal-loaded directions, which face the
    same selection but do not change.

### 2026-12-16 (evening): round 15, CLAP (jointly trained audio-text) vs BERT x MERT
This is lit-review direction 5: sparse shared emotion units have only been seen in jointly trained models (CLIP).
- *Setup:*
  - `extract_clap.py`, with `laion/larger_clap_music` on the Music4All 15k subset (74,721 clips).
  - Same clip format as BERT x MERT: CLAP audio embedding of each 10 s clip, and CLAP text embedding of the same lyric
    window (the text encoder truncates at 77 tokens). Both are 512-d joint-space features.
  - Compared on the *same 15k songs* with BERT x MERT (`slurm/clap_analysis.sbatch`, `clap_directions.sbatch`).
  - *Crosscoders:* dropout crosscoder, F=1024, lam=0.2, 30 epochs, artist split. Nulls: song-shuffled,
    genre-matched and mood-matched. Score = held-out agreement above the null's 99th percentile (exp3).
  - *Emotion directions (exp11):* nulls are random-song directions and the genre + decade + popularity matched null;
    splits 42 and 7.
  - *Data:* `results/round4/exp15_{clap,bertmert}_{agreement,directions}.json`.
- **Crosscoder features beyond the strict nulls:**

| | song null | genre-matched null | mood-matched null | top agreement |
|---|---|---|---|---|
| CLAP | 45 vs 4 | **16 vs 4** | **13 vs 4** | 0.13 to 0.18 |
| BERT x MERT | 93 vs 4 | 5 vs 8 | 6 vs 9 | 0.30 to 0.40 |

  - CLAP has a few sparse cross-model features that survive genre- and mood-matching. BERT x MERT has none, which
    reproduces round 4's result at this scale.
  - CLAP's selected features still predict Spotify valence and energy above size-matched random features (r 0.27 and
    0.45, vs 0.08 and 0.05).
  - The top CLAP features read as *heaviness/intensity*, not emotion: Converge, Deftones and black-metal songs, energy
    r +0.35 to +0.40. Their agreement is weak (0.13 to 0.18).
- **Emotion-direction transfer, lyrics to audio, AUC with genre removed (split 42 / split 7):**

| | sad | calm | dark | energetic | happy | love |
|---|---|---|---|---|---|---|
| CLAP | 0.62 / 0.51 | **0.63 / 0.63** | 0.56 / 0.39 | 0.35 / 0.48 | 0.46 / 0.46 | 0.55 / 0.54 |
| BERT x MERT | **0.66 / 0.73** | **0.55 / 0.68** | **0.56 / 0.73** | **0.60 / 0.59** | 0.56 / 0.52 | **0.68 / 0.52** |
| strict null (range) | 0.42 to 0.59 | | | | | |

  - BERT x MERT directions transfer for more emotions. CLAP transfers only "calm" reliably.
  - CLAP's erasure effect is also smaller: the CCA drop with genre removed is 0.04 to 0.14, vs 0.09 to 0.33 for
    BERT x MERT.
- **Reading:**
  - Joint training buys a few sparse shared features that survive the strict nulls, but they encode timbral
    intensity, not emotion.
  - For emotion itself, the separately trained pair with an emotion-tuned BERT carries *more* shared signal.
  - So "sparse shared emotion units" did not appear even in CLAP on lyrics.
- *Caveats:*
  - CLAP's text tower was trained on captions, not lyrics, and sees only 77 tokens.
  - The 15k songs give few tagged examples (happy 86, dark 100), so per-emotion AUCs are noisy; several matched nulls
    are empty (nan).
  - This is one CLAP checkpoint, and the crosscoders use one seed.

### 2026-12-16 (evening): round 16, crosscoder "explanations" of song picks (Jason's request)
This is feature-level explanation in the style used for LLM outputs (`round4.py exp16`, `results/round4/exp16_explanations.json`).
- *Method:*
  - Dropout crosscoder (F=1024, artist split) song codes on Music4All.
  - *Pick* = nearest held-out song by another artist (cosine of codes), for 2,000 held-out queries.
  - *Explanation* = the 3 features contributing most to the query·pick dot product.
  - *Feature labels* come from the feature's top-100 training songs: enriched Last.fm tags, the strongest emotion
    family, and lyrics vs audio share of the encoder input.
  - The same pipeline runs on the song-shuffled and genre-matched null crosscoders.
- *Results:*

| | real | song null | genre null |
|---|---|---|---|
| top-3 features' share of similarity | 0.82 | 0.81 | 0.80 |
| pick's median rank after zeroing the top 3 / 3 random co-active / 3 largest query features | 1,447 / 4 / 896 | 1,612 / 3 / 1,048 | 1,466 / 3 / 907 |
| label hits a tag shared by query and pick (top 3 vs random 3) | 0.21 vs 0.12 | 0.19 vs 0.11 | 0.18 vs 0.12 |
| pick's tag Jaccard with the query (random song 0.03; raw-embedding cosine 0.086) | 0.083 | 0.071 | 0.073 |

- **Reading:**
  - The explanations are *faithful*: a handful of features carry the pick, and removing them moves it far more than
    random or largest-magnitude features do.
  - But faithfulness is equally high for the null crosscoders, so it is a property of sparse codes, not evidence of
    shared meaning.
  - The labels are what you would want to read, but mostly genre and scene. Examples:
    - Thin Lizzy "Suicide" -> Soul Asylum "Misery", because of a hard-rock/alt-metal feature (77%).
    - Scorpions -> Misfits, because of a speed/thrash-metal feature.
    - Saint Motel -> McFly, because of piano/acoustic singer-songwriter features.
  - Emotion barely appears: every top feature's correlation with an emotion family is |r| < 0.13.
  - Most explanation features are single-modality: lyrics share is about 0.03 or about 0.98, rarely in between.
  - The crosscoder's picks are no better than plain embedding cosine (0.083 vs 0.086 Jaccard), and only slightly
    better than the song-null model's (0.071).
- **Verdict:** crosscoder explanations work mechanically and give readable stories. However, they explain picks in
  genre and scene terms and do not beat the nulls on label validity. For emotion-level explanations, the named
  emotion *directions* (rounds 11 and 17) are the better vocabulary. Not done: explaining picks by projection onto
  those directions.

### 2026-12-16 (evening): round 17, decomposing the emotion space into more emotions (Jason's request)
(`round4.py exp17`, `results/round4/exp17_more_emotions.json`, splits 42 and 7)
- *Method:*
  - Every Last.fm mood tag with at least 150 songs: 18 tags (beautiful, mellow, sad, melancholic, melancholy, love,
    chill, chillout, dreamy, ethereal, atmospheric, psychedelic, epic, party, sexy, catchy, happy, summer).
  - For each tag: lyrics->audio transfer in the genre-removed shared space vs 5 genre + decade + popularity matched
    random-song draws.
  - Then the same **after projecting the valence x arousal plane out of both sides** (lyrics side: BERT V/A readout
    directions; audio side: Spotify valence/energy directions).
  - *Geometry:* RSA between the lyrics-side and audio-side tag-similarity matrices (vs label permutation and vs
    matched-null directions), and clustering of the beyond-V/A tags on their audio-side directions.
- *Results:*
  - With the plane removed, **8 tags still transfer above every matched-null draw on both splits**: beautiful,
    chill, chillout, epic, melancholic, party, psychedelic and sexy. Their AUCs beyond V/A are 0.57 to 0.75, vs null
    means of 0.46 to 0.59.
  - Strongest: party (0.70 / 0.75), sexy (0.78 / 0.65), psychedelic (0.65 / 0.71), chillout (0.70 / 0.66),
    melancholic (0.58 / 0.62), epic (0.59 / 0.60).
  - Not stable on both splits: sad, love, happy, dreamy, ethereal, atmospheric.
  - **The tag geometry agrees across models beyond V/A:** RSA 0.59 / 0.54, vs 0.22 / 0.26 for matched-null
    directions, permutation p < 0.002.
  - *Data-driven families* (audio-side clustering; similar on both splits):
    - tender/melancholic (beautiful, melancholic, mellow, sad, love)
    - chill (chill, chillout)
    - dreamy/psychedelic (psychedelic, dreamy, atmospheric)
    - epic (epic, ethereal)
    - sensual/party (sexy, party, catchy)
    - happy, on its own in split 7.
  - Dimensionality was not established: the significant tags' participation ratio (5.4 / 6.0) is no higher than for
    as many matched-null directions (5.1 / 7.1).
- **Reading:**
  - The shared space holds more than two emotion dimensions. Beyond the valence x arousal plane, lyrics and audio
    share directions for **sensual/party, epic, tender/melancholic, chill and psychedelic/dreamy**, and the tags keep
    the same relative layout in both models.
  - "Sensual" now replicates across both splits, which it did not in round 13's clusters.
- *Caveats:*
  - Only 5 null draws, so "beats every draw" is about p < 0.17 per tag and split. Requiring both splits tightens this.
  - Only a linear V/A plane is removed.
  - Chillout and psychedelic are half genre names (genre is regressed out, but only the first tag).
  - Tags are sparse (152 to 1,519 songs).

### 2026-12-16 (evening): round 18, explaining picks with named emotion directions (Jason approved)
(`round4.py exp18`, `results/round4/exp18_emotion_explanations.json`, splits 42 and 7, 2,000 held-out queries each)
- *Method:*
  - Genre-removed shared CCA space (32 dims).
  - Ten named concepts: valence and arousal (lyrics side: BERT readout; audio side: Spotify valence/energy), plus the
    8 beyond-V/A tags from round 17.
  - Each concept has its own lyrics-side and audio-side direction. A song's concept score is the mean of the two
    sides, z-scored.
  - Pick = nearest held-out song by another artist.
  - Explanation = the concepts with the largest query z × pick z, plus the concept that most disagrees.
- *Readable examples (split 42):*
  - Homeshake "Doo Dah" -> Mac DeMarco "Eating Like A Kid": **psychedelic** (+1.7 / +1.7), **chill** (+1.5 / +1.8),
    **low arousal** (-1.6 / -1.1).
  - Kelela "Bank Head" -> Britney Spears "Invitation": **sexy** (+1.1 / +2.3), **party** (+1.2 / +1.5).
  - Jonas Brothers "One Man Show" -> My Chemical Romance "Thank You for the Venom": **high arousal** (+1.5 / +1.2;
    the pick's audio side +2.3).
  - Ryan Adams "Oh My Sweet Carolina" -> Super Furry Animals "Hello Sunshine": **chill/chillout**, not epic.
  - Each explanation also gives a cross-modal form: the query's *lyrics* score next to the pick's *audio* score.
- *Checks:*

| | split 42 | split 7 |
|---|---|---|
| query-pick correlation of the 10 named concept scores | 0.60 | 0.60 |
| same, query vs a random song | 0.00 | 0.01 |
| same with matched-null directions (genre+decade+popularity random-song masks) | 0.51 | 0.49 |
| same with 10 **random unit directions** of the space | 0.61 | 0.63 |
| pick's mean rank after projecting out the top-2 concepts / 2 random concepts | 3.7 / 1.1 | 3.5 / 1.3 |
| top concept is valence or arousal: query and pick agree on Spotify valence/energy sign (vs random song) | 0.73 (0.51) | 0.71 (0.52) |
| query *lyrics* profile vs pick *audio* profile correlation | 0.30 | 0.32 |

- **Reading:**
  - The emotion explanations are *valid where they can be checked*. When the explanation says "both are
    high/low-valence or high/low-arousal", independent Spotify metadata agrees 71 to 73% of the time, vs 51% for
    random songs.
  - They are more emotion-specific than matched-null directions (profile correlation 0.60 vs 0.50).
  - They are *not* more specific than random directions. Near neighbours are close in every direction, so any set of
    10 directions shows agreement.
  - They are *not* very faithful. Ten concepts in a 32-dim space carry only a small part of the pick: removing the
    top two moves it from #1 to about #4, vs about #1 for random concepts.
  - So the emotion profile is an honest *description* of what two picked songs share emotionally, checked against
    metadata. It is not the mechanism of the pick; that is mostly genre and scene (round 16).
  - The tag-level check could not be run: the explaining tag is almost never on both songs (base rate under 1%).

### 2026-12-17 (afternoon): round 19, frozen confirmatory checks from the independent review
These are the three checks the independent review recommended (`reviews/REVIEW_research_directions_2026-12-16.md`,
directions 2 to 4) and Jason approved. The analysis was fixed in `round4.py exp19`'s docstring before running.
*Data:* `results/round4/exp19_confirmatory.json`. Split seed 2027 was never used before (earlier splits were 42, 7
and 13). CIs are 95%, from bootstraps over held-out artists (300 to 1,000 resamples). The matched nulls use 50
draws, so the smallest possible p is 1/51 = 0.02.
- **Check 1: fresh artist split (seed 2027).**
  - *Audio predicts BERT's own readout beyond first genre + Spotify energy* (held-out R²):
    - valence **0.079 [0.058, 0.099]**
    - arousal **0.113 [0.091, 0.134]**
    - 100 random lyrics directions as targets: mean 0.004, max 0.033
    - This replicates exp2 (0.09 / 0.13).
  - *Genre-removed CCA:*
    - held-out r1 to r3: **0.51 [0.47, 0.54]**, 0.48, 0.38
    - CCA fit and tested on genre + decade + popularity matched different-song pairs: 0.32, 0.19, 0.11
    - the real axes scored on matched test pairs: 0.18, 0.23, 0.15
  - *Zero-shot lyrics->audio transfer of the tag directions (genre removed; round-11b null, first genre + decade +
    popularity):*

| | sad | calm | love | energetic | happy | dark |
|---|---|---|---|---|---|---|
| AUC [CI] | **0.74 [0.70, 0.78]** | **0.68 [0.65, 0.72]** | **0.65 [0.60, 0.70]** | 0.64 [0.55, 0.71] | 0.62 [0.51, 0.74] | 0.65 [0.55, 0.75] |
| null mean / p95 | 0.54 / 0.59 | 0.56 / 0.58 | 0.52 / 0.55 | 0.56 / 0.61 | 0.50 / 0.56 | 0.61 / 0.70 |
| p | 0.02 | 0.02 | 0.02 | 0.04 | 0.02 | 0.22 |
| test positives | 116 | 252 | 213 | 70 | 53 | 45 |

  - The round-11b result replicates on untouched artists, with "dark" again failing.
- **Check 2: stricter null.** Null masks are matched on the *full* genre tag set + decade + popularity tercile,
  50 draws. A second variant trains and tests only on songs that carry some mood tag, which answers "the kind of
  song people mood-tag". Seeds 2027 and 42; entries are AUC (p).

| | sad | calm | love | happy | energetic | dark |
|---|---|---|---|---|---|---|
| 2027, all songs | 0.74 (0.02) | 0.68 (0.02) | 0.65 (0.02) | 0.62 (0.02) | 0.64 (0.04) | 0.65 (0.14) |
| 2027, mood-tagged only | 0.72 (0.02) | 0.71 (0.02) | 0.66 (0.02) | 0.70 (0.04) | 0.66 (0.20) | 0.68 (0.08) |
| 42, all songs | 0.76 (0.02) | 0.73 (0.02) | 0.65 (0.02) | 0.63 (0.04) | 0.64 (0.02) | 0.72 (0.04) |
| 42, mood-tagged only | 0.70 (0.02) | 0.69 (0.02) | 0.65 (0.02) | 0.72 (0.02) | 0.68 (0.06) | 0.75 (0.02) |

  - **Sad, calm, love and happy beat the strictest null in all four settings.** Energetic fails the mood-tagged-only
    test, and dark is inconsistent.
  - The two seeds share tagged songs, so they are not fully independent. Fixed split plus 50 draws gives p ≥ 0.02.
- **Check 3: human-study baselines** (seed-2027 space; 79 songs after removing titles seen in training).
  - |r| of the tag directions with human arousal (HA) and valence (HV), against 1,000 random unit directions and 50
    matched-null directions per tag:

| | r [CI] | random dirs mean / p95 | matched-null dirs mean / p95 |
|---|---|---|---|
| audio sad vs HA | -0.72 [-0.82, -0.60] | 0.19 / 0.44 | 0.56 / 0.67 |
| audio calm vs HA | -0.72 [-0.81, -0.61] | 0.19 / 0.44 | 0.55 / 0.62 |
| audio happy vs HA | 0.52 [0.34, 0.69] | 0.19 / 0.44 | 0.13 / 0.27 |
| audio happy vs HV | 0.51 [0.30, 0.67] | 0.13 / 0.30 | 0.34 / 0.47 |
| audio sad vs HV | -0.39 [-0.58, -0.18] | 0.13 / 0.30 | 0.20 / 0.30 |
| lyrics calm vs HA | -0.48 [-0.64, -0.28] | 0.14 / 0.31 | 0.34 / 0.43 |
| lyrics sad vs HA | -0.45 [-0.65, -0.23] | 0.14 / 0.31 | 0.28 / 0.39 |
| lyrics happy vs HV | 0.22 [0.01, 0.42] | 0.09 / 0.23 | 0.13 / 0.23 |

  - *Plain probes, for scale:*
    - MERT Spotify-energy probe vs HA: **0.74 [0.63, 0.83]**
    - MERT Spotify-valence probe vs HV: 0.32 [0.10, 0.50]
    - BERT arousal readout vs HA: 0.45 [0.26, 0.61]
    - BERT valence readout vs HV: **0.46 [0.24, 0.63]**
  - **Reading:**
    - Every audio-side direction and the lyrics-side sad and calm directions beat both random and matched-null
      directions for arousal.
    - But matched-null audio directions already reach about 0.55. A plain MERT energy probe does as well as the
      best tag direction (0.74 vs 0.72).
    - So the human arousal check confirms the directions *are* arousal directions. It does not show they add
      anything beyond what MERT already encodes as energy.
    - Lyrics-side happy vs human valence is weak (0.22, CI touching 0), while BERT's own valence readout gets 0.46.
- **Net (updates Part 0 of the full log):**
  1. The core positive result survives every check the review asked for. Audio predicts the lyric model's V/A readout
     (fresh-split CIs exclude zero). Tag directions for **sad, calm, love and happy** transfer zero-shot from lyrics to
     audio on untouched artists, beyond a null matched on full genre tag set, decade and popularity, and beyond the
     "mood-taggable song" confound.
  2. Energetic and dark do not survive.
  3. The human-study arousal correlations are real but generic: matched-null directions and a plain energy probe
     match them.
  4. Wording for the report: "a dense, low-dimensional shared affect signal (arousal strongest; sad, calm, love and
     happy directions transfer across models under strict nulls)".

## Open directions (for Jason's approval; none started)
1. **Write up.** The arousal-axis result plus the methods story (song-level and matched-pairing nulls, size-matched
   controls) is a complete, defensible final project. Recommended.
2. ~~SAE inside the shared space~~ (round 7: genres compose from stable shared atoms, but the atoms are sub-scenes).
   The genre-removed variant was run as round 7b: no clean emotion atoms.
3. ~~Time-aligned catalogue clips~~ (done in round 6: no within-song tracking in 25 s excerpts).
4. **Other MERT layers.** Test whether the shared arousal axis is strongest at a different layer. This needs
   re-extraction, about 3 h of GPU time.

---

# Part C. Literature review: shared emotion features between a lyrics model and an audio model


Senti crosscoder project (lyrics BERT fine-tuned for valence/arousal x MERT audio, Music4All 84k + 83-song listening
study). Written 2026-12-16. No experiments were run for this report.

## Bottom line

1. **Sparse, single-unit shared emotion features between two separately trained encoders probably do not exist in a form a
   dictionary can find.** The literature points the same way as rounds 3 to 13. Emotion in neural models is a dense,
   low-dimensional (valence x arousal) linear subspace. It is not a set of monosemantic sparse units. Cross-modal
   agreement between independently trained models is reliably *coarse*, at the level of category or genre. It is not fine-grained.
2. **A shared emotion feature does exist. It is just two-dimensional and dense.** Your strongest results are the CCA
   arousal axis, LEACE transfer from lyrics to audio, and the circumplex. These are the field's standard form of
   evidence for emotion representations. Anthropic's 2026 Claude emotion paper and other recent LLM papers use the
   same tools: mean-difference vectors, projecting out confound PCs, and V/A principal components.
3. **The one place sparse shared emotion units have been seen is in jointly trained multimodal models** (CLIP's
   "emotion neurons"). That is the best test of whether "sparse" is reachable at all (direction 5).

So the honest framing for the report: *"The shared emotion feature is a 2-D linear subspace, not a sparse feature. Sparse
objectives split it into genre and scene pieces, as the SAE literature predicts for multi-dimensional features."*

## 1. What the literature says (verified where marked)

**Emotion is low-dimensional and linear inside single models.**
- *Sofroniew, Kauvar, Saunders, Chen, ..., Lindsey (Anthropic, 2026), "Emotion Concepts and their Function in a Large
  Language Model."* Read on transformer-circuits.pub. They build emotion vectors from mean activations on emotion-laden
  stories, then project out the top PCs of emotionally neutral transcripts to remove confounds. "Top principal
  components encode valence ... and arousal." Steering is causal (blackmail, sycophancy). Emotion vectors are linear
  directions, not SAE features. The paper also cites Wu et al., who used SAEs and found an emotion space organized by
  V/A. **Relevance:** this is the same method family as your LEACE and readout-direction results, including the
  confound projection.
- *Choi & Weber (Harvard, 2026), "Latent Structure of Affective Representations in LLMs"* (arXiv 2604.07382, read).
  Gemma-2-9B, Mistral-7B and Llama-3-70B learn V/A-aligned emotion geometry. It is mildly nonlinear globally, but well
  approximated linearly locally.
- *Tigges, Hollinsworth, Geiger, Nanda (BlackboxNLP 2024), "Language Models Linearly Represent Sentiment."* Sentiment
  is one direction, and ablating it is causal (SST accuracy 100% to 62%).
- *Kuli (NeurIPS 2026 workshop), emotion steering in the Moshi speech model* (abstract read). Happy, angry and surprise
  steer along one shared direction, while sad is distinct. That matches your finding that sad and calm sit on the
  arousal axis. Single-author workshop paper, so weak evidence.

**SAEs are the wrong tool for dense or multi-dimensional features.**
- *Engels, Liao, Michaud, Gurnee, Tegmark (2024/25), "Not All Language Model Features Are One-Dimensionally Linear."*
  Irreducible multi-dimensional features, such as circles for days and months, exist. A circumplex is exactly this kind
  of feature, and SAEs tile it with many partial latents. This is the mechanism behind rounds 5, 7b and 10.
- *Kantamneni, Engels, Rajamanoharan, Tegmark, Nanda (ICML 2025), "Are Sparse Autoencoders Useful?"* SAE probes lose to
  plain logistic regression across data-scarce, imbalanced, noisy and shifted regimes. That matches your
  random-feature baselines.

**Cross-modal convergence is coarse.**
- *Huh et al. (ICML 2024), Platonic Representation Hypothesis.* Models trained on different modalities converge as they
  scale, but absolute mutual-kNN alignment is small (about 0.16).
- *Koepke, Zverev, Ginosar, Efros (2026), "Back into Plato's Cave"* (arXiv 2604.18572, read). Mutual-kNN alignment at
  fixed k collapses as the gallery grows from 1k to millions, and the trend with model strength saturates.
  Text-image models "share coarse semantic structure" but not fine-grained alignment. The same is reported for
  text-audio. **Relevance:** this is exactly your crosscoder picture. The models share genre and scene first, and only a
  thin low-rank emotion layer beyond that.
- *Jha, Zhang, Shmatikov, Morris (NeurIPS 2025), vec2vec.* Unsupervised translation between text-embedding spaces with
  no paired data, which is strong evidence of shared geometry *within* one modality.

**Cross-model sparse dictionaries work for categorical concepts.**
- *USAE (Thasarathan et al., ICML 2025)* and *SPARC (Nasiri-Sarvi et al., TMLR 2026)* align vision concepts across
  models. SPARC reports Jaccard 0.80 vs USAE 0.22 using Global TopK and cross-reconstruction. Their successes are
  objects, parts, colours and textures, which are discrete and categorical. Neither reports affective concepts. Your
  modality-dropout crosscoder is close to SPARC's recipe and reproduces its strength on categorical (genre) concepts.

**Music emotion: lyrics and audio carry partly different emotion.**
- *Laurier et al. (2008)*, from secondary summaries: lyrics plus audio helps for happy and sad, while anger saturates
  with audio alone. *Hu & Downie (ISMIR 2010)*: lyrics beat audio on several mood categories. *Delbouys et al. (2018,
  Deezer)*, snippet only: audio wins on arousal, and the two are equal on valence. A 2026 LLM zero-shot study gives
  arousal R2 of about 0.7 and valence near 0 or negative.
  **Relevance:** the field consistently finds arousal is acoustically obvious, while valence is split between lyrics and
  music and is often *incongruent* (sad lyrics over a bright track). Weak shared valence is the expected result, not a
  failure of the method.
- *MERGE (Louro et al., 2024)*: a public bimodal audio+lyrics dataset with Russell-quadrant labels (best bimodal F1
  81.7%). It is the natural external test set.
- *Layer-wise music SSL (Zhou et al., 2025, arXiv 2505.16306, read)*: for MusicFM and MuQ, Emomusic V/A probes peak at
  **middle layers (4 to 6 of 12)**. Genre peaks at layers 5 to 9 and singer at layer 1. I did not verify this for MERT
  itself.

**Music-model interpretability and steering.**
- *Singh, Cherep, Maes (2025)*: SAEs on MusicGen find genre, timbre and instrument features and can steer generation.
  Emotion is not among the highlighted features. A 2026 text-to-music diffusion paper (arXiv 2602.11910, snippet only)
  steers tempo, mood, voice gender and instruments.
- *Goh et al. (Distill 2021), "Multimodal Neurons."* CLIP has emotion neurons that fire on faces, text and symbols of an
  emotion. This is the main precedent for *sparse* cross-modal emotion units, and it arises under **joint**
  contrastive training.

## 2. Ranked directions

Fit is judged against Thursday 12-17 at midnight MT. "Fits" means existing song-mean matrices and CPU, under about 2 h.

### 1. Name it as a 2-D feature: an irreducibility test and a circumplex test (fits before the deadline; recommended)
- **Idea:** test formally that the shared emotion signal is one irreducible 2-D feature (Engels et al.). That turns
  "sparse features failed" into a positive claim.
- **Method:**
  - (a) In the mood-pair CCA plane (variates 1 and 2), compute Engels' separability and mixture index. Can the 2-D
    activations be written as a sum or mixture of 1-D parts? Rotate to maximum sparsity (ICA or varimax) and check
    whether any rotation gives near-disjoint support.
  - (b) Circumplex test: compare the angular order of the six Last.fm emotion directions with a psychology reference,
    the Warriner word V/A norms for "sad", "calm" and the others. Score with circular correlation.
- **Data/compute:** existing exp4 and exp11 outputs. Minutes on CPU.
- **Nulls:** the genre-only-pair CCA plane, random 2-D planes from the shared space, and permuted emotion labels for the
  circular correlation. Use genre+decade+popularity-matched null directions from round 11b.
- **Expected outcome:** the plane is irreducible (no sparse rotation), and the angular order matches the circumplex
  above the nulls. This gives one clean, defensible sentence for the report.

### 2. Valence congruence split (fits before the deadline)
- **Idea:** the music-emotion literature predicts weak shared valence because lyrics and music often disagree. Test that
  explanation directly.
- **Method:** split held-out songs by whether lyric valence (BERT) and audio valence (Spotify) agree, using terciles.
  Refit or rescore the mood-pair CCA and the LEACE happy/dark transfer on the congruent vs incongruent halves.
- **Data/compute:** existing. Minutes.
- **Nulls:** size-matched random halves, the genre-matched null as before, and an energy-matched split so arousal does
  not drive the difference.
- **Expected outcome:** valence sharing and transfer are clearly stronger in congruent songs and near null in
  incongruent ones. The story then becomes "valence is shared when the song agrees with itself", a real finding rather
  than a weak result.

### 3. Causal test via cross-model interchange intervention (fits if time allows, about 2 h)
- **Idea:** go beyond correlation in the style of DAS and causal abstraction (Geiger et al.). Fit a linear stitch
  from MERT song means into BERT's pooler (ridge, as in exp2), then feed it through BERT's own V/A head.
- **Method:** for song pairs, swap only the coordinate on the *audio-side* mood-pair arousal variate, which is not BERT's
  readout direction. Measure the change in BERT's predicted arousal.
- **Nulls:** swaps along random audio directions of equal variance, along the genre-only CCA axis, and along the
  top audio PC.
- **Caveat:** the stitch and head are linear, so effects partly follow from the geometry. Present it as "the audio
  arousal axis is the variable the lyrics model's head reads", not as mechanism discovery.
- **Expected outcome:** the arousal swap moves the head several times more than the controls do. Valence swaps are
  small.

### 4. Layer sweep with CKA/CCA across MERT and BERT layers (borderline: about 3 h GPU on Modal tonight, otherwise future work)
- **Idea:** music SSL models put emotion in middle layers. If the analysis used one MERT layer, the shared axis may be
  stronger elsewhere, and valence might appear at a middle layer.
- **Method:** re-extract all 13 MERT layers (song means only) and the BERT layers. Compute linear CKA and a song-mean
  mood-pair CCA per layer pair. Track the variate-1 correlation with human arousal and valence.
- **Nulls:** the genre-only-pair CCA per layer, and the song-level null for CKA. CKA is dominated by large-variance
  directions, which here means genre, so report debiased CKA plus the CCA ladder rather than raw CKA.
- **Expected outcome:** a peak in the middle MERT layers for arousal, and a modest valence gain at best.

### 5. Positive control in a jointly trained audio-text model (CLAP/MuLan) (future work, about a day)
- **Idea:** the only documented sparse cross-modal emotion units come from joint contrastive training (CLIP). Train an
  SAE on LAION-CLAP (music checkpoint) audio embeddings of Music4All and on its text embeddings of the lyrics. Ask
  whether single latents are emotional, both by tags and by BERT V/A, and whether the same latent fires from both towers.
- **Nulls:** the same genre-matched and mood-matched ladder, random-feature baselines and artist splits.
- **Expected outcome:** if CLAP has sparse emotion latents and BERT x MERT does not, the conclusion becomes "sparse
  shared emotion features need joint training". That is a cleaner and stronger claim than "none exist". If CLAP also
  lacks them, the negative result generalizes.

### 6. Unsupervised alignment (vec2vec-style) (future work)
- **Idea:** align lyrics and audio song-mean spaces with *no* pairs (adversarial plus cycle loss). Check whether the
  arousal axis maps onto itself.
- **Nulls:** a shuffled-geometry control, and the matching accuracy of random directions.
- **Expected outcome (per Koepke 2026):** coarse genre geometry aligns, while arousal aligns weakly or not at all.
  Either outcome is a direct test of the Platonic hypothesis for affect across modalities.

### 7. Time-resolved emotion with dynamic annotations (future work)
- **Idea:** round 6 failed partly because 25 s excerpts are too short. DEAM and PMEmo have per-second V/A, and PMEmo
  includes lyrics. Use full songs with section-level windows to test within-song tracking against human dynamic
  ratings.
- **Nulls:** circular shift by whole sections, and another song's series.
- **Expected outcome:** possible weak tracking of arousal at section scale (verse to chorus). Likely still null for
  valence.

### 8. Generation and steering demo (future work, the "cool" one)
- **Idea:** transfer the lyrics-derived arousal and valence directions into MusicGen's residual stream, building on
  Singh et al.'s SAE and steering setup, and run a small listening test.
- **Nulls:** random directions with the same norm, and a genre direction.
- **Expected outcome:** arousal steering is audible, since tempo and density are easy. Valence steering is weak, as
  everywhere else.

### Not recommended
- More sparse variants inside the shared space: Matryoshka, H-SAE, SPARC-style Global TopK, or semi-supervised anchored
  latents. Rounds 5, 7b and 10, together with Engels and Kantamneni, predict genre and scene splits again. Anchoring
  latents to V/A would only rebuild CCA with extra steps.
- Larger models alone. Koepke et al. find coarse-only alignment saturates with model strength.

## 3. Verification notes
- **Read in full or in part:** Anthropic 2026 (abstract, summary, methods excerpts), Koepke 2026 (abstract,
  introduction), Choi & Weber 2026 (abstract, introduction, related work), Zhou 2025 (results table), and the
  Kuli 2026 and MERGE abstracts.
- **From search summaries only:** SPARC, USAE, Engels, Kantamneni, Tigges, vec2vec, Singh 2025 (MusicGen SAE), Hu &
  Downie, Laurier, Delbouys, and Sun et al. 2026 (V/A steering, cited by Choi & Weber). Goh 2021 is from memory and is
  well known.
- **Not verified:** MERT's own best layer for emotion. Check the MERT paper or the MARBLE tables before citing a number.
- arxiv.org was read through the user-side browser because the cloud container blocks it.

---

# Part D. File index

- **Code:** `crosscoder/train.py` (crosscoders and nulls), `round4.py` (exp1 to exp18), `followup.py`, `reprobe.py`,
  `analyze.py`, `extract.py`, `extract_m4a.py`, `extract_clap.py`.
- **Jobs:** `crosscoder/slurm/*.sbatch` (one per round; CLAP: `clap_embed`, `clap_analysis`, `clap_directions`).
- **Results:** `crosscoder/results/round4/exp*.json`:
  - exp1 to exp4: ladder, readout, agreement, mood CCA
  - exp5 to exp10: rounds 5 to 10
  - exp11, exp11b: LEACE directions
  - exp12, exp13: discovery
  - exp14: plane
  - exp15_*: CLAP
  - exp16 to exp18: explanations, more emotions
  - Earlier sweeps: `crosscoder/results/sweep_*.jsonl` and per-dataset folders.
- **Data on ORC:** `~/senti-cc/data/` (`m4a_dedup/acts_dedup.npz`, `m4a_full/` song table and tags, `m4a/` 15k subset
  with CLAP acts, `runs/`, `results/round4/`).
