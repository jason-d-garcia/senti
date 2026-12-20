# Research log: Senti crosscoder (lyrics BERT x audio MERT)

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

### 2026-12-18: round 20, is the shared affect trained in? Base text encoders (Jason's request)
The review's main open question was this: Senti's lyrics BERT was *fine-tuned on valence/arousal*, so part of the
shared affect could be trained in. The frozen protocol (exp19 checks 1b, 1c and 2; the readout and human checks need
the fine-tuned space, so they are skipped) was rerun with lyrics embeddings from two text models never trained on
emotion. Everything else is identical: same windows, same clips, same MERT, same splits (2027, 42), same nulls.
- *Models:*
  - **bert-base-cased** (masked mean of the last layer), the exact network Senti's model was fine-tuned *from*.
  - **all-mpnet-base-v2**, a general sentence encoder.
  - Code: `extract_text.py`, `slurm/basetext.sbatch`. Data: `results/round4/exp20_{bert-base-cased,all-mpnet-base-v2}.json`.
- *Results (split 2027; matched null = first genre + decade + popularity, 50 draws):*

| | fine-tuned BERT (round 19) | base BERT | MPNet |
|---|---|---|---|
| genre-removed CCA r1 [CI] | 0.51 [0.47, 0.54] | 0.52 [0.48, 0.55] | 0.51 [0.47, 0.55] |
| CCA on matched different-song pairs, r1 | 0.32 | 0.29 | 0.28 |
| transfer AUC, sad | 0.74 | 0.74 | 0.72 |
| calm | 0.68 | 0.67 | 0.66 |
| love | 0.65 | 0.64 | 0.65 |
| happy | 0.62 | 0.63 | 0.63 |
| all four, p vs matched null | 0.02 | 0.02 | 0.02 |

  - *Strictest null* (full genre tag set + decade + popularity, all songs and mood-tagged-only, seeds 2027 and 42):
    - Base BERT passes for sad, calm, love and happy in all 4 settings.
    - MPNet passes in 15 of 16. The exception is happy on 2027 with all songs, p = 0.08, while mood-tagged-only gives
      0.71 (p = 0.02).
    - Energetic fails again for both. Dark is inconsistent, as before.
- **Verdict: the shared affect is not trained in.**
  - Lyrics models that never saw an emotion label give the same cross-model emotion transfer as the
    emotion-fine-tuned model, within noise, under the same strict nulls.
  - Fine-tuning on valence/arousal added essentially nothing to what is shared with MERT. The shared affect is
    emergent from lyrics text and audio.
  - This strengthens the report's core claim and removes the main caveat the review raised.

### 2026-12-18: checkpoint before stage 2, natural-language autoencoder (NLAE) on MERT
- **Goal:** read MERT's activations as text and rebuild them from that text, then check whether the confirmed
  emotion directions survive the text bottleneck and what they miss.
  - AV (activation verbalizer): MERT -> text.
  - AR (activation reconstructor): text -> MERT.
- **Plan, cheapest first:**
  1. **2a, bag-of-words NLAE** (running, round 21, about 1 GPU-hour or less).
     - Text = Last.fm tags, the only free text about the sound.
     - AV = MERT -> top-8 predicted tags. AR = MPNet(caption) -> ridge -> MERT.
     - Measures: variance explained by AR on true captions (the ceiling of words), on the round trip, and on a
       shuffled-caption null; plus the emotion directions' projection correlation and transfer AUC through the
       bottleneck.
  2. **2b, LM verbalizer** (the expensive step, several GPU-hours on P100).
     - A small instruction LM (Qwen2.5-0.5B or 1.5B, fp16 with LoRA) with a linear adapter mapping MERT song means
       to a few soft-prompt tokens.
     - Supervised warm start: generate the song's tag caption (and Spotify descriptors as words).
     - Then a reconstruction-driven phase: the AR score of the generated text is the reward, or select-best-of-n as a
       cheap stand-in for RL.
     - Compare with 2a on the same metrics.
  3. **2c, analysis.** Which emotion directions are describable (survive the round trip), what each direction's
     descriptions say, and the residual (MERT variance with no words).
- **Decision rule:** if 2a's round trip keeps less than half of the emotion directions' projection variance, 2b is
  the place to look for gains. If 2a already keeps most of it, 2b mainly adds fluent descriptions.

### 2026-12-18: round 21, NLAE stage 2a (bag-of-words autoencoder on MERT)
(`round4.py exp21`, `results/round4/exp21_nlae_bow.json`, split 2027)
- *Variance of whitened MERT explained on held-out artists:*
  - AR(true tag caption): **0.025**
  - AR(AV(activation)) round trip: 0.045
  - shuffled-caption null: -0.056
  - a direct ridge from all 300 tag indicators: 0.031
  - Tags carry only about 3% of MERT's (whitened) variance. Most of MERT has no tag-level words. The round trip
    scores slightly *above* true captions because AV is a linear read of MERT, so it leaks non-verbal information
    through which tags it ranks.
- *Emotion directions through the bottleneck.* Correlation of each audio-side direction's projection, real vs
  reconstructed (label-free):

| | true caption | round trip | shuffled |
|---|---|---|---|
| sad | 0.38 | 0.56 | -0.01 |
| calm | 0.39 | 0.59 | 0.01 |
| happy | 0.37 | 0.50 | 0.01 |
| love | 0.41 | 0.41 | -0.02 |

  - Transfer AUC on true-caption reconstructions (0.73 to 0.86) is **circular**: the captions contain the mood
    tags that define the labels. Do not use it.
  - On round-trip reconstructions the transfer AUC is 0.52 to 0.57 (love 0.40).
- *Verbalizer quality:* AV captions collapse toward frequent tags ("pop, rock, 80s, classic rock"). They get gross
  attributes right (female vocals, gothic/symphonic metal, acoustic singer-songwriter) but are generic.
- **Reading:**
  - Emotion directions are partly describable in tag words: r of about 0.4 with true tags, so about 15% of their
    variance.
  - By the decision rule, the round trip keeps well under half of the emotion-projection variance (r² 0.17 to 0.35),
    so stage 2b, an LM verbalizer with richer descriptions, is worth running.

### 2026-12-18: round 22, NLAE stage 2b (LM verbalizer reading MERT)
(`nlae.py`, `slurm/round22.sbatch`, `results/round4/exp22_nlae_lm.json` + `_adapter.pt`; split 2027; 3,000
held-out songs evaluated)
- *Setup:*
  - Frozen Qwen2.5-0.5B-Instruct, ClipCap-style (frozen LM, trained adapter only).
  - A trained MLP adapter maps the standardized MERT song mean to 8 soft-prompt tokens.
  - Target text per song: up to 8 Last.fm tags plus Spotify tercile words (energy, mood brightness, danceability,
    tempo).
  - 2 epochs on training artists; validation loss 1.13 -> 1.06.
  - AR: MPNet -> ridge -> whitened MERT, fit on true descriptions of training songs.
  - Null: the verbalizer fed another song's MERT.
- *Results:*

| | true description | **generated from MERT** | generated from another song |
|---|---|---|---|
| variance of whitened MERT explained | 0.037 | 0.062 | -0.052 |
| sad direction, projection r (real vs rebuilt) | 0.59 | **0.70** | 0.02 |
| happy | 0.54 | **0.65** | 0.04 |
| calm | 0.53 | **0.62** | 0.04 |
| love | 0.46 | **0.56** | 0.01 |
| bag-of-words round trip (round 21), for comparison | | 0.41 to 0.59 | |

- *Examples (held-out artists):*
  - OMD "Enola Gay": "new wave, 80s, synthpop; moderate energy, bright mood, somewhat danceable, fast". This
    matches the true description exactly.
  - Kriegsmaschine: "black metal, death metal; high energy, dark mood, not danceable".
  - Black Tongue (downtempo deathcore): "calm, dark mood, not danceable, slow". It correctly catches that the
    downtempo song is slow and low-energy despite the genre.
  - Jimmy Durante "As Time Goes By": "jazz, 1950s, oldies; calm, slow".
  - Danity Kane: "hip-hop, rap, female vocalists; high energy, danceable".
  - The null descriptions are fluent but unrelated.
- **Reading:**
  - The LM verbalizer gives readable, mostly correct descriptions of the *sound* from MERT alone.
  - Through text, it keeps **56 to 70% correlation (r² 0.31 to 0.49) of each confirmed emotion direction's
    projection**. That beats the bag-of-words round trip and even the true descriptions: the verbalizer writes the
    description MERT "expects", which removes tag noise.
  - Overall MERT variance through text stays small (6%). Most of MERT is not in this vocabulary (production, timbre,
    voice detail), and that is what the descriptions miss.
- *Caveats:*
  - The descriptions include Spotify-derived mood words, which are themselves audio features, so "dark/bright mood"
    is a vocabulary choice, not a discovery.
  - One seed; the "mood" word is often hedged to "neutral".
- *Next (stage 2c, not started):*
  - Per emotion direction, which words and descriptions move it, found by editing generated descriptions and
    re-encoding.
  - A reconstruction-driven phase (best-of-n generation scored by AR) to push FVE up.
  - Free-form descriptions instead of a template, e.g. from a larger LM's captions as targets.

### 2026-12-18: round 23, post-training the verbalizer toward MERT's emotion signal (Jason's request)
(`nlae_post.py`, `slurm/round23.sbatch`, `results/round4/exp23_nlae_post.json`; adapters `exp23_nlae_post_{best_of_n,random_of_n}.pt`
on ORC; 3,000 held-out songs evaluated, split 2027)
- *Method: expert iteration from the round-22 adapter.*
  - 2 rounds × 8,000 training songs × 6 sampled descriptions (temperature 0.9).
  - Reward = minus the squared error, z-scored per direction, between the real song's projections on the sad /
    happy / calm / love audio directions and those of AR(description). AR = MPNet -> ridge -> MERT.
  - Only template-valid samples count. Fine-tune on the best sample per song.
  - *Control arm:* identical, but trained on a random valid sample per song.
  - *Anti-gaming check:* AR2 = base-BERT -> ridge, never used in the reward.
- *Results:*

| | before (round 22) | **best-of-n** | random-of-n (control) |
|---|---|---|---|
| projection r via reward AR, sad / happy / calm / love | 0.69 / 0.64 / 0.61 / 0.54 | **0.85 / 0.80 / 0.78 / 0.78** | 0.67 / 0.62 / 0.63 / 0.47 |
| projection r via **held-out AR2** | 0.70 / 0.64 / 0.62 / 0.54 | **0.84 / 0.78 / 0.77 / 0.77** | 0.68 / 0.62 / 0.63 / 0.47 |
| wrong-song descriptions, projection r | about 0 | about 0 | about 0 |
| variance of MERT explained (AR / AR2) | 0.059 / 0.056 | 0.051 / 0.047 | 0.048 / 0.046 |
| tag F1 vs true tags | 0.29 | 0.22 | 0.23 |
| template valid / distinct descriptions | 1.00 / 0.77 | 1.00 / 0.66 | 1.00 / 0.56 |
| reward of chosen vs all valid samples, round 1 -> 2 | | -1.43 vs -2.70 -> -1.13 vs -1.88 | no gap |

- **Reading:**
  - Reward selection works and is not reward gaming. The emotion content of the descriptions rises from r 0.54 to
    0.70 to r 0.77 to 0.85, i.e. 59 to 72% of each emotion direction's variance now passes through the text.
  - The gain is the same under the held-out reconstructor the reward never saw.
  - Plain self-training on random samples gives no gain, so the improvement comes from selection, not from extra
    training.
  - Descriptions of the wrong song still carry nothing.
- *Cost:*
  - Tag accuracy drops (F1 0.29 -> 0.22), but the random arm drops almost as much (0.23), so most of the loss is
    self-training drift.
  - Descriptions become a little less varied (0.77 -> 0.66 distinct). The describer lists fewer genre tags and
    commits to clearer sound and mood words, e.g. "neutral mood" becomes "bright" or "dark".
  - Overall MERT variance through text dips slightly (0.059 -> 0.051). The text now spends its capacity on emotion.
- *Caveats:*
  - The mood vocabulary is Spotify-derived (audio features).
  - One seed per arm.
  - Whether the sharper mood words agree better with human ratings is untested.
  - Next steps: score the post-trained descriptions' mood words against the 83-song human study and Spotify; add a
    KL or tag-accuracy term to the reward to stop tag drift.

### 2026-12-19: round 24, post-training with a genre-drift penalty (Jason's request)
(`nlae_post.py --arms mood_genre_2 mood_genre_5 genre_only`, `slurm/round24.sbatch`, `results/round4/exp24_nlae_genre.json`.
Same base adapter, same 3,000 evaluation songs and settings as round 23. Reward = mood reward + λ × tag F1 against
the training song's true tags.)

| arm | held-out AR projection r, sad / happy / calm / love | tag F1 | distinct | FVE (AR2) |
|---|---|---|---|---|
| base (round 22) | 0.70 / 0.64 / 0.62 / 0.54 | **0.292** | 0.77 | 0.056 |
| mood only (round 23) | **0.84 / 0.78 / 0.77 / 0.77** | 0.215 | 0.66 | 0.047 |
| mood + 2 × genre | **0.84 / 0.78 / 0.78 / 0.73** | 0.241 | 0.64 | 0.049 |
| mood + 5 × genre | 0.82 / 0.76 / 0.74 / 0.68 | 0.252 | 0.56 | 0.049 |
| genre only | 0.67 / 0.62 / 0.63 / 0.51 | 0.251 | 0.62 | 0.049 |
| random pick (round 23) | 0.68 / 0.62 / 0.63 / 0.47 | 0.231 | 0.56 | 0.046 |

Wrong-song descriptions are at |r| ≤ 0.04 in every arm.

- **Reading:**
  - With λ = 2 the mood gains are fully kept (love a little lower) and a third of the genre loss is recovered.
  - λ = 5 recovers a bit more genre but starts to give mood back.
  - Even the genre-only arm reaches only F1 0.25, below the base 0.29. So the remaining loss is not caused by the
    mood reward: it comes from self-training on the describer's own samples. Every self-trained arm shortens its
    tag list from 3 or 4 tags to 2, and F1 against up to 8 true tags penalizes short lists.
  - Some genre fixes are visible, e.g. Bauhaus "70s, psychedelic" -> "new wave, 70s" and Arch Enemy -> "black
    metal, symphonic death metal". Others are not: Slaves still loses "post-hardcore".
- *Next fix (not run):* anchor the describer by mixing the supervised loss on true descriptions into each
  self-training round, or add a KL penalty to the base describer. That targets the self-training drift directly,
  rather than selection.

## Open directions (for Jason's approval; none started)
1. **Write up.** The arousal-axis result plus the methods story (song-level and matched-pairing nulls, size-matched
   controls) is a complete, defensible final project. Recommended.
2. ~~SAE inside the shared space~~ (round 7: genres compose from stable shared atoms, but the atoms are sub-scenes).
   The genre-removed variant was run as round 7b: no clean emotion atoms.
3. ~~Time-aligned catalogue clips~~ (done in round 6: no within-song tracking in 25 s excerpts).
4. **Other MERT layers.** Test whether the shared arousal axis is strongest at a different layer. This needs
   re-extraction, about 3 h of GPU time.
