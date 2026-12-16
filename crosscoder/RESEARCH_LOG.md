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

## Open directions (for Jason's approval; none started)
1. **Write up.** The arousal-axis result plus the methods story (song-level and matched-pairing nulls, size-matched
   controls) is a complete, defensible final project. Recommended.
2. **Sparse coding *inside* the shared subspace.** Run an SAE on the 8-dim mood-pair CCA variates, to name emotion
   directions within the shared space. Cheap, about 30 min.
3. ~~Time-aligned catalogue clips~~ (done in round 6: no within-song tracking in 25 s excerpts).
4. **Other MERT layers.** Test whether the shared arousal axis is strongest at a different layer. This needs
   re-extraction, about 3 h of GPU time.
