# Crosscoder results (acts_dedup)

Main crosscoder: F=4096, lam=0.2, val L0 34.5, FVU lyrics 0.213, audio 0.428.

Feature classes: {"lyrics_only": 588, "audio_only": 1697, "shared": 741, "mixed": 742, "dead": 328}

Shuffled-pair null: {"n_alive": 3464, "n_lyrics_only": 601, "n_audio_only": 1882, "n_shared": 123, "fvu": [0.2032202113447241, 0.4246568664130457], "l0": 36.12034601375961}

Emotion by class: {"shared": {"n": 741, "median_abs_r": 0.004195570411793741, "frac_abs_r_gt_0.2": 0.0}, "lyrics_only": {"n": 588, "median_abs_r": 0.034331076380694325, "frac_abs_r_gt_0.2": 0.0}, "audio_only": {"n": 1697, "median_abs_r": 0.045813327502617046, "frac_abs_r_gt_0.2": 0.0011785503830288745}, "mixed": {"n": 742, "median_abs_r": 0.011072149794331885, "frac_abs_r_gt_0.2": 0.0}, "shared_vs_lyrics_only_p": 1.0, "shared_vs_audio_only_p": 1.0}

Probes (test r): {"fused_v": {"shared": 0.007820365878032313, "lyrics_only": 0.39812373659935474, "audio_only": 0.6398047274569674, "all": 0.39506187852275193}, "fused_a": {"shared": -0.005267315000136766, "lyrics_only": 0.4382440244297599, "audio_only": 0.7765736731251963, "all": 0.26951939088002935}}

Separate SAEs: null