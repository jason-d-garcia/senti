# Crosscoder results (acts_c2)

Main crosscoder: F=512, lam=0.2, val L0 57.4, FVU lyrics 0.327, audio 0.556.

Feature classes: {"lyrics_only": 136, "audio_only": 143, "shared": 157, "mixed": 76, "dead": 0}

Shuffled-pair null: {"n_alive": 512, "n_lyrics_only": 201, "n_audio_only": 207, "n_shared": 53, "fvu": [0.2871000591960852, 0.5377406931810158], "l0": 62.6520874751491}

Emotion by class: {"shared": {"n": 157, "median_abs_r": 0.06717940226386353, "frac_abs_r_gt_0.2": 0.006369426751592357}, "lyrics_only": {"n": 136, "median_abs_r": 0.06007306049793551, "frac_abs_r_gt_0.2": 0.0}, "audio_only": {"n": 143, "median_abs_r": 0.1267324741184825, "frac_abs_r_gt_0.2": 0.18181818181818182}, "mixed": {"n": 76, "median_abs_r": 0.06242299776220295, "frac_abs_r_gt_0.2": 0.013157894736842105}, "shared_vs_lyrics_only_p": 0.05045486780949175, "shared_vs_audio_only_p": 0.9999999999999992}

Probes (test r): {"fused_v": {"shared": 0.33017180281851544, "lyrics_only": 0.1658213842056544, "audio_only": 0.44974137154882016, "all": 0.4259378013367645}, "fused_a": {"shared": 0.5636001925597228, "lyrics_only": 0.35956321854436063, "audio_only": 0.6963869069764178, "all": 0.7199970459832186}}

Separate SAEs: null