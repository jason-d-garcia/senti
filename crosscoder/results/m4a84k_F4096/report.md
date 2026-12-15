# Crosscoder results (acts_m4a_full)

Main crosscoder: F=4096, lam=0.2, val L0 34.4, FVU lyrics 0.210, audio 0.426.

Feature classes: {"lyrics_only": 567, "audio_only": 1667, "shared": 809, "mixed": 634, "dead": 419}

Shuffled-pair null: {"n_alive": 3284, "n_lyrics_only": 571, "n_audio_only": 1809, "n_shared": 110, "fvu": [0.20062112766298926, 0.4222034210040489], "l0": 35.90482538624515}

Emotion by class: {"shared": {"n": 809, "median_abs_r": 0.004404946875299797, "frac_abs_r_gt_0.2": 0.0}, "lyrics_only": {"n": 567, "median_abs_r": 0.03476067769860487, "frac_abs_r_gt_0.2": 0.0}, "audio_only": {"n": 1667, "median_abs_r": 0.04560238979538601, "frac_abs_r_gt_0.2": 0.001799640071985603}, "mixed": {"n": 634, "median_abs_r": 0.011150051345135166, "frac_abs_r_gt_0.2": 0.0}, "shared_vs_lyrics_only_p": 1.0, "shared_vs_audio_only_p": 1.0}

Probes (test r): {"fused_v": {"shared": 0.024063724617210108, "lyrics_only": 0.4072128253086815, "audio_only": 0.632680334348964, "all": 0.5592729968593173}, "fused_a": {"shared": 0.0332398894063471, "lyrics_only": 0.45548279411287157, "audio_only": 0.7865231263019152, "all": 0.7277932467090364}}

Separate SAEs: {"n_lyrics_alive": 3247, "n_audio_alive": 4058, "null_99pct_best_r": 0.201999494433403, "n_lyrics_feats_matched": 454, "median_best_r": 0.12054417282342911, "median_abs_r_matched_lyrics_feats": 0.00791065379488946, "median_abs_r_all_lyrics_feats": 0.014075631738241424, "median_abs_r_all_audio_feats": 0.03586684317895257}