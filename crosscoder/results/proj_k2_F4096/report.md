# Crosscoder results (acts_proj_k2)

Main crosscoder: F=4096, lam=0.2, val L0 34.8, FVU lyrics 0.250, audio 0.444.

Feature classes: {"lyrics_only": 665, "audio_only": 1691, "shared": 764, "mixed": 676, "dead": 300}

Shuffled-pair null: {"n_alive": 3524, "n_lyrics_only": 707, "n_audio_only": 1827, "n_shared": 153, "fvu": [0.2384332563127404, 0.4348751648235146], "l0": 36.550510926750306}

Emotion by class: {"shared": {"n": 764, "median_abs_r": 0.004511407528547484, "frac_abs_r_gt_0.2": 0.0}, "lyrics_only": {"n": 665, "median_abs_r": 0.031952579815105485, "frac_abs_r_gt_0.2": 0.0}, "audio_only": {"n": 1691, "median_abs_r": 0.04476895557831407, "frac_abs_r_gt_0.2": 0.0011827321111768185}, "mixed": {"n": 676, "median_abs_r": 0.011963612670394317, "frac_abs_r_gt_0.2": 0.0}, "shared_vs_lyrics_only_p": 1.0, "shared_vs_audio_only_p": 1.0}

Probes (test r): {"fused_v": {"shared": 0.01961276504128742, "lyrics_only": 0.3915773559402893, "audio_only": 0.6419262725060103, "all": 0.5804718714715813}, "fused_a": {"shared": 0.0060924753566900325, "lyrics_only": 0.43102329312448184, "audio_only": 0.7728440252623865, "all": 0.7554455519584631}}

Separate SAEs: null