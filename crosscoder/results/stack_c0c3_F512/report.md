# Crosscoder results (acts_c3)

Main crosscoder: F=512, lam=0.2, val L0 42.4, FVU lyrics 0.351, audio 0.528.

Feature classes: {"lyrics_only": 176, "audio_only": 176, "shared": 120, "mixed": 40, "dead": 0}

Shuffled-pair null: {"n_alive": 512, "n_lyrics_only": 238, "n_audio_only": 222, "n_shared": 34, "fvu": [0.32441655259015695, 0.5153923018292323], "l0": 46.89625}

Emotion by class: {"shared": {"n": 120, "median_abs_r": 0.03236598758253431, "frac_abs_r_gt_0.2": 0.0}, "lyrics_only": {"n": 176, "median_abs_r": 0.034333268768864375, "frac_abs_r_gt_0.2": 0.0}, "audio_only": {"n": 176, "median_abs_r": 0.07369248307366219, "frac_abs_r_gt_0.2": 0.011363636363636364}, "mixed": {"n": 40, "median_abs_r": 0.03269272372314923, "frac_abs_r_gt_0.2": 0.0}, "shared_vs_lyrics_only_p": 0.6958328375434388, "shared_vs_audio_only_p": 1.0}

Probes (test r): {"fused_v": {"shared": 0.27086636491946614, "lyrics_only": 0.3009211717647686, "audio_only": 0.496356423271175, "all": 0.5057306253090567}, "fused_a": {"shared": 0.25452056098519166, "lyrics_only": 0.05058972108630253, "audio_only": 0.5544518364116411, "all": 0.5346907114005776}}

Separate SAEs: null