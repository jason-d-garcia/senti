# Crosscoder results (acts_proj_k8)

Main crosscoder: F=4096, lam=0.2, val L0 35.4, FVU lyrics 0.344, audio 0.476.

Feature classes: {"lyrics_only": 952, "audio_only": 1512, "shared": 814, "mixed": 546, "dead": 272}

Shuffled-pair null: {"n_alive": 3721, "n_lyrics_only": 984, "n_audio_only": 1641, "n_shared": 225, "fvu": [0.3268667341684831, 0.4710575378978109], "l0": 37.611189801699716}

Emotion by class: {"shared": {"n": 814, "median_abs_r": 0.00456621014778396, "frac_abs_r_gt_0.2": 0.0}, "lyrics_only": {"n": 952, "median_abs_r": 0.027055810260320466, "frac_abs_r_gt_0.2": 0.0}, "audio_only": {"n": 1512, "median_abs_r": 0.04337890808764221, "frac_abs_r_gt_0.2": 0.001984126984126984}, "mixed": {"n": 546, "median_abs_r": 0.012922860954258293, "frac_abs_r_gt_0.2": 0.0}, "shared_vs_lyrics_only_p": 1.0, "shared_vs_audio_only_p": 1.0}

Probes (test r): {"fused_v": {"shared": 0.019266641192859698, "lyrics_only": 0.38218529665205353, "audio_only": 0.6257869764120897, "all": 0.5723733174613651}, "fused_a": {"shared": -0.003589507874442063, "lyrics_only": 0.40444907534811997, "audio_only": 0.7553554372734202, "all": 0.5974745484955483}}

Separate SAEs: null