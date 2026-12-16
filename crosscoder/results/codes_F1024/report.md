# Crosscoder results (acts_codes)

Main crosscoder: F=1024, lam=0.2, val L0 10.4, FVU lyrics 0.205, audio 0.605.

Feature classes: {"lyrics_only": 543, "audio_only": 357, "shared": 35, "mixed": 89, "dead": 0}

Shuffled-pair null: {"n_alive": 1021, "n_lyrics_only": 560, "n_audio_only": 327, "n_shared": 26, "fvu": [0.19276453683319605, 0.6249346875916691], "l0": 10.345381424524485}

Emotion by class: {"shared": {"n": 35, "median_abs_r": 0.005783891419270149, "frac_abs_r_gt_0.2": 0.0}, "lyrics_only": {"n": 543, "median_abs_r": 0.029348411922271868, "frac_abs_r_gt_0.2": 0.0}, "audio_only": {"n": 357, "median_abs_r": 0.051449656945132045, "frac_abs_r_gt_0.2": 0.0}, "mixed": {"n": 89, "median_abs_r": 0.011365269865040089, "frac_abs_r_gt_0.2": 0.0}, "shared_vs_lyrics_only_p": 1.0, "shared_vs_audio_only_p": 1.0}

Probes (test r): {"fused_v": {"shared": -0.00973229698525619, "lyrics_only": 0.36312779568501946, "audio_only": 0.48570666356219266, "all": 0.07216492748499556}, "fused_a": {"shared": 0.026733860606311638, "lyrics_only": 0.385275992208823, "audio_only": 0.6713792229545014, "all": 0.1273491347066347}}

Separate SAEs: null