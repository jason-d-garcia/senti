# Crosscoder results (acts_codes)

Main crosscoder: F=4096, lam=0.2, val L0 17.0, FVU lyrics 0.352, audio 0.809.

Feature classes: {"lyrics_only": 858, "audio_only": 1298, "shared": 1407, "mixed": 428, "dead": 105}

Shuffled-pair null: {"n_alive": 3380, "n_lyrics_only": 821, "n_audio_only": 1332, "n_shared": 832, "fvu": [0.25611205968785855, 0.4952708785567615], "l0": 16.496813031161473}

Emotion by class: {"shared": {"n": 1407, "median_abs_r": 0.003516359892408121, "frac_abs_r_gt_0.2": 0.0}, "lyrics_only": {"n": 858, "median_abs_r": 0.024354683092403198, "frac_abs_r_gt_0.2": 0.0}, "audio_only": {"n": 1298, "median_abs_r": 0.03673681973797123, "frac_abs_r_gt_0.2": 0.0}, "mixed": {"n": 428, "median_abs_r": 0.00724480100047417, "frac_abs_r_gt_0.2": 0.0}, "shared_vs_lyrics_only_p": 1.0, "shared_vs_audio_only_p": 1.0}

Probes (test r): {"fused_v": {"shared": 0.00609193520062, "lyrics_only": 0.36280110219493, "audio_only": 0.5687609075321204, "all": 0.008364610827082874}, "fused_a": {"shared": 0.008885429779360299, "lyrics_only": 0.3835045500978436, "audio_only": 0.7221834909413906, "all": 0.020249265277346627}}

Separate SAEs: null