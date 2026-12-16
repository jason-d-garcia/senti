# Crosscoder results (acts_c1)

Main crosscoder: F=512, lam=0.2, val L0 41.4, FVU lyrics 0.332, audio 0.498.

Feature classes: {"lyrics_only": 189, "audio_only": 203, "shared": 88, "mixed": 32, "dead": 0}

Shuffled-pair null: {"n_alive": 512, "n_lyrics_only": 215, "n_audio_only": 225, "n_shared": 44, "fvu": [0.3201905190866079, 0.4853669643370431], "l0": 44.601617250673854}

Emotion by class: {"shared": {"n": 88, "median_abs_r": 0.04082876202833666, "frac_abs_r_gt_0.2": 0.0}, "lyrics_only": {"n": 189, "median_abs_r": 0.04045527607364091, "frac_abs_r_gt_0.2": 0.0}, "audio_only": {"n": 203, "median_abs_r": 0.09254964881928958, "frac_abs_r_gt_0.2": 0.07881773399014778}, "mixed": {"n": 32, "median_abs_r": 0.05055330798641443, "frac_abs_r_gt_0.2": 0.0}, "shared_vs_lyrics_only_p": 0.6938033066990238, "shared_vs_audio_only_p": 0.9999999999999999}

Probes (test r): {"fused_v": {"shared": 0.3096150873256171, "lyrics_only": 0.2937031726325371, "audio_only": 0.5427035080619346, "all": 0.5615433232140629}, "fused_a": {"shared": 0.4002952441923372, "lyrics_only": 0.22337453551032077, "audio_only": 0.6941079485543589, "all": 0.7025982567687633}}

Separate SAEs: null