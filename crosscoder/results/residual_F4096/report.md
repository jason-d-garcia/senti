# Crosscoder results (acts_residual)

Main crosscoder: F=4096, lam=0.2, val L0 34.6, FVU lyrics 0.208, audio 0.425.

Feature classes: {"lyrics_only": 565, "audio_only": 1670, "shared": 767, "mixed": 635, "dead": 459}

Shuffled-pair null: {"n_alive": 3251, "n_lyrics_only": 580, "n_audio_only": 1787, "n_shared": 102, "fvu": [0.19770044408979384, 0.42098155996388376], "l0": 36.357987954388555}

Emotion by class: {"shared": {"n": 767, "median_abs_r": 0.0043584836672466015, "frac_abs_r_gt_0.2": 0.0}, "lyrics_only": {"n": 565, "median_abs_r": 0.03437464601173241, "frac_abs_r_gt_0.2": 0.0}, "audio_only": {"n": 1670, "median_abs_r": 0.044221662896738186, "frac_abs_r_gt_0.2": 0.0011976047904191617}, "mixed": {"n": 635, "median_abs_r": 0.01135841178592019, "frac_abs_r_gt_0.2": 0.0}, "shared_vs_lyrics_only_p": 1.0, "shared_vs_audio_only_p": 1.0}

Probes (test r): {"fused_v": {"shared": 0.006135709878530383, "lyrics_only": 0.401850355792029, "audio_only": 0.6357067118949759, "all": 0.5926094043409186}, "fused_a": {"shared": -0.0034997889140998997, "lyrics_only": 0.4549927994380194, "audio_only": 0.7853061269641728, "all": 0.7371640452749563}}

Separate SAEs: null