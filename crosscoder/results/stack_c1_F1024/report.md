# Crosscoder results (acts_c1)

Main crosscoder: F=1024, lam=0.2, val L0 37.4, FVU lyrics 0.256, audio 0.406.

Feature classes: {"lyrics_only": 383, "audio_only": 600, "shared": 22, "mixed": 17, "dead": 2}

Shuffled-pair null: {"n_alive": 1022, "n_lyrics_only": 386, "n_audio_only": 621, "n_shared": 0, "fvu": [0.2450933645273892, 0.408536288733916], "l0": 38.61421091154777}

Emotion by class: {"shared": {"n": 22, "median_abs_r": 0.010004428263635193, "frac_abs_r_gt_0.2": 0.0}, "lyrics_only": {"n": 383, "median_abs_r": 0.03563494450155766, "frac_abs_r_gt_0.2": 0.0}, "audio_only": {"n": 600, "median_abs_r": 0.06886311391534904, "frac_abs_r_gt_0.2": 0.008333333333333333}, "mixed": {"n": 17, "median_abs_r": 0.0195159870521301, "frac_abs_r_gt_0.2": 0.0}, "shared_vs_lyrics_only_p": 0.9999999990239276, "shared_vs_audio_only_p": 0.9999999999994025}

Probes (test r): {"fused_v": {"shared": 0.05141785758451962, "lyrics_only": 0.3364006412072826, "audio_only": 0.5924264717283546, "all": 0.608630562267897}, "fused_a": {"shared": 0.061039691352370744, "lyrics_only": 0.35148862050491797, "audio_only": 0.7528920712818129, "all": 0.7596859995367007}}

Separate SAEs: null