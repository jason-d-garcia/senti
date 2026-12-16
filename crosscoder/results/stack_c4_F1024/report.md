# Crosscoder results (acts_c4)

Main crosscoder: F=1024, lam=0.2, val L0 37.6, FVU lyrics 0.290, audio 0.432.

Feature classes: {"lyrics_only": 352, "audio_only": 498, "shared": 106, "mixed": 68, "dead": 0}

Shuffled-pair null: {"n_alive": 1022, "n_lyrics_only": 388, "n_audio_only": 567, "n_shared": 38, "fvu": [0.26444861955860943, 0.4240115784459498], "l0": 41.206066734074824}

Emotion by class: {"shared": {"n": 106, "median_abs_r": 0.024400304962689447, "frac_abs_r_gt_0.2": 0.0}, "lyrics_only": {"n": 352, "median_abs_r": 0.04113574221673402, "frac_abs_r_gt_0.2": 0.002840909090909091}, "audio_only": {"n": 498, "median_abs_r": 0.07392896297343027, "frac_abs_r_gt_0.2": 0.024096385542168676}, "mixed": {"n": 68, "median_abs_r": 0.031758466682088246, "frac_abs_r_gt_0.2": 0.0}, "shared_vs_lyrics_only_p": 0.9999999975148854, "shared_vs_audio_only_p": 1.0}

Probes (test r): {"fused_v": {"shared": 0.26119364603612005, "lyrics_only": 0.4585826668185404, "audio_only": 0.6410891725654261, "all": 0.6552459246893371}, "fused_a": {"shared": 0.31194856242309926, "lyrics_only": 0.422105668951381, "audio_only": 0.7509674107196067, "all": 0.7501280389632929}}

Separate SAEs: null