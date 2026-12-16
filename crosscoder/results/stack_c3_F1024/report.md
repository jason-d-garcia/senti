# Crosscoder results (acts_c3)

Main crosscoder: F=1024, lam=0.2, val L0 40.0, FVU lyrics 0.299, audio 0.468.

Feature classes: {"lyrics_only": 341, "audio_only": 511, "shared": 115, "mixed": 57, "dead": 0}

Shuffled-pair null: {"n_alive": 1024, "n_lyrics_only": 378, "n_audio_only": 574, "n_shared": 39, "fvu": [0.28200936372046315, 0.45763856661248103], "l0": 43.359255202628695}

Emotion by class: {"shared": {"n": 115, "median_abs_r": 0.022435117338206155, "frac_abs_r_gt_0.2": 0.0}, "lyrics_only": {"n": 341, "median_abs_r": 0.036928754549829364, "frac_abs_r_gt_0.2": 0.0}, "audio_only": {"n": 511, "median_abs_r": 0.07846145741789014, "frac_abs_r_gt_0.2": 0.01761252446183953}, "mixed": {"n": 57, "median_abs_r": 0.03142442517653661, "frac_abs_r_gt_0.2": 0.0}, "shared_vs_lyrics_only_p": 0.9999999894055328, "shared_vs_audio_only_p": 1.0}

Probes (test r): {"fused_v": {"shared": 0.17174615375895502, "lyrics_only": 0.29387274615970543, "audio_only": 0.5964454567786274, "all": 0.607376776125961}, "fused_a": {"shared": 0.28374616088200183, "lyrics_only": 0.38009684683302664, "audio_only": 0.773114286189226, "all": 0.7775209042756347}}

Separate SAEs: null