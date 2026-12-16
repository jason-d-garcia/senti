# Crosscoder results (acts_c5)

Main crosscoder: F=1024, lam=0.2, val L0 39.4, FVU lyrics 0.271, audio 0.450.

Feature classes: {"lyrics_only": 312, "audio_only": 520, "shared": 132, "mixed": 60, "dead": 0}

Shuffled-pair null: {"n_alive": 1024, "n_lyrics_only": 357, "n_audio_only": 603, "n_shared": 38, "fvu": [0.24833194511124743, 0.44025398158835743], "l0": 42.82468735525706}

Emotion by class: {"shared": {"n": 132, "median_abs_r": 0.02463472394266308, "frac_abs_r_gt_0.2": 0.0}, "lyrics_only": {"n": 312, "median_abs_r": 0.03715201902837671, "frac_abs_r_gt_0.2": 0.0}, "audio_only": {"n": 520, "median_abs_r": 0.07694569265301011, "frac_abs_r_gt_0.2": 0.015384615384615385}, "mixed": {"n": 60, "median_abs_r": 0.03571717555707256, "frac_abs_r_gt_0.2": 0.0}, "shared_vs_lyrics_only_p": 0.9999999699811801, "shared_vs_audio_only_p": 1.0}

Probes (test r): {"fused_v": {"shared": 0.2506826334014582, "lyrics_only": 0.3287356066760086, "audio_only": 0.5915245535166024, "all": 0.6068344240378438}, "fused_a": {"shared": 0.251815439863885, "lyrics_only": 0.3158159737004771, "audio_only": 0.7588852322439376, "all": 0.7601871962177209}}

Separate SAEs: null