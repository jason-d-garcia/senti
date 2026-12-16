# Crosscoder results (acts_c2)

Main crosscoder: F=1024, lam=0.2, val L0 41.4, FVU lyrics 0.275, audio 0.459.

Feature classes: {"lyrics_only": 283, "audio_only": 551, "shared": 154, "mixed": 36, "dead": 0}

Shuffled-pair null: {"n_alive": 1024, "n_lyrics_only": 314, "n_audio_only": 615, "n_shared": 49, "fvu": [0.25603221688822475, 0.4546182898635295], "l0": 44.517814726840854}

Emotion by class: {"shared": {"n": 154, "median_abs_r": 0.02090448699481015, "frac_abs_r_gt_0.2": 0.0}, "lyrics_only": {"n": 283, "median_abs_r": 0.03017249541361921, "frac_abs_r_gt_0.2": 0.0}, "audio_only": {"n": 551, "median_abs_r": 0.0623545794436385, "frac_abs_r_gt_0.2": 0.0018148820326678765}, "mixed": {"n": 36, "median_abs_r": 0.029794067142984212, "frac_abs_r_gt_0.2": 0.0}, "shared_vs_lyrics_only_p": 0.9999999958476967, "shared_vs_audio_only_p": 1.0}

Probes (test r): {"fused_v": {"shared": 0.2002430539185189, "lyrics_only": 0.22083933100816028, "audio_only": 0.6159393091632245, "all": 0.6141785732735622}, "fused_a": {"shared": 0.27401345307250646, "lyrics_only": 0.32462339297562287, "audio_only": 0.6935943454090655, "all": 0.7026988956725517}}

Separate SAEs: null