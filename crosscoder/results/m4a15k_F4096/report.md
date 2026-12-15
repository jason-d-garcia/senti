# Crosscoder results (acts_m4a)

Main crosscoder: F=4096, lam=0.2, val L0 37.6, FVU lyrics 0.282, audio 0.501.

Feature classes: {"lyrics_only": 637, "audio_only": 1885, "shared": 1109, "mixed": 451, "dead": 14}

Shuffled-pair null: {"n_alive": 4064, "n_lyrics_only": 796, "n_audio_only": 2331, "n_shared": 256, "fvu": [0.24232421815395355, 0.481046199798584], "l0": 42.31105422973633}

Emotion by class: {"shared": {"n": 1109, "median_abs_r": 0.0122499943216172, "frac_abs_r_gt_0.2": 0.0}, "lyrics_only": {"n": 637, "median_abs_r": 0.03310503315454317, "frac_abs_r_gt_0.2": 0.0}, "audio_only": {"n": 1885, "median_abs_r": 0.04161653923228694, "frac_abs_r_gt_0.2": 0.002652519893899204}, "mixed": {"n": 451, "median_abs_r": 0.018789588842420844, "frac_abs_r_gt_0.2": 0.0}, "shared_vs_lyrics_only_p": 1.0, "shared_vs_audio_only_p": 1.0}

Probes (test r): {"fused_v": {"shared": 0.24994643022296778, "lyrics_only": 0.3616035495131302, "audio_only": 0.5997839936256588, "all": 0.6075063983458114}, "fused_a": {"shared": 0.31074826390644533, "lyrics_only": 0.43944032235474884, "audio_only": 0.7542292221606546, "all": 0.7553554030734658}, "lyrics_v": {"shared": 0.24994643022296778, "lyrics_only": 0.3616035495131302, "audio_only": 0.5997839936256588, "all": 0.6075063983458114}, "lyrics_a": {"shared": 0.31074826390644533, "lyrics_only": 0.43944032235474884, "audio_only": 0.7542292221606546, "all": 0.7553554030734658}, "audio_v": {"shared": 0.24994643022296778, "lyrics_only": 0.3616035495131302, "audio_only": 0.5997839936256588, "all": 0.6075063983458114}, "audio_a": {"shared": 0.31074826390644533, "lyrics_only": 0.43944032235474884, "audio_only": 0.7542292221606546, "all": 0.7553554030734658}}

Separate SAEs: {"n_lyrics_alive": 3864, "n_audio_alive": 4077, "null_99pct_best_r": 0.36308683782815865, "n_lyrics_feats_matched": 879, "median_best_r": 0.2704296112060547, "median_abs_r_matched_lyrics_feats": 0.01677066216566891, "median_abs_r_all_lyrics_feats": 0.021763906124660566, "median_abs_r_all_audio_feats": 0.03606785164274423}