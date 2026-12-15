# Crosscoder results (acts_m4a)

Main crosscoder: F=1024, lam=0.2, val L0 35.5, FVU lyrics 0.238, audio 0.437.

Feature classes: {"lyrics_only": 289, "audio_only": 635, "shared": 52, "mixed": 48, "dead": 0}

Shuffled-pair null: {"n_alive": 1023, "n_lyrics_only": 326, "n_audio_only": 654, "n_shared": 17, "fvu": [0.22095397114753723, 0.434703528881073], "l0": 37.67707061767578}

Emotion by class: {"shared": {"n": 52, "median_abs_r": 0.023075437328746645, "frac_abs_r_gt_0.2": 0.0}, "lyrics_only": {"n": 289, "median_abs_r": 0.04917096643106215, "frac_abs_r_gt_0.2": 0.0}, "audio_only": {"n": 635, "median_abs_r": 0.07412942965651302, "frac_abs_r_gt_0.2": 0.02047244094488189}, "mixed": {"n": 48, "median_abs_r": 0.02666040620063232, "frac_abs_r_gt_0.2": 0.0}, "shared_vs_lyrics_only_p": 0.9999999999988574, "shared_vs_audio_only_p": 1.0}

Probes (test r): {"fused_v": {"shared": 0.1438432063222706, "lyrics_only": 0.3549142421110729, "audio_only": 0.6086159806174889, "all": 0.6104851348844132}, "fused_a": {"shared": 0.14719716737498892, "lyrics_only": 0.3998917755852305, "audio_only": 0.7754621283037558, "all": 0.7773127235467032}, "lyrics_v": {"shared": 0.1438432063222706, "lyrics_only": 0.3549142421110729, "audio_only": 0.6086159806174889, "all": 0.6104851348844132}, "lyrics_a": {"shared": 0.14719716737498892, "lyrics_only": 0.3998917755852305, "audio_only": 0.7754621283037558, "all": 0.7773127235467032}, "audio_v": {"shared": 0.1438432063222706, "lyrics_only": 0.3549142421110729, "audio_only": 0.6086159806174889, "all": 0.6104851348844132}, "audio_a": {"shared": 0.14719716737498892, "lyrics_only": 0.3998917755852305, "audio_only": 0.7754621283037558, "all": 0.7773127235467032}}

Separate SAEs: {"n_lyrics_alive": 1024, "n_audio_alive": 1024, "null_99pct_best_r": 0.1278092576563358, "n_lyrics_feats_matched": 702, "median_best_r": 0.14762847125530243, "median_abs_r_matched_lyrics_feats": 0.038815250610751535, "median_abs_r_all_lyrics_feats": 0.040085081004686676, "median_abs_r_all_audio_feats": 0.06731952245946943}