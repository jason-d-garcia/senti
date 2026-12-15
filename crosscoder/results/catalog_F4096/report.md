# Crosscoder results (acts_10s)

Main crosscoder: F=4096, lam=0.2, val L0 87.5, FVU lyrics 0.243, audio 0.621.

Feature classes: {"lyrics_only": 460, "audio_only": 1865, "shared": 1194, "mixed": 576, "dead": 1}

Shuffled-pair null: {"n_alive": 4096, "n_lyrics_only": 566, "n_audio_only": 2162, "n_shared": 893, "fvu": [0.22284838557243347, 0.5930963754653931], "l0": 100.22068786621094}

Emotion by class: {"shared": {"n": 1194, "median_abs_r": 0.036473432071865194, "frac_abs_r_gt_0.2": 0.0}, "lyrics_only": {"n": 460, "median_abs_r": 0.0841359187215534, "frac_abs_r_gt_0.2": 0.017391304347826087}, "audio_only": {"n": 1865, "median_abs_r": 0.050563264210660416, "frac_abs_r_gt_0.2": 0.0}, "mixed": {"n": 576, "median_abs_r": 0.0382822238383321, "frac_abs_r_gt_0.2": 0.0}, "shared_vs_lyrics_only_p": 1.0, "shared_vs_audio_only_p": 1.0}

Probes (test r): {"fused_v": {"shared": 0.564130788007442, "lyrics_only": 0.5861522294933361, "audio_only": 0.5630978170997305, "all": 0.7077017617734487}, "fused_a": {"shared": 0.7325541183674571, "lyrics_only": 0.5498229831417322, "audio_only": 0.8686530203034748, "all": 0.8889099786799515}, "lyrics_v": {"shared": 0.4545604374233344, "lyrics_only": 0.5773349938596141, "audio_only": 0.2797176260132646, "all": 0.6024256960852604}, "lyrics_a": {"shared": 0.5269359291091026, "lyrics_only": 0.541551213866001, "audio_only": 0.48271368026635675, "all": 0.6342899990637203}, "audio_v": {"shared": 0.6167446766391758, "lyrics_only": 0.4099328089783411, "audio_only": 0.798569753894725, "all": 0.8138923875976496}, "audio_a": {"shared": 0.740450585865253, "lyrics_only": 0.5367272517416425, "audio_only": 0.8750462968148508, "all": 0.8934514093295891}, "human_v": {"shared": 0.48420668603357364, "lyrics_only": 0.5575037708078822, "audio_only": 0.5079405159659068, "all": 0.5884078873807429}, "human_a": {"shared": 0.666087826339154, "lyrics_only": 0.5941155467267581, "audio_only": 0.7763441505458921, "all": 0.7787703945596328}}

Separate SAEs: {"n_lyrics_alive": 4052, "n_audio_alive": 4091, "null_99pct_best_r": 0.6740287023782711, "n_lyrics_feats_matched": 167, "median_best_r": 0.38404884934425354, "median_abs_r_matched_lyrics_feats": 0.08109732658733862, "median_abs_r_all_lyrics_feats": 0.08057751575407945, "median_abs_r_all_audio_feats": 0.04355453206923035}