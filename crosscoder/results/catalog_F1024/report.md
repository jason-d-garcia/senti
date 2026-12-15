# Crosscoder results (acts_10s)

Main crosscoder: F=1024, lam=0.2, val L0 58.4, FVU lyrics 0.204, audio 0.523.

Feature classes: {"lyrics_only": 166, "audio_only": 606, "shared": 158, "mixed": 94, "dead": 0}

Shuffled-pair null: {"n_alive": 1024, "n_lyrics_only": 189, "n_audio_only": 643, "n_shared": 110, "fvu": [0.20251083374023438, 0.5163178443908691], "l0": 60.43678283691406}

Emotion by class: {"shared": {"n": 158, "median_abs_r": 0.05571133756072624, "frac_abs_r_gt_0.2": 0.0}, "lyrics_only": {"n": 166, "median_abs_r": 0.10493113194864045, "frac_abs_r_gt_0.2": 0.0963855421686747}, "audio_only": {"n": 606, "median_abs_r": 0.0825527403200689, "frac_abs_r_gt_0.2": 0.04785478547854786}, "mixed": {"n": 94, "median_abs_r": 0.05824008143735143, "frac_abs_r_gt_0.2": 0.0}, "shared_vs_lyrics_only_p": 1.0, "shared_vs_audio_only_p": 0.999999999858618}

Probes (test r): {"fused_v": {"shared": 0.429624997421213, "lyrics_only": 0.5639246919974568, "audio_only": 0.5221275256824144, "all": 0.7128103699267307}, "fused_a": {"shared": 0.5952046900970024, "lyrics_only": 0.40656026151230445, "audio_only": 0.9014390702647226, "all": 0.9044072819503177}, "lyrics_v": {"shared": 0.35501220132585776, "lyrics_only": 0.5658742160527002, "audio_only": 0.19035348977777422, "all": 0.5919668754182078}, "lyrics_a": {"shared": 0.3992513846336594, "lyrics_only": 0.551000501880356, "audio_only": 0.49595581679262835, "all": 0.6441329572263199}, "audio_v": {"shared": 0.47466780518804863, "lyrics_only": 0.3311445634254296, "audio_only": 0.8034584429917587, "all": 0.8129122054625181}, "audio_a": {"shared": 0.5997266667528491, "lyrics_only": 0.3713796991712466, "audio_only": 0.9059895765732072, "all": 0.9073667098461179}, "human_v": {"shared": 0.25897355778234193, "lyrics_only": 0.5169188684957958, "audio_only": 0.4614369562052538, "all": 0.5723346558163688}, "human_a": {"shared": 0.5243993547114635, "lyrics_only": 0.5052879208251437, "audio_only": 0.7846829139922522, "all": 0.7942296874772696}}

Separate SAEs: {"n_lyrics_alive": 1024, "n_audio_alive": 1024, "null_99pct_best_r": 0.4398089629411696, "n_lyrics_feats_matched": 54, "median_best_r": 0.2619610130786896, "median_abs_r_matched_lyrics_feats": 0.08636347009689879, "median_abs_r_all_lyrics_feats": 0.08364533305967033, "median_abs_r_all_audio_feats": 0.07311384863499251}