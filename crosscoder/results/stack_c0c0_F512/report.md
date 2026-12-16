# Crosscoder results (acts_c0)

Main crosscoder: F=512, lam=0.2, val L0 52.9, FVU lyrics 0.372, audio 0.561.

Feature classes: {"lyrics_only": 166, "audio_only": 135, "shared": 148, "mixed": 63, "dead": 0}

Shuffled-pair null: {"n_alive": 512, "n_lyrics_only": 232, "n_audio_only": 189, "n_shared": 50, "fvu": [0.3381144801341085, 0.5374397608345204], "l0": 57.70578231292517}

Emotion by class: {"shared": {"n": 148, "median_abs_r": 0.051222764694782395, "frac_abs_r_gt_0.2": 0.0}, "lyrics_only": {"n": 166, "median_abs_r": 0.0394655929729652, "frac_abs_r_gt_0.2": 0.0}, "audio_only": {"n": 135, "median_abs_r": 0.12702167757997476, "frac_abs_r_gt_0.2": 0.16296296296296298}, "mixed": {"n": 63, "median_abs_r": 0.05407326028875547, "frac_abs_r_gt_0.2": 0.0}, "shared_vs_lyrics_only_p": 0.00020906658210890892, "shared_vs_audio_only_p": 1.0}

Probes (test r): {"fused_v": {"shared": 0.276374148396058, "lyrics_only": 0.09845774510913599, "audio_only": 0.48906226128588653, "all": 0.4467009888224891}, "fused_a": {"shared": 0.49412024239579677, "lyrics_only": 0.24011218346971677, "audio_only": 0.7321465324046188, "all": 0.7199693893401374}}

Separate SAEs: null