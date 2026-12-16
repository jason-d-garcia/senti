# Crosscoder results (acts_proj_k32)

Main crosscoder: F=4096, lam=0.2, val L0 32.2, FVU lyrics 0.464, audio 0.521.

Feature classes: {"lyrics_only": 1153, "audio_only": 1232, "shared": 964, "mixed": 523, "dead": 224}

Shuffled-pair null: {"n_alive": 3874, "n_lyrics_only": 1232, "n_audio_only": 1393, "n_shared": 228, "fvu": [0.4527211323680303, 0.5144179855280717], "l0": 33.78047855119385}

Emotion by class: {"shared": {"n": 964, "median_abs_r": 0.0047418453267473355, "frac_abs_r_gt_0.2": 0.0}, "lyrics_only": {"n": 1153, "median_abs_r": 0.022984541245673437, "frac_abs_r_gt_0.2": 0.0}, "audio_only": {"n": 1232, "median_abs_r": 0.0447493854339347, "frac_abs_r_gt_0.2": 0.002435064935064935}, "mixed": {"n": 523, "median_abs_r": 0.014582314063997478, "frac_abs_r_gt_0.2": 0.0}, "shared_vs_lyrics_only_p": 1.0, "shared_vs_audio_only_p": 1.0}

Probes (test r): {"fused_v": {"shared": 0.016102680810577134, "lyrics_only": 0.3569287429970091, "audio_only": 0.6067287714399002, "all": 0.028025866336914063}, "fused_a": {"shared": 0.005975601749268591, "lyrics_only": 0.3889543038186701, "audio_only": 0.7476712047573999, "all": 0.04166722352087792}}

Separate SAEs: null