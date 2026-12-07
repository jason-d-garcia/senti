"""Sanity check on synthetic data with known structure: does the crosscoder recover shared vs private features?

Ground truth: K_s shared sparse factors write to both sources, K_l only to lyrics, K_a only to audio, plus noise.
Valence is driven by a few shared factors. Writes fake acts/songs files that train.py and analyze.py read.

    python crosscoder/synthetic_check.py --out /tmp/cc_syn
"""
import argparse
import csv
from pathlib import Path

import numpy as np

p = argparse.ArgumentParser(); p.add_argument("--out", required=True)
p.add_argument("--songs", type=int, default=600); p.add_argument("--clips", type=int, default=5)
p.add_argument("--k", type=int, default=40); p.add_argument("--d", type=int, default=768)
a = p.parse_args()
rng = np.random.default_rng(0); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
K, d, n = a.k, a.d, a.songs * a.clips
song = np.repeat(np.arange(a.songs), a.clips)
# song-level factor propensity (so clips of one song share structure) times clip-level sparsity
def factors(k):
    base = rng.random((a.songs, k)) < 0.08
    return (base[song] & (rng.random((n, k)) < 0.7)) * rng.exponential(1.0, (n, k))
Zs, Zl, Za = factors(K), factors(K), factors(K)
D = lambda k: (lambda w: w / np.linalg.norm(w, axis=1, keepdims=True))(rng.normal(size=(k, d)))
lyr = Zs @ D(K) + Zl @ D(K) + 0.05 * rng.normal(size=(n, d))
aud = Zs @ D(K) + Za @ D(K) + 0.05 * rng.normal(size=(n, d))
meta = np.stack([song, np.tile(np.arange(a.clips) * 5.0, a.songs), np.full(n, 10)], 1).astype(np.float64)
np.savez(out / "acts.npz", lyrics=lyr.astype(np.float16), audio=aud.astype(np.float16), lyrics_pred=np.zeros((n, 2)), meta=meta)
sm = np.zeros((a.songs, K)); np.add.at(sm, song, Zs); sm /= a.clips
v = np.tanh(sm[:, :3].sum(1) - sm[:, 3:6].sum(1)); ar = np.tanh(sm[:, 6:9].sum(1) - 0.3)
with open(out / "songs.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["song", "title", "artist", "file", "lyrics_v", "lyrics_a", "audio_v", "audio_a", "fused_v", "fused_a"])
    for i in range(a.songs): w.writerow([i, f"s{i}", "x", "", v[i], ar[i], v[i], ar[i], v[i], ar[i]])
print(f"truth: {K} shared, {K} lyrics-only, {K} audio-only factors; {n} clips")
