"""Two follow-ups to "the shared features are genre": each writes a new acts .npz that train.py / analyze.py run on as is.

residual  Hierarchical / stacked step: take a trained crosscoder, subtract the part of each model's activation that
          its *shared* features reconstruct (the genre-like layer), and keep what is left. A second crosscoder on this
          residual can only find shared structure the first layer did not already explain.
              python crosscoder/followup.py residual --acts A.npz --ckpt runs/m4a/cc_F4096_lam0.2_s0.pt --out R.npz
genre     Control: keep only songs whose first Music4All genre tag is one of --genres, so genre cannot be the
          shared signal; one file per genre.
              python crosscoder/followup.py genre --acts A.npz --songs songs.csv --genres rock pop "indie rock" --out-dir G/
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from analyze import load_model
from train import load


def residual(a):
    ck = torch.load(a.ckpt, map_location="cpu")
    X, meta, split, _ = load(a.acts, 0, ck["split_seed"])          # every clip; train.py applies min-words again
    m, _ = load_model(a.ckpt)
    n = m.dec_norms().detach().numpy(); rel = n[0] / (n.sum(0) + 1e-12)
    shared = torch.tensor((rel >= a.lo) & (rel <= a.hi))
    out = {}
    with torch.no_grad():
        for src, j in [("lyrics", 0), ("audio", 1)]:
            parts = []
            for i in range(0, len(meta), 8192):
                xs = [torch.tensor(X["lyrics"][i:i + 8192]), torch.tensor(X["audio"][i:i + 8192])]
                f = m.encode(xs) * shared                            # shared features only
                parts.append((xs[j] - f @ m.W_dec[j]).numpy())       # remove what they reconstruct (no bias: centred)
            out[src] = np.concatenate(parts)
    for k in out:
        kept = 1 - (out[k] ** 2).sum(1).mean() / (X[k] ** 2).sum(1).mean()
        print(f"{k}: shared layer explains {kept:.1%} of variance; {int(shared.sum())} shared features removed")
    np.savez(a.out, lyrics=out["lyrics"].astype(np.float16), audio=out["audio"].astype(np.float16),
             lyrics_pred=np.zeros((len(meta), 2), np.float32), meta=meta)


def genre(a):
    d = np.load(a.acts); meta = d["meta"]
    g = {int(r["song"]): (r["genres"].split(",")[0].strip() if r["genres"] else "") for r in csv.DictReader(open(a.songs))}
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    first = np.array([g.get(int(s), "") for s in meta[:, 0]])
    u, c = np.unique(first[first != ""], return_counts=True)
    for k in np.argsort(-c)[:15]: print(f"{u[k]:25s} {len(set(meta[first == u[k], 0])):6d} songs")
    names = [u[k] for k in np.argsort(-c)[:a.top]] if a.top else a.genres
    for name in names:
        keep = first == name
        np.savez(out / f"acts_{name.replace(' ', '_')}.npz", **{k: d[k][keep] for k in ["audio", "lyrics", "lyrics_pred", "meta"]})
        print(f"{name}: {keep.sum()} clips, {len(set(meta[keep, 0]))} songs")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["residual", "genre"])
    p.add_argument("--acts", required=True); p.add_argument("--ckpt"); p.add_argument("--out")
    p.add_argument("--lo", type=float, default=.3); p.add_argument("--hi", type=float, default=.7)
    p.add_argument("--songs"); p.add_argument("--genres", nargs="*"); p.add_argument("--out-dir")
    p.add_argument("--top", type=int, default=0, help="use the N most common first genres instead of --genres")
    a = p.parse_args()
    {"residual": residual, "genre": genre}[a.step](a)
